"""Interactive 2D Fourier and block DCT image transforms."""
import base64
import io
from functools import lru_cache
from pathlib import Path

import numpy as np
from flask import Blueprint, current_app, jsonify, render_template, request
from PIL import Image
from scipy.fft import dctn, idctn
from scipy.ndimage import gaussian_filter

image_frequency_transforms_bp = Blueprint("image_frequency_transforms", __name__)
IMAGES = {"peppers": "peppers.tiff", "pirate": "pirate.tiff"}
BLOCK_SIZES = (4, 8, 16, 32, 64, 128)


def load_image(name):
    return _load_image(str(current_app.static_folder), name)


@lru_cache(maxsize=2)
def _load_image(static_folder, name):
    path = Path(static_folder) / "images" / IMAGES[name]
    with Image.open(path) as image:
        array = np.asarray(image.convert("L"), dtype=float)
    array.setflags(write=False)
    return array


def png(array):
    buffer = io.BytesIO()
    Image.fromarray(np.rint(np.clip(array, 0, 255)).astype(np.uint8)).save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def magnitude_image(coefficients: np.ndarray) -> np.ndarray:
    magnitude = np.log1p(np.abs(coefficients))
    return 255 * magnitude / max(float(magnitude.max()), 1e-12)


def energy_curve(coefficients: np.ndarray) -> list[float]:
    """Fraction of energy inside nested centered square frequency regions."""
    power = np.abs(coefficients) ** 2
    h, w = power.shape
    y, x = np.ogrid[:h, :w]
    radius = np.maximum(abs(y - h // 2) / max(h // 2, 1),
                        abs(x - w // 2) / max(w // 2, 1))
    total = power.sum()
    return [float(power[radius <= r].sum() / total) if total else 0.0
            for r in np.linspace(0, 1, 101)]


def fourier_views(image: np.ndarray, noise: float, blur: float) -> dict:
    # Keep the noise realization fixed when the slider changes.
    blurred = gaussian_filter(image, blur) if blur else image
    noisy = blurred
    if noise:
        noisy = blurred + noise * np.random.default_rng(0).standard_normal(image.shape)
    processed = np.clip(noisy, 0, 255)
    original_fft = np.fft.fftshift(np.fft.fft2(image))
    spectrum = np.fft.fftshift(np.fft.fft2(processed))
    # Common display scale makes changes in magnitude comparable.
    a, b = np.log1p(abs(original_fft)), np.log1p(abs(spectrum))
    scale = max(float(a.max()), float(b.max()), 1e-12)
    return {"original": png(image), "processed": png(processed),
            "original_spectrum": png(255 * a / scale), "spectrum": png(255 * b / scale),
            "original_energy": energy_curve(original_fft), "energy": energy_curve(spectrum)}


def block_dct(
    image: np.ndarray, size: int, mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """DCT-II on non-overlapping blocks; edge-pad and crop if necessary."""
    h, w = image.shape
    padded = np.pad(image, ((0, -h % size), (0, -w % size)), mode="edge")
    ph, pw = padded.shape
    blocks = padded.reshape(ph // size, size, pw // size, size).transpose(0, 2, 1, 3)
    coefficients = dctn(blocks, axes=(-2, -1), norm="ortho")
    reconstruction = idctn(coefficients * mask, axes=(-2, -1), norm="ortho")
    reconstruction = reconstruction.transpose(0, 2, 1, 3).reshape(ph, pw)[:h, :w]
    return coefficients, reconstruction


def dct_views(image: np.ndarray, size: int, mask: np.ndarray) -> dict:
    coefficients, reconstructed = block_dct(image, size, mask)
    by_frequency = np.sum(coefficients ** 2, axis=(0, 1))
    total = by_frequency.sum()
    tiled = coefficients.transpose(0, 2, 1, 3).reshape(
        coefficients.shape[0] * size, coefficients.shape[1] * size)
    return {"original": png(image), "coefficients": png(magnitude_image(tiled)),
            "frequency_energy": png(magnitude_image(np.sqrt(by_frequency))),
            "reconstruction": png(reconstructed),
            "retained_energy": float(by_frequency[mask].sum() / total) if total else 0.0,
            "mse": float(np.mean((image - reconstructed) ** 2))}


@image_frequency_transforms_bp.route("/", methods=["GET"])
def page():
    return render_template("demos/image_frequency_transforms.html", block_sizes=BLOCK_SIZES,
                           page_title="Image Frequency Transforms")


@image_frequency_transforms_bp.route("/update", methods=["POST"])
def update():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify(error="Expected a JSON object."), 400
    try:
        name = data.get("image", "peppers")
        mode = data.get("mode", "dft")
        if name not in IMAGES or mode not in ("dft", "dct"):
            raise ValueError("Unknown image or transform.")
        if mode == "dft":
            noise, blur = float(data.get("noise", 0)), float(data.get("blur", 0))
            if not (0 <= noise <= 50 and 0 <= blur <= 10):
                raise ValueError("Noise or blur is outside the allowed range.")
            return jsonify(fourier_views(load_image(name), noise, blur))
        size = data.get("block_size", 8)
        if type(size) is not int or size not in BLOCK_SIZES:
            raise ValueError("Unsupported block size.")
        mask = np.asarray(
            data["mask"] if "mask" in data else np.ones((size, size), dtype=int)
        )
        if mask.shape != (size, size) or not np.isin(mask, [0, 1]).all():
            raise ValueError("Expected a binary coefficient mask of the selected block size.")
        return jsonify(dct_views(load_image(name), size, mask.astype(bool)))
    except (ValueError, TypeError, OverflowError) as error:
        return jsonify(error=str(error)), 400
