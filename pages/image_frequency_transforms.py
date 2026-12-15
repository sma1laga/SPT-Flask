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
IMAGES = {"peppers": "peppers.tiff", "pirate": "pirate.tiff", "cameraman": "cameraman.tif"}
GENERATED_IMAGES = {"vertical_stripes": "Vertical Stripes", "horizontal_stripes": "Horizontal Stripes",
                    "diagonal_stripes": "Diagonal Stripes", "checkerboard": "Checkerboard",
                    "gradient": "Gradient"}
BLOCK_SIZES = (4, 8, 16, 32, 64, 128)
BLOCK_SELECTION_THRESHOLD = 0.10


def generated_image(name: str) -> np.ndarray:
    """Deterministic 8-bit patterns; no external image assets required."""
    y, x = np.indices((256, 256))
    if name == "gradient":
        image = 32 + 192 * x / 255
    elif name == "checkerboard":
        image = 48 + 160 * ((x // 16 + y // 16) % 2)
    else:
        u, v = {"vertical_stripes": (8, 0), "horizontal_stripes": (0, 8),
                "diagonal_stripes": (8, 8)}[name]
        image = 128 + 100 * np.cos(2 * np.pi * (u * x + v * y) / 256)
    return np.rint(image).astype(float)


def load_image(name):
    return _load_image(str(current_app.static_folder), name)


@lru_cache(maxsize=len(IMAGES) + len(GENERATED_IMAGES))
def _load_image(static_folder, name):
    if name in GENERATED_IMAGES:
        array = generated_image(name)
    else:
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
    # Analyze the same quantized intensities as the displayed images.
    image = np.rint(np.clip(image, 0, 255))
    # Keep the noise realization fixed when the slider changes.
    blurred = gaussian_filter(image, blur) if blur else image
    noisy = blurred
    if noise:
        noisy = blurred + noise * np.random.default_rng(0).standard_normal(image.shape)
    processed = np.rint(np.clip(noisy, 0, 255))
    original_fft = np.fft.fftshift(np.fft.fft2(image))
    spectrum = np.fft.fftshift(np.fft.fft2(processed))
    # Fixed 8-bit DFT bound, shared across both images and slider settings.
    a, b = np.log1p(abs(original_fft)), np.log1p(abs(spectrum))
    scale = np.log1p(255.0 * image.size)
    return {"original": png(image), "processed": png(processed),
            "original_spectrum": png(255 * a / scale), "spectrum": png(255 * b / scale),
            "original_energy": energy_curve(original_fft), "energy": energy_curve(spectrum)}


def forward_block_dct(image: np.ndarray, size: int) -> np.ndarray:
    """Orthonormal DCT-II of non-overlapping, edge-padded blocks."""
    h, w = image.shape
    padded = np.pad(image, ((0, -h % size), (0, -w % size)), mode="edge")
    ph, pw = padded.shape
    blocks = padded.reshape(ph // size, size, pw // size, size).transpose(0, 2, 1, 3)
    return dctn(blocks, axes=(-2, -1), norm="ortho")


def inverse_block_dct(coefficients: np.ndarray, mask: np.ndarray,
                      shape: tuple[int, int]) -> np.ndarray:
    rows, cols, size, _ = coefficients.shape
    reconstruction = idctn(coefficients * mask, axes=(-2, -1), norm="ortho")
    return reconstruction.transpose(0, 2, 1, 3).reshape(rows * size, cols * size)[:shape[0], :shape[1]]


def block_dct(
    image: np.ndarray, size: int, mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    coefficients = forward_block_dct(image, size)
    return coefficients, inverse_block_dct(coefficients, mask, image.shape)


@lru_cache(maxsize=12)
def cached_block_dct(static_folder: str, name: str, size: int) -> np.ndarray:
    """Reuse forward transforms with a bounded cache across demo images and sizes."""
    coefficients = forward_block_dct(_load_image(static_folder, name), size)
    coefficients.setflags(write=False)
    return coefficients


def significant_coefficients(coefficients: np.ndarray) -> np.ndarray:
    """Keep DC and AC coefficients at least 10% of each block's AC peak."""
    magnitude = np.abs(coefficients)
    dc = magnitude[..., :1, :1].copy()
    magnitude[..., 0, 0] = 0
    peak = magnitude.max(axis=(-2, -1), keepdims=True)
    # Suppress floating-point residuals in otherwise constant blocks.
    tolerance = 64 * np.finfo(magnitude.dtype).eps * np.maximum(1.0, dc)
    selected = (magnitude > tolerance) & (magnitude >= BLOCK_SELECTION_THRESHOLD * peak)
    selected[..., 0, 0] = True
    return selected


def dct_views(image: np.ndarray, size: int, mask: np.ndarray,
              coefficients: np.ndarray | None = None) -> dict:
    if coefficients is None:
        coefficients = forward_block_dct(image, size)
    reconstructed = inverse_block_dct(coefficients, mask, image.shape)
    by_frequency = np.sum(coefficients ** 2, axis=(0, 1))
    total = by_frequency.sum()
    tiled = coefficients.transpose(0, 2, 1, 3).reshape(
        coefficients.shape[0] * size, coefficients.shape[1] * size)
    # Pack one bit per coefficient, in block-major order, for local block selection.
    selection_bits = np.packbits(significant_coefficients(coefficients)).tobytes()
    # Measure quality on the same 8-bit reconstruction shown in the browser.
    displayed = np.rint(np.clip(reconstructed, 0, 255))
    mse = float(np.mean((image - displayed) ** 2))
    psnr = float(10 * np.log10(255 ** 2 / mse)) if mse else None
    return {"original": png(image), "coefficients": png(magnitude_image(tiled)),
            "frequency_energy": png(magnitude_image(np.sqrt(by_frequency))),
            "reconstruction": png(reconstructed),
            "retained_energy": float(by_frequency[mask].sum() / total) if total else 0.0,
            "psnr": psnr,
            "block_selection": base64.b64encode(selection_bits).decode("ascii")}


@lru_cache(maxsize=1)
def faq_examples() -> dict:
    """Small deterministic examples computed with the same transforms as the demo."""
    y, x = np.indices((64, 64))
    gratings = []
    for label, u, v in (("Vertical Stripes", 4, 0), ("Horizontal Stripes", 0, 4),
                        ("Diagonal Stripes", 4, 4)):
        image = 128 + 100 * np.cos(2 * np.pi * (u * x + v * y) / 64)
        views = fourier_views(image, 0, 0)
        gratings.append(dict(label=label, image=views["original"], spectrum=views["spectrum"]))
    # Smooth shading, an off-grid edge and fine texture make filtering artifacts visible.
    image = np.rint(np.clip(35 + 100 * x / 63 + 80 * ((x-31)**2 + (y-27)**2 < 19**2)
                            + 35 * np.cos(2*np.pi*x/8) * (y > 42), 0, 255))
    effects = []
    for label, noise, blur in (("Original", 0, 0), ("Gaussian Blur (σ = 2)", 0, 2),
                               ("Gaussian Noise (σ = 25)", 25, 0)):
        views = fourier_views(image, noise, blur)
        effects.append(dict(label=label, image=views["processed"], spectrum=views["spectrum"]))
    spectrum = np.fft.fftshift(np.fft.fft2(image))
    energy = energy_curve(spectrum)
    regions = []
    for index in (0, 25, 50, 100):
        half = index * 32 // 100
        lo, hi = max(0, 32-half), min(64, 32+half+1)
        regions.append(dict(width=index, start=lo, extent=hi-lo, energy=f"{100*energy[index]:.2f}"))
    basis = []
    for u, v in ((0, 0), (0, 1), (1, 0), (3, 3)):
        unit = np.zeros((8, 8))
        unit[u, v] = 1
        pattern = idctn(unit, norm="ortho")
        basis.append(dict(label=f"({u}, {v})", image=png(127.5 * (1 + pattern / np.max(np.abs(pattern))))))
    reconstructions = []
    for n, length in ((16, 1), (8, 1), (8, 2), (8, 8)):
        mask = np.zeros((n, n), dtype=bool)
        mask[:length, :length] = True
        _, reconstructed = block_dct(image, n, mask)
        reconstructions.append(dict(label=f"{n} × {n} Blocks, {length} × {length} Mask",
                                    image=png(reconstructed)))
    return dict(gratings=gratings, effects=effects, regions=regions, basis=basis,
                reconstructions=reconstructions)


@image_frequency_transforms_bp.route("/", methods=["GET"])
def page():
    return render_template("image_frequency_transforms.html", block_sizes=BLOCK_SIZES,
                           page_title="Image Frequency Transforms", faq=faq_examples(),
                           generated_images=GENERATED_IMAGES)


@image_frequency_transforms_bp.route("/update", methods=["POST"])
def update():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify(error="Expected a JSON object."), 400
    try:
        name = data.get("image", "peppers")
        mode = data.get("mode", "dft")
        if not isinstance(name, str) or name not in (IMAGES | GENERATED_IMAGES) or mode not in ("dft", "dct"):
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
        coefficients = cached_block_dct(str(current_app.static_folder), name, size)
        return jsonify(dct_views(load_image(name), size, mask.astype(bool), coefficients))
    except (ValueError, TypeError, OverflowError) as error:
        return jsonify(error=str(error)), 400
