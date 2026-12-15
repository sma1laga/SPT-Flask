import base64
import numpy as np
import pytest
from main import create_app
from pages.image_frequency_transforms import (
    BLOCK_SIZES, block_dct, energy_curve, fourier_views, dct_views,
    significant_coefficients,
)


@pytest.mark.parametrize('size', BLOCK_SIZES)
def test_dct_roundtrip(size):
    image = np.random.default_rng(1).uniform(0, 255, (131, 135))
    coefficients, reconstructed = block_dct(image, size, np.ones((size, size)))
    np.testing.assert_allclose(reconstructed, image, atol=1e-10)


def test_dc_and_empty_masks():
    image = np.arange(64).reshape(8, 8).astype(float)
    mask = np.zeros((8, 8))
    _, empty = block_dct(image, 8, mask)
    np.testing.assert_allclose(empty, 0)
    mask[0, 0] = 1
    _, dc = block_dct(image, 8, mask)
    np.testing.assert_allclose(dc, image.mean())


def test_parseval_and_energy_curve():
    image = np.random.default_rng(2).normal(size=(31, 32))
    spectrum = np.fft.fftshift(np.fft.fft2(image))
    np.testing.assert_allclose(np.sum(abs(spectrum)**2) / image.size, np.sum(image**2))
    curve = energy_curve(spectrum)
    assert np.all(np.diff(curve) >= -1e-12)
    assert curve[-1] == pytest.approx(1)
    assert energy_curve(np.zeros((8, 8))) == [0] * 101


def test_fourier_zero_noise_and_blur():
    image = np.arange(64, dtype=float).reshape(8, 8)
    views = fourier_views(image, noise=0, blur=0)
    assert views['original'] == views['processed']
    assert views['original_spectrum'] == views['spectrum']
    assert views['original_energy'] == views['energy']


def test_blur_reduces_high_frequency_energy():
    # Checkerboard: DC plus a high-frequency component at the Nyquist limit.
    image = 128.0 + 40.0 * (-1.0) ** np.indices((32, 32)).sum(axis=0)
    views = fourier_views(image, noise=0, blur=2)
    assert views['energy'][50] > views['original_energy'][50]


def test_noise_is_repeatable_and_adds_high_frequency_energy():
    image = np.full((32, 32), 128.0)
    views = fourier_views(image, noise=20, blur=0)
    assert views['energy'][50] < views['original_energy'][50]
    assert views['processed'] == fourier_views(image, noise=20, blur=0)['processed']


@pytest.fixture(scope='module')
def client():
    app = create_app()
    app.config['TESTING'] = True
    return app.test_client()


@pytest.mark.parametrize('image', ['peppers', 'pirate'])
@pytest.mark.parametrize('mode', ['dft', 'dct'])
def test_update(client, image, mode):
    response = client.post('/discrete/image-frequency-transforms/update', json={'image': image, 'mode': mode})
    assert response.status_code == 200
    assert response.json['original'].startswith('data:image/png;base64,')
    if mode == 'dct':
        assert response.json['psnr'] is None
        assert response.json['retained_energy'] == pytest.approx(1)


@pytest.mark.parametrize('payload', [None, [], {'image': '../invalid'}, {'mode': 'wrong'},
    {'noise': 'nan'}, {'blur': 11}, {'mode': 'dct', 'block_size': 7},
    {'mode': 'dct', 'mask': [[1]]}])
def test_invalid_update(client, payload):
    response = client.post('/discrete/image-frequency-transforms/update', json=payload)
    assert response.status_code == 400


def test_page(client):
    response = client.get('/discrete/image-frequency-transforms/')
    assert response.status_code == 200
    assert b'2D Fourier and DCT' in response.data


def test_general_module_navigation(client):
    from pages.demos.data import DEMOS

    assert b'/discrete/image-frequency-transforms/' in client.get('/').data
    assert all(demo['endpoint'] != 'image_frequency_transforms.page'
               for sections in DEMOS.values() for demos in sections.values() for demo in demos)
    assert client.get('/demos/image-frequency-transforms/').status_code == 404


def test_image_cache(client):
    from pages.image_frequency_transforms import _load_image

    folder = str(client.application.static_folder)
    image = _load_image(folder, 'peppers')
    assert image is _load_image(folder, 'peppers')
    assert not image.flags.writeable


def test_psnr():
    image = np.full((8, 8), 128.0)
    assert dct_views(image, 8, np.ones((8, 8), dtype=bool))['psnr'] is None
    result = dct_views(image, 8, np.zeros((8, 8), dtype=bool))
    assert result['psnr'] == pytest.approx(20 * np.log10(255 / 128))



def test_significant_coefficients():
    blocks = np.array([[[1000., -5.], [0.5, 0.49]], [[0., 0.], [0., 0.]],
                       [[1000., 1e-13], [-1e-13, 0.]], [[0., -2.], [0.2, 0.19]]])
    expected = [[[True, True], [True, False]], [[True, False], [False, False]],
                [[True, False], [False, False]], [[True, True], [True, False]]]
    np.testing.assert_array_equal(significant_coefficients(blocks), expected)
    # Changing DC must not alter selection of meaningful AC components.
    shifted = blocks[0].copy()
    shifted[0, 0] = 0
    np.testing.assert_array_equal(significant_coefficients(shifted), expected[0])


@pytest.mark.parametrize('size', BLOCK_SIZES)
def test_block_selection_encoding(size):
    image = np.random.default_rng(42).integers(0, 256, (131, 135)).astype(float)
    mask = np.zeros((size, size), dtype=bool)
    coefficients, _ = block_dct(image, size, mask)
    result = dct_views(image, size, mask)
    raw = base64.b64decode(result['block_selection'])
    decoded = np.unpackbits(np.frombuffer(raw, dtype=np.uint8)).reshape(coefficients.shape)
    # Independent reference, one block at a time.
    expected = np.zeros_like(coefficients, dtype=bool)
    for i, j in np.ndindex(coefficients.shape[:2]):
        block = np.abs(coefficients[i, j]).ravel()
        peak = max(block[1:])
        tol = 64 * np.finfo(block.dtype).eps * max(1.0, block[0])
        expected[i, j].flat[0] = True
        expected[i, j].flat[1:] = [(a > tol and a >= 0.10 * peak) for a in block[1:]]
    np.testing.assert_array_equal(decoded, expected)
    # Actual DCT of constant images, including edge padding and black blocks.
    for level in (0., 128., 255.):
        constant = np.full((size + 1, size + 3), level)
        constant_coefficients, _ = block_dct(constant, size, mask)
        selected = significant_coefficients(constant_coefficients)
        assert selected[..., 0, 0].all()
        assert np.all(selected.sum(axis=(-2, -1)) == 1)
