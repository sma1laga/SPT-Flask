"""Regression checks for the frequency-transform refinement."""
import base64
import io

import numpy as np
import pytest
from PIL import Image

from pages.image_frequency_transforms import (
    BLOCK_SIZES, cached_block_dct, dct_views, energy_curve, faq_examples,
    fourier_views, _load_image,
)


def decode_png(uri):
    with Image.open(io.BytesIO(base64.b64decode(uri.split(',', 1)[1]))) as image:
        return np.asarray(image, dtype=float)


def test_fourier_spectrum_matches_displayed_pixels():
    image = np.random.default_rng(42).integers(0, 256, (31, 47)).astype(float)
    views = fourier_views(image, noise=17, blur=1.5)
    displayed = decode_png(views['processed'])
    spectrum = np.fft.fftshift(np.fft.fft2(displayed))
    expected = np.rint(255 * np.log1p(np.abs(spectrum)) / np.log1p(255 * image.size))
    np.testing.assert_array_equal(decode_png(views['spectrum']), expected)
    np.testing.assert_allclose(views['energy'], energy_curve(spectrum), atol=1e-14)


def test_original_spectrum_is_invariant_to_slider_settings():
    image = np.arange(256, dtype=float).reshape(16, 16)
    original = fourier_views(image, 0, 0)['original_spectrum']
    for noise, blur in ((50, 0), (0, 10), (50, 10)):
        assert fourier_views(image, noise, blur)['original_spectrum'] == original


@pytest.mark.parametrize('size', BLOCK_SIZES)
def test_cached_dct_matches_uncached_with_different_masks(tmp_path, size):
    folder = str(tmp_path)
    (tmp_path / 'images').mkdir()
    pixels = np.random.default_rng(3).integers(0, 256, (35, 51), dtype=np.uint8)
    Image.fromarray(pixels).save(tmp_path / 'images' / 'peppers.tiff')
    image = _load_image(folder, 'peppers')
    coefficients = cached_block_dct(folder, 'peppers', size)
    assert not coefficients.flags.writeable
    for length in (0, 1, size // 2, size):
        mask = np.zeros((size, size), dtype=bool)
        mask[:length, :length] = True
        assert dct_views(image, size, mask, coefficients) == dct_views(image, size, mask)
        assert cached_block_dct(folder, 'peppers', size) is coefficients


def test_faq_examples_are_valid_and_consistent():
    faq = faq_examples()
    for example in faq['gratings'] + faq['effects']:
        assert decode_png(example['image']).shape == (64, 64)
        assert decode_png(example['spectrum']).shape == (64, 64)
    assert faq['regions'][0]['extent'] == 1
    assert faq['regions'][-1]['extent'] == 64
    assert faq['regions'][-1]['energy'] == '100.00'
    for example in faq['basis']:
        assert decode_png(example['image']).shape == (8, 8)
    np.testing.assert_array_equal(decode_png(faq['reconstructions'][-1]['image']),
                                  decode_png(faq['effects'][0]['image']))


@pytest.mark.parametrize('mode', ['dft', 'dct'])
def test_cameraman_update(mode):
    from main import create_app

    app = create_app()
    app.config['TESTING'] = True
    with app.test_client() as client:
        response = client.post('/discrete/image-frequency-transforms/update',
                               json={'image': 'cameraman', 'mode': mode})
    assert response.status_code == 200
    result = response.get_json()
    original = decode_png(result['original'])
    assert original.ndim == 2 and original.std() > 0
    if mode == 'dct':
        np.testing.assert_array_equal(decode_png(result['reconstruction']), original)
        assert result['retained_energy'] == pytest.approx(1.0)
        assert result['psnr'] is None
    else:
        assert result['processed'] == result['original']
        assert result['energy'] == result['original_energy']


def test_cameraman_option_and_dc_only_faq_label():
    from main import create_app

    app = create_app()
    app.config['TESTING'] = True
    with app.test_client() as client:
        response = client.get('/discrete/image-frequency-transforms/')
    assert response.status_code == 200
    assert b'<option value="cameraman">Cameraman</option>' in response.data
    assert b'<figcaption>DC Only<br>' in response.data
    assert b'<figcaption>0% Width<br>' not in response.data
