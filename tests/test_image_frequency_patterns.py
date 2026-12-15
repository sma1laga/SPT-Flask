"""Regression tests for the procedural transform-demo images."""
import numpy as np
import pytest

from pages.image_frequency_transforms import (
    GENERATED_IMAGES, generated_image, _load_image, cached_block_dct, dct_views,
)


@pytest.mark.parametrize('name', GENERATED_IMAGES)
def test_generated_images_are_valid_8bit_patterns(name):
    image = generated_image(name)
    assert image.shape == (256, 256)
    assert np.min(image) >= 0 and np.max(image) <= 255
    assert np.array_equal(image, np.rint(image))
    assert np.std(image) > 0
    assert np.array_equal(image, generated_image(name))


def test_generated_stripes_orientation():
    vertical = generated_image('vertical_stripes')
    horizontal = generated_image('horizontal_stripes')
    np.testing.assert_array_equal(vertical, horizontal.T)
    assert np.all(vertical[0] == vertical[-1])
    assert np.all(horizontal[:, 0] == horizontal[:, -1])


@pytest.mark.parametrize("name", GENERATED_IMAGES)
def test_generated_image_roundtrip(name, tmp_path):
    folder = str(tmp_path)
    image = _load_image(folder, name)
    coefficients = cached_block_dct(folder, name, 8)
    assert not image.flags.writeable
    assert not coefficients.flags.writeable
    result = dct_views(image, 8, np.ones((8, 8), dtype=bool), coefficients)
    assert result["reconstruction"] == result["original"]
    assert result["retained_energy"] == pytest.approx(1.0)
    assert result["psnr"] is None
