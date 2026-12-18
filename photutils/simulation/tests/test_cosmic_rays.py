# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tests for the cosmic_rays module.
"""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_equal

from photutils.simulation import LogUniform, Uniform, make_cosmic_ray_image


def _is_interior(image, margin):
    """
    Return whether all nonzero pixels are at least ``margin`` pixels
    from the image edges.
    """
    yy, xx = np.nonzero(image)
    ny, nx = image.shape
    return (yy.min() >= margin and xx.min() >= margin
            and yy.max() < ny - margin and xx.max() < nx - margin)


@pytest.mark.parametrize('length', [10.0, 0.01])
def test_cosmic_ray_image_flux_conserved(length):
    """
    Test that a track inside the image deposits all of its flux.
    """
    n_interior = 0
    for seed in range(20):
        image, _ = make_cosmic_ray_image((100, 100), 1, flux=1000.0,
                                         length=length, rng=seed)
        if _is_interior(image, 2):
            n_interior += 1
            assert_allclose(image.sum(), 1000.0, rtol=1e-10)
    assert n_interior > 0


def test_cosmic_ray_image_track_length():
    """
    Test that a track extends over its length.
    """
    image, _ = make_cosmic_ray_image((200, 200), 1, flux=1000.0,
                                     length=40.0, width=0.5, rng=0)
    yy, xx = np.nonzero(image > 1.0)
    extent = np.hypot(np.ptp(xx), np.ptp(yy))
    assert 35 < extent < 45


def test_cosmic_ray_image_edge_loses_flux():
    image, _ = make_cosmic_ray_image((40, 40), 50, flux=1000.0, rng=0)
    assert 0 < image.sum() < 50 * 1000.0
    assert np.all(image >= 0)


@pytest.mark.parametrize('threshold', [0.0, 1.0, 50.0])
def test_cosmic_ray_mask(threshold):
    image, mask = make_cosmic_ray_image((100, 120), 10,
                                        mask_threshold=threshold, rng=0)
    assert image.shape == (100, 120)
    assert mask.dtype == bool
    assert_equal(mask, image > threshold)


def test_cosmic_ray_image_default_flux():
    """
    Test that the default tracks have fluxes from 500 to 2000.
    """
    for seed in range(20):
        image, _ = make_cosmic_ray_image((200, 200), 1, length=5.0,
                                         rng=seed)
        if _is_interior(image, 2):
            assert 500 <= image.sum() <= 2000


def test_cosmic_ray_image_zero():
    image, mask = make_cosmic_ray_image((10, 12), 0, rng=0)
    assert_equal(image, np.zeros((10, 12)))
    assert not np.any(mask)


def test_cosmic_ray_image_values():
    image, _ = make_cosmic_ray_image(50, 2, flux=[100.0, 200.0],
                                     length=[5.0, 6.0], rng=0)
    assert image.shape == (50, 50)
    image, _ = make_cosmic_ray_image(50, 3, flux=LogUniform(10, 1000),
                                     length=Uniform(1, 10), rng=0)
    assert image.sum() > 0

    match = 'must be a 1D array with one value for each of the 3'
    with pytest.raises(ValueError, match=match):
        make_cosmic_ray_image(50, 3, flux=[100.0, 200.0])


def test_cosmic_ray_image_rng():
    image1, _ = make_cosmic_ray_image((50, 50), 5, rng=0)
    image2, _ = make_cosmic_ray_image((50, 50), 5, rng=0)
    assert_equal(image1, image2)
    rng = np.random.default_rng(0)
    image1, _ = make_cosmic_ray_image((50, 50), 5, rng=rng)
    image2, _ = make_cosmic_ray_image((50, 50), 5, rng=rng)
    assert not np.array_equal(image1, image2)


@pytest.mark.parametrize(('kwargs', 'error', 'match'), [
    ({'width': 0}, ValueError, 'width must be'),
    ({'width': np.inf}, ValueError, 'width must be'),
    ({'mask_threshold': -1.0}, ValueError, 'mask_threshold must be'),
    ({'flux': -5.0}, ValueError, 'flux must be positive'),
    ({'length': 0.0}, ValueError, 'length must be positive'),
    ({'flux': (500, 2000)}, TypeError, 'flux must be a number'),
])
def test_cosmic_ray_image_inputs(kwargs, error, match):
    with pytest.raises(error, match=match):
        make_cosmic_ray_image((50, 50), 3, **kwargs)


def test_cosmic_ray_image_shape_inputs():
    with pytest.raises(ValueError, match='shape'):
        make_cosmic_ray_image((0, 10), 3)
    with pytest.raises(ValueError, match='n_cosmic_rays must be'):
        make_cosmic_ray_image((10, 10), -1)


def test_cosmic_ray_image_small_width():
    """
    Test that a very narrow track has finite values and keeps its flux.
    """
    n_interior = 0
    for seed in range(20):
        image, _ = make_cosmic_ray_image((100, 100), 1, flux=1000.0,
                                         length=10.0, width=1e-3, rng=seed)
        assert np.all(np.isfinite(image))
        if _is_interior(image, 2):
            n_interior += 1
            assert_allclose(image.sum(), 1000.0, rtol=1e-10)
    assert n_interior > 0
