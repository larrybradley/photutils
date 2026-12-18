# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tests for the snr module.
"""

import astropy.units as u
import numpy as np
import pytest
from astropy.table import QTable
from astropy.utils.masked import Masked
from numpy.testing import assert_allclose, assert_equal

from photutils.psf import CircularGaussianPRF, CircularGaussianPSF
from photutils.simulation import SersicSource, make_image, optimal_snr


@pytest.fixture
def stars():
    return QTable({'x': [20.3, 40.7], 'y': [25.8, 12.2],
                   'flux': [100.0, 400.0]})


def test_optimal_snr_prf(stars):
    error = np.full((50, 60), 2.0)
    snr = optimal_snr(CircularGaussianPRF(fwhm=3.0), stars, error)
    assert_equal(np.round(snr, 2), [10.8, 43.18])


@pytest.mark.parametrize('kwargs', [
    {'psf_model': CircularGaussianPRF(fwhm=2.0), 'n_nodes': 2},
    {'psf_model': CircularGaussianPRF(fwhm=2.0), 'oversample': 3},
    {'model_shape': 15},
])
def test_optimal_snr_matches_make_image(kwargs):
    """
    Test that each source is rendered exactly as by make_image.
    """
    sources = QTable({'x': [20.3, 40.1, 29.6], 'y': [25.8, 12.2, 30.4],
                      'flux': [100.0, 400.0, 250.0],
                      'r_eff': [1.0, 2.5, 0.7]})
    shape = (50, 60)
    sigma = 1.5
    snr = optimal_snr(SersicSource(n=2), sources, np.full(shape, sigma),
                      **kwargs)
    for i in range(len(sources)):
        image = make_image(shape, SersicSource(n=2), sources[i:i + 1],
                           **kwargs)
        assert_allclose(snr[i], np.sqrt(np.sum(image**2)) / sigma,
                        rtol=1e-12)


def test_optimal_snr_point_sampled_model(stars):
    """
    Test a point-sampled model with the Gauss-Legendre integration.
    """
    error = np.full((50, 60), 2.0)
    snr = optimal_snr(CircularGaussianPSF(fwhm=3.0), stars, error,
                      n_nodes=4)
    expected = optimal_snr(CircularGaussianPRF(fwhm=3.0), stars, error)
    assert_allclose(snr, expected, rtol=1e-4)


def test_optimal_snr_nan():
    shape = (50, 60)
    model = CircularGaussianPRF(fwhm=3.0)
    sources = QTable({'x': [20.3, 20.3, 1e4, -0.5],
                      'y': [25.0, 25.8, 5, 25.0],
                      'flux': [100.0, np.nan, 100.0, 100.0]})
    snr = optimal_snr(model, sources, np.full(shape, 2.0))
    assert np.isfinite(snr[0])
    assert np.isnan(snr[1])
    assert np.isnan(snr[2])

    # A source centered on the image edge keeps half of the sum of its
    # squared signal
    assert_allclose(snr[3], snr[0] / np.sqrt(2), rtol=1e-6)

    # No pixel under the source has a usable error
    error = np.full(shape, 2.0)
    error[15:37, 10:31] = np.nan
    error[20:30, 15:25] = 0.0
    snr = optimal_snr(model, sources[:1], error)
    assert np.isnan(snr[0])


def test_optimal_snr_error_pixels_excluded(stars):
    model = CircularGaussianPRF(fwhm=3.0)
    error = np.full((50, 60), 2.0)
    snr = optimal_snr(model, stars[:1], error)[0]
    image = make_image((50, 60), model, stars[:1])
    for value in (np.inf, 0.0, -1.0, np.nan):
        error[26, 20] = value
        expected = np.sqrt(snr**2 - (image[26, 20] / 2.0)**2)
        assert_allclose(optimal_snr(model, stars[:1], error), expected)


def test_optimal_snr_units(stars):
    model = CircularGaussianPRF(fwhm=3.0)
    error = np.full((50, 60), 2.0)
    expected = optimal_snr(model, stars, error)
    sources = stars.copy()
    sources['flux'] = sources['flux'] * u.Jy
    snr = optimal_snr(model, sources, error * 1000 * u.mJy)
    assert not isinstance(snr, u.Quantity)
    assert_allclose(snr, expected)

    match = 'error must have units because the model output has units'
    with pytest.raises(ValueError, match=match):
        optimal_snr(model, sources, error)
    match = 'error must not have units because the model output has no'
    with pytest.raises(ValueError, match=match):
        optimal_snr(model, stars, error * u.Jy)
    match = 'error units must be convertible to the model output units'
    with pytest.raises(ValueError, match=match):
        optimal_snr(model, sources, error * u.m)


def test_optimal_snr_empty(stars):
    snr = optimal_snr(CircularGaussianPRF(), stars[:0], np.ones((10, 10)))
    assert snr.shape == (0,)
    assert snr.dtype == float


def test_optimal_snr_inputs(stars):
    match = 'error must be a 2D array'
    with pytest.raises(ValueError, match=match):
        optimal_snr(CircularGaussianPRF(), stars, np.ones(10))
    match = 'model must be a Model instance'
    with pytest.raises(TypeError, match=match):
        optimal_snr('model', stars, np.ones((10, 10)))
    match = 'model is already integrated over the pixels, so n_nodes'
    with pytest.raises(TypeError, match=match):
        optimal_snr(CircularGaussianPRF(), stars, np.ones((10, 10)),
                    n_nodes=2)


def test_optimal_snr_masked_error(stars):
    error = np.full((50, 60), 2.0)
    mask = np.ones(error.shape, dtype=bool)
    match = 'error must not be a masked array'
    with pytest.raises(TypeError, match=match):
        optimal_snr(CircularGaussianPRF(fwhm=3.0), stars,
                    np.ma.array(error, mask=mask))
    sources = stars.copy()
    sources['flux'] = sources['flux'] * u.Jy
    with pytest.raises(TypeError, match=match):
        optimal_snr(CircularGaussianPRF(fwhm=3.0), sources,
                    Masked(error * u.Jy, mask=mask))
