# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tests for the noise module.
"""

import astropy.units as u
import numpy as np
import pytest
from astropy.convolution import Box2DKernel, Gaussian2DKernel
from astropy.utils.masked import Masked
from numpy.testing import assert_allclose, assert_equal

from photutils.simulation import (apply_poisson_noise, make_gaussian_noise,
                                  noise_correlation_factor)


def test_apply_poisson_noise():
    """
    Test if Poisson noise is applied correctly.
    """
    shape = (100, 100)
    data = np.ones(shape)
    result = apply_poisson_noise(data)
    assert result.shape == shape
    assert_allclose(result.mean(), 1.0, atol=1.0)


def test_apply_poisson_noise_dtype():
    """
    Test that the output has the same data type as a floating-point
    input.
    """
    for dtype in (np.float32, np.float64):
        data = np.full((10, 10), 5.0, dtype=dtype)
        result = apply_poisson_noise(data, rng=0)
        assert result.dtype == dtype


@pytest.mark.parametrize(('dtype', 'value'), [(np.uint8, 250),
                                              (np.int16, 32_700),
                                              (np.uint16, 65_500)])
def test_apply_poisson_noise_integer(dtype, value):
    """
    Test that counts larger than the maximum of an integer input dtype
    do not wrap around.
    """
    data = np.full((100, 100), value, dtype=dtype)
    result = apply_poisson_noise(data, rng=0)
    assert result.dtype == np.int64
    assert result.max() > np.iinfo(dtype).max
    assert_allclose(result.mean(), value, rtol=0.01)


def test_apply_poisson_noise_float16():
    """
    Test that float16 input gives float32 counts that do not overflow.
    """
    data = np.full((100, 100), 65_500, dtype=np.float16)
    result = apply_poisson_noise(data, rng=0)
    assert result.dtype == np.float32
    assert np.all(np.isfinite(result))
    assert_allclose(result.mean(), 65_500, rtol=0.01)


@pytest.mark.parametrize(('value', 'dtype'), [(5, np.int64),
                                              (5.0, np.float64)])
def test_apply_poisson_noise_scalar(value, dtype):
    """
    Test that a scalar input gives a 0-d array.
    """
    result = apply_poisson_noise(value, rng=0)
    assert isinstance(result, np.ndarray)
    assert result.shape == ()
    assert result.dtype == dtype


def test_apply_poisson_noise_seed():
    """
    Test if Poisson noise is reproducible with a given seed.
    """
    shape = (100, 100)
    data = np.ones(shape) * 10.0
    result1 = apply_poisson_noise(data, rng=12345)
    result2 = apply_poisson_noise(data, rng=12345)
    assert_allclose(result1, result2)


def test_apply_poisson_noise_negative():
    """
    Test if negative image values raises ValueError.
    """
    shape = (100, 100)
    data = np.zeros(shape) - 1.0
    match = 'data must not contain any negative values'
    with pytest.raises(ValueError, match=match):
        apply_poisson_noise(data)


def test_apply_poisson_noise_nonfinite():
    """
    Test if nonfinite image values raise ValueError.
    """
    match = 'data must not contain any nonfinite values'
    for value in (np.nan, np.inf, -np.inf):
        data = np.array([[1.0, value], [2.0, 3.0]])
        with pytest.raises(ValueError, match=match):
            apply_poisson_noise(data)


@pytest.mark.parametrize('data', [
    np.ma.array([1.0, 2.0], mask=[False, True]),
    Masked([1.0, 2.0], mask=[False, True]),
    [1.0, 2.0] * u.electron])
def test_apply_poisson_noise_masked_or_units(data):
    """
    Test that masked arrays and Quantity inputs raise an error.
    """
    match = 'data must not be a masked array or a Quantity'
    with pytest.raises(TypeError, match=match):
        apply_poisson_noise(data)


@pytest.mark.parametrize('data', [None, 'a', [True, False], [1j, 2.0]])
def test_apply_poisson_noise_not_real(data):
    match = 'data must be an array of real numbers'
    with pytest.raises(TypeError, match=match):
        apply_poisson_noise(data)


def test_make_gaussian_noise():
    """
    Test the shape, dtype, mean, and standard deviation of the noise.
    """
    shape = (200, 300)
    image = make_gaussian_noise(shape, sigma=2.0, rng=0)
    assert image.shape == shape
    assert image.dtype == np.float64
    assert_allclose(image.mean(), 0.0, atol=0.05)
    assert_allclose(image.std(), 2.0, rtol=0.02)

    image = make_gaussian_noise(shape, sigma=2.0, mean=-5.0, rng=0)
    assert_allclose(image.mean(), -5.0, atol=0.05)

    # A scalar shape gives a square image
    assert make_gaussian_noise(5, sigma=1.0).shape == (5, 5)

    # Zero sigma gives a constant image
    image = make_gaussian_noise((3, 4), sigma=0.0, mean=7.0)
    assert np.all(image == 7.0)


def test_make_gaussian_noise_sigma_array():
    """
    Test a 2D sigma that gives each pixel its own standard deviation.
    """
    shape = (200, 300)
    sigma = np.full(shape, 2.0)
    sigma[:, 100:200] = 5.0
    sigma[:, 200:] = 0.0
    image = make_gaussian_noise(shape, sigma=sigma, mean=3.0, rng=0)
    assert image.shape == shape
    assert image.dtype == np.float64
    assert_allclose(image[:, :100].std(), 2.0, rtol=0.02)
    assert_allclose(image[:, 100:200].std(), 5.0, rtol=0.02)
    assert np.all(image[:, 200:] == 3.0)

    # The noise is the same as that of scaled unit noise
    noise = make_gaussian_noise(shape, sigma=sigma, rng=0)
    unit_noise = make_gaussian_noise(shape, sigma=1.0, rng=0)
    assert_allclose(noise, sigma * unit_noise)

    # A constant array is the same as a scalar
    image1 = make_gaussian_noise(shape, sigma=np.full(shape, 2), rng=0)
    image2 = make_gaussian_noise(shape, sigma=2, rng=0)
    assert_allclose(image1, image2)


def test_make_gaussian_noise_sigma_array_inputs():
    """
    Test invalid sigma arrays.
    """
    shape = (2, 3)
    match = r'sigma must be a number or a 2D array with the input shape'
    for sigma in ([1.0, 2.0, 3.0], np.ones((3, 2)), np.ones((1, 1)),
                  np.ones((1, 2, 3))):
        with pytest.raises(ValueError, match=match):
            make_gaussian_noise(shape, sigma=sigma)

    match = 'sigma must contain only finite nonnegative values'
    for value in (-1.0, np.nan, np.inf):
        sigma = np.ones(shape)
        sigma[0, 1] = value
        with pytest.raises(ValueError, match=match):
            make_gaussian_noise(shape, sigma=sigma)

    match = 'sigma must be an array of real numbers'
    for dtype in (bool, complex, str):
        with pytest.raises(TypeError, match=match):
            make_gaussian_noise(shape, sigma=np.ones(shape, dtype=dtype))

    match = 'sigma must not be a masked array or a Quantity'
    for convert in (np.ma.array, Masked, u.Quantity):
        with pytest.raises(TypeError, match=match):
            make_gaussian_noise(shape, sigma=convert(np.ones(shape)))


def test_make_gaussian_noise_inputs():
    """
    Test invalid inputs to make_gaussian_noise.
    """
    shape = (100, 100)
    match = "missing 1 required keyword-only argument: 'sigma'"
    with pytest.raises(TypeError, match=match):
        make_gaussian_noise(shape)

    for mean in (None, True, '1.0', [1.0, 2.0]):
        match = 'mean must be a real number'
        with pytest.raises(TypeError, match=match):
            make_gaussian_noise(shape, sigma=1.0, mean=mean)

    for mean in (np.nan, np.inf, -np.inf):
        match = 'mean must be a finite number'
        with pytest.raises(ValueError, match=match):
            make_gaussian_noise(shape, sigma=1.0, mean=mean)

    match = "unexpected keyword argument 'distribution'"
    with pytest.raises(TypeError, match=match):
        make_gaussian_noise(shape, sigma=1.0, distribution='gaussian')


def _gaussian_noise(seed):
    return make_gaussian_noise((20, 20), sigma=2.0, rng=seed)


def _poisson_noise(seed):
    return apply_poisson_noise(np.full((20, 20), 10.0), rng=seed)


@pytest.mark.parametrize('func', [_gaussian_noise, _poisson_noise])
def test_noise_generator(func):
    """
    Test that rng can be a generator, which is advanced by each
    call.
    """
    rng = np.random.default_rng(0)
    image1 = func(rng)
    image2 = func(rng)
    assert_allclose(image1, func(0))
    assert not np.array_equal(image1, image2)


def test_make_gaussian_noise_seed():
    """
    Test that the noise is reproducible with a given seed.
    """
    shape = (100, 100)
    image1 = make_gaussian_noise(shape, sigma=2.0, rng=12345)
    image2 = make_gaussian_noise(shape, sigma=2.0, rng=12345)
    assert_allclose(image1, image2)


def test_make_gaussian_noise_no_kernel_unchanged():
    """
    Test that the default output is the white noise of the generator.
    """
    noise = make_gaussian_noise((50, 60), sigma=2.0, mean=1.0, rng=0)
    expected = np.random.default_rng(0).normal(1.0, 2.0, (50, 60))
    assert_equal(noise, expected)
    noise = make_gaussian_noise((50, 60), sigma=2.0, mean=1.0, kernel=None,
                                rng=0)
    assert_equal(noise, expected)


def test_make_gaussian_noise_kernel_std():
    """
    Test that correlated noise keeps the per-pixel standard deviation,
    including at the image edges.
    """
    kernel = Gaussian2DKernel(1.5)
    noise = make_gaussian_noise((512, 512), sigma=2.0, mean=5.0,
                                kernel=kernel, rng=0)
    assert noise.shape == (512, 512)
    assert_allclose(np.mean(noise), 5.0, atol=0.1)
    assert_allclose(np.std(noise), 2.0, rtol=0.03)
    frame = np.concatenate([noise[:5].ravel(), noise[-5:].ravel(),
                            noise[:, :5].ravel(), noise[:, -5:].ravel()])
    assert_allclose(np.std(frame), 2.0, rtol=0.05)

    # Neighboring pixels are correlated
    corr = np.corrcoef(noise[:, :-1].ravel(), noise[:, 1:].ravel())[0, 1]
    assert corr > 0.5

    # An array kernel gives the same result as a Kernel2D
    noise2 = make_gaussian_noise((512, 512), sigma=2.0, mean=5.0,
                                 kernel=kernel.array, rng=0)
    assert_allclose(noise2, noise)


def test_make_gaussian_noise_kernel_2d_sigma():
    sigma = np.ones((400, 400))
    sigma[:, 200:] = 4.0
    noise = make_gaussian_noise(sigma.shape, sigma=sigma,
                                kernel=Gaussian2DKernel(1.0), rng=0)
    assert_allclose(np.std(noise[:, :190]), 1.0, rtol=0.05)
    assert_allclose(np.std(noise[:, 210:]), 4.0, rtol=0.05)


def test_noise_correlation_factor():
    assert noise_correlation_factor(Box2DKernel(3)) == 3.0
    assert noise_correlation_factor(np.array([[0, 2.0, 0]])) == 1.0
    assert_allclose(noise_correlation_factor(Gaussian2DKernel(2.0)),
                    2 * np.sqrt(np.pi) * 2.0, rtol=0.02)


def test_correlated_noise_block_sums():
    """
    Test that the noise correlation factor gives the noise of the sum
    over a region much larger than the kernel.
    """
    kernel = Gaussian2DKernel(1.5)
    sigma = 2.0
    size = 16
    noise = make_gaussian_noise((1024, 1024), sigma=sigma, kernel=kernel,
                                rng=1)
    blocks = noise.reshape(1024 // size, size, 1024 // size, size)
    sums = blocks.sum(axis=(1, 3))
    ratio = np.std(sums) / (size * sigma)
    assert_allclose(ratio, noise_correlation_factor(kernel), rtol=0.15)


@pytest.mark.parametrize('kernel', [np.ones(3), np.full((3, 3), np.nan),
                                    np.zeros((3, 3))])
def test_noise_kernel_inputs(kernel):
    match = 'kernel must (be a 2D array|have only finite values)'
    with pytest.raises(ValueError, match=match):
        make_gaussian_noise((10, 10), sigma=1.0, kernel=kernel)
    with pytest.raises(ValueError, match=match):
        noise_correlation_factor(kernel)


@pytest.mark.parametrize('kernel', [
    np.ma.array(np.ones((3, 3)), mask=np.eye(3, dtype=bool)),
    Masked(np.ones((3, 3)), mask=np.eye(3, dtype=bool)),
    np.ones((3, 3)) * u.m,
    np.ones((3, 3), dtype=complex),
])
def test_noise_kernel_types(kernel):
    with pytest.raises(TypeError, match='kernel must'):
        noise_correlation_factor(kernel)
    with pytest.raises(TypeError, match='kernel must'):
        make_gaussian_noise((10, 10), sigma=1.0, kernel=kernel)
