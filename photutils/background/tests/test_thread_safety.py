# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tests that the background tools are safe for concurrent use.

The estimator classes are stateless after construction. With the
default string-based ``cenfunc`` and ``stdfunc`` options, sigma
clipping routes through astropy's fast C implementation, which computes
its clipping bounds in local variables, so concurrent calls on a
shared estimator instance produce results identical to serial calls.
A `~astropy.stats.SigmaClip` instance with callable or biweight
``cenfunc``/``stdfunc`` options stores its bounds on the instance during
calls and must not be shared between threads.

`~photutils.background.Background2D` copies the input data before
inserting NaN values for masked pixels, so concurrent constructions may
share input arrays. After construction, the instance is immutable except
for two idempotent cached properties, so concurrent property reads on a
shared instance are safe.

`~photutils.background.LocalBackground` holds no mutable state and
computes the standard estimators through batched compiled kernels.
"""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_equal

from photutils.background import (Background2D, BiweightLocationBackground,
                                  BiweightScaleBackgroundRMS, LocalBackground,
                                  MADStdBackgroundRMS, MeanBackground,
                                  MedianBackground, MMMBackground,
                                  ModeEstimatorBackground,
                                  SExtractorBackground, StdBackgroundRMS)
from photutils.utils.tests.thread_test_helpers import fail_on_warning

N_THREADS = 8
N_ITERATIONS = 10

pytestmark = [pytest.mark.force_parallel_threads(N_THREADS),
              pytest.mark.iterations(N_ITERATIONS)]


@pytest.fixture(name='image_data')
def fixture_image_data():
    """
    A shared image with sources, outliers, and a mask.
    """
    rng = np.random.default_rng(0)
    data = rng.normal(loc=5.0, scale=2.0, size=(90, 90))
    data[20:25, 30:35] += 100.0  # source
    data[60, 70] = 1000.0  # outlier for sigma clipping
    mask = np.zeros(data.shape, dtype=bool)
    mask[40:45, 40:45] = True
    return data, mask


BKG_ESTIMATORS = [MeanBackground, MedianBackground,
                  ModeEstimatorBackground, MMMBackground,
                  SExtractorBackground, BiweightLocationBackground]
RMS_ESTIMATORS = [StdBackgroundRMS, MADStdBackgroundRMS,
                  BiweightScaleBackgroundRMS]


@pytest.fixture(name='shared_estimator')
def fixture_shared_estimator(estimator_cls, image_data):
    """
    Return a shared estimator instance and its serial results for the
    whole image and for each row.
    """
    data, _ = image_data
    estimator = estimator_cls()
    return estimator, estimator(data), estimator(data, axis=1)


@pytest.mark.parametrize('estimator_cls',
                         BKG_ESTIMATORS + RMS_ESTIMATORS)
def test_concurrent_estimator_calls(shared_estimator, image_data):
    """
    Test that concurrent calls to a shared estimator instance with
    default sigma clipping return results identical to serial calls
    and do not modify the shared input data.
    """
    estimator, expected_scalar, expected_rows = shared_estimator
    data, _ = image_data
    data_orig = data.copy()
    with fail_on_warning():
        scalar = estimator(data)
        rows = estimator(data, axis=1)
    assert_equal(scalar, expected_scalar)
    assert_equal(rows, expected_rows)
    assert_equal(data, data_orig)


@pytest.fixture(name='bkg2d_kwargs')
def fixture_bkg2d_kwargs(n_threads, image_data):
    """
    Return the Background2D keyword arguments for the construction
    test.
    """
    _, mask = image_data
    return {'mask': mask, 'exclude_percentile': 50.0,
            'n_threads': n_threads}


@pytest.fixture(name='bkg2d_reference')
def fixture_bkg2d_reference(bkg2d_kwargs, image_data):
    """
    Return a serially constructed Background2D instance.

    A box size that does not evenly divide the data shape exercises
    the extra row, column, and corner box paths.
    """
    data, _ = image_data
    return Background2D(data, (25, 25), **bkg2d_kwargs)


@pytest.mark.force_parallel_threads(4)
@pytest.mark.parametrize('n_threads', [1, 2])
def test_concurrent_background2d_construction(bkg2d_reference, bkg2d_kwargs,
                                              image_data):
    """
    Test that concurrent Background2D constructions sharing the input
    data and mask arrays return results identical to a serial
    construction and do not modify the shared inputs.

    With ``n_threads`` > 1, each construction also runs its own
    internal thread pool, exercising nested threading.
    """
    data, _ = image_data
    data_orig = data.copy()
    with fail_on_warning():
        bkg = Background2D(data, (25, 25), **bkg2d_kwargs)
        result = (bkg.background_mesh, bkg.background_rms_mesh,
                  bkg.background, bkg.background_rms)
    assert_equal(result[0], bkg2d_reference.background_mesh)
    assert_equal(result[1], bkg2d_reference.background_rms_mesh)
    # The multithreaded full-size interpolation is identical up to
    # floating-point rounding.
    assert_allclose(result[2], bkg2d_reference.background)
    assert_allclose(result[3], bkg2d_reference.background_rms)
    assert_equal(data, data_orig)


def _make_shared_bkg2d(data, mask):
    """
    Return the Background2D instance for the shared-instance test.
    """
    return Background2D(data, (30, 30), mask=mask, exclude_percentile=50.0)


@pytest.fixture(name='shared_bkg2d')
def fixture_shared_bkg2d(image_data):
    """
    Return one new Background2D instance per test iteration and the
    serial property values.

    Each iteration reads a new instance so that every iteration
    exercises the cold first accesses of the cached properties.
    """
    reference = _make_shared_bkg2d(*image_data)
    expected = (reference.background, reference.background_rms,
                reference.background_median,
                reference.background_rms_median,
                reference.n_pixels_map)
    bkgs = [_make_shared_bkg2d(*image_data) for _ in range(N_ITERATIONS)]
    return bkgs, expected


def test_concurrent_background2d_shared_instance(shared_bkg2d,
                                                 iteration_index):
    """
    Test that concurrent property reads on a shared Background2D
    instance, including the cold first accesses of the cached median
    properties, return results identical to serial reads.
    """
    bkgs, expected = shared_bkg2d
    bkg = bkgs[iteration_index]
    with fail_on_warning():
        result = (bkg.background, bkg.background_rms,
                  bkg.background_median, bkg.background_rms_median,
                  bkg.n_pixels_map)
    for value, expect in zip(result, expected, strict=True):
        assert_equal(value, expect)


LOCAL_BKG_X = np.array([20.0, 45.5, 70.0])
LOCAL_BKG_Y = np.array([25.0, 45.5, 65.0])


@pytest.fixture(name='shared_local_bkg')
def fixture_shared_local_bkg(bkg_estimator, image_data):
    """
    Return a shared LocalBackground instance and its serial result.
    """
    data, mask = image_data
    local_bkg = LocalBackground(5, 10, bkg_estimator=bkg_estimator)
    return local_bkg, local_bkg(data, LOCAL_BKG_X, LOCAL_BKG_Y, mask=mask)


@pytest.mark.parametrize('bkg_estimator', [None, np.nanmedian],
                         ids=['default', 'callable'])
def test_concurrent_local_background(shared_local_bkg, image_data):
    """
    Test that concurrent calls to a shared LocalBackground instance
    return results identical to a serial call, for both a standard
    estimator (batched kernel path) and a custom estimator callable
    (per-aperture loop path).
    """
    local_bkg, expected = shared_local_bkg
    data, mask = image_data
    with fail_on_warning():
        result = local_bkg(data, LOCAL_BKG_X, LOCAL_BKG_Y, mask=mask)
    assert_equal(result, expected)
