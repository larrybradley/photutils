# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tests that the utils tools are safe for concurrent use.

``ImageDepth.__call__`` uses only local state (a fresh per-call random
generator and a local copy of the SigmaClip instance), so concurrent
calls on a shared, seeded instance must produce results identical to
serial calls. The interpolator and coordinate tools are read-only or
pure, so concurrent calls must also match serial results.
"""

import numpy as np
import pytest
from astropy.stats import SigmaClip
from numpy.testing import assert_equal

from photutils.utils import CutoutImage, ImageDepth, ShepardIDWInterpolator
from photutils.utils._coords import make_random_xycoords
from photutils.utils.tests.thread_test_helpers import (
    check_concurrent_deepcopy, fail_on_warning)

N_THREADS = 8
N_DEPTH_ITERS = 2


@pytest.fixture(name='depth_inputs')
def fixture_depth_inputs():
    """
    Return a noise image and a source mask for the ImageDepth tests.
    """
    rng = np.random.default_rng(1)
    data = rng.normal(0.0, 1.0, (150, 150))
    mask = np.zeros(data.shape, dtype=bool)
    mask[60:80, 40:70] = True
    return data, mask


@pytest.fixture(name='shared_depth')
def fixture_shared_depth(depth_inputs):
    """
    Return a shared, seeded ImageDepth instance, its serial result, and
    its serial fluxes.
    """
    data, mask = depth_inputs
    depth = ImageDepth(3, n_sigma=5.0, n_apertures=50,
                       n_iters=N_DEPTH_ITERS, mask_pad=2, overlap=True,
                       seed=123, zeropoint=23.9, progress_bar=False)
    expected = depth(data, mask)
    return depth, expected, depth.fluxes


@pytest.mark.force_parallel_threads(N_THREADS)
@pytest.mark.iterations(3)
def test_concurrent_image_depth_shared_instance(shared_depth, depth_inputs):
    """
    Test that concurrent calls on a shared, seeded ImageDepth instance
    return results identical to a serial call and leave the result
    attributes consistent.
    """
    depth, expected, expected_fluxes = shared_depth
    data, mask = depth_inputs
    with fail_on_warning():
        result = depth(data, mask)
    assert_equal(result, expected)

    # The result attributes always reflect a single completed call.
    assert len(depth.fluxes) == N_DEPTH_ITERS
    assert len(depth.apertures) == N_DEPTH_ITERS
    assert len(depth.flux_limits) == N_DEPTH_ITERS
    for fluxes, fluxes_exp in zip(depth.fluxes, expected_fluxes, strict=True):
        assert_equal(fluxes, fluxes_exp)


def _make_depth(sigma_clip):
    """
    Return a seeded ImageDepth instance that uses the input SigmaClip
    instance.
    """
    return ImageDepth(3, n_sigma=5.0, n_apertures=50, n_iters=1,
                      mask_pad=2, overlap=True, seed=42,
                      sigma_clip=sigma_clip, progress_bar=False)


@pytest.fixture(name='shared_sigma_clip')
def fixture_shared_sigma_clip(depth_inputs):
    """
    Return a shared SigmaClip instance and the serial ImageDepth result
    that uses it.
    """
    sigma_clip = SigmaClip(sigma=3.0, maxiters=5)
    return sigma_clip, _make_depth(sigma_clip)(*depth_inputs)


@pytest.mark.force_parallel_threads(N_THREADS)
@pytest.mark.iterations(3)
def test_concurrent_image_depth_shared_sigma_clip(shared_sigma_clip,
                                                  depth_inputs):
    """
    Test that ImageDepth instances sharing a user-input SigmaClip
    instance can run concurrently, producing results identical to
    serial calls (each call must use a local copy of the SigmaClip
    instance).
    """
    sigma_clip, expected = shared_sigma_clip
    with fail_on_warning():
        result = _make_depth(sigma_clip)(*depth_inputs)
    assert_equal(result, expected)


@pytest.fixture(name='shared_idw')
def fixture_shared_idw():
    """
    Return a shared ShepardIDWInterpolator, the query positions, and
    the serial result.
    """
    rng = np.random.default_rng(0)
    coords = rng.random((500, 2))
    values = np.sin(coords[:, 0] + coords[:, 1])
    interp = ShepardIDWInterpolator(coords, values)
    positions = rng.random((100, 2))
    return interp, positions, interp(positions)


@pytest.mark.force_parallel_threads(N_THREADS)
@pytest.mark.iterations(10)
def test_concurrent_idw_interpolator(shared_idw):
    """
    Test that concurrent queries of a shared ShepardIDWInterpolator
    return results identical to a serial call.
    """
    interp, positions, expected = shared_idw
    with fail_on_warning():
        result = interp(positions)
    assert_equal(result, expected)


RANDOM_XYCOORDS_ARGS = (100, (0, 500), (0, 300))
RANDOM_XYCOORDS_KWARGS = {'min_separation': 2.0, 'seed': 7}


@pytest.fixture(name='random_xycoords')
def fixture_random_xycoords():
    """
    Return the serial result of a seeded make_random_xycoords call.
    """
    return make_random_xycoords(*RANDOM_XYCOORDS_ARGS,
                                **RANDOM_XYCOORDS_KWARGS)


@pytest.mark.force_parallel_threads(N_THREADS)
@pytest.mark.iterations(10)
def test_concurrent_make_random_xycoords(random_xycoords):
    """
    Test that concurrent seeded make_random_xycoords calls return
    results identical to a serial call.
    """
    with fail_on_warning():
        result = make_random_xycoords(*RANDOM_XYCOORDS_ARGS,
                                      **RANDOM_XYCOORDS_KWARGS)
    assert_equal(result, random_xycoords)


def test_concurrent_cutout_image_deepcopy():
    """
    Regression test that a shared CutoutImage can be deep copied while
    other threads compute its cached properties.
    """
    data = np.arange(400.0).reshape(20, 20)
    check_concurrent_deepcopy(lambda: CutoutImage(data, (8, 15), (5, 7)))
