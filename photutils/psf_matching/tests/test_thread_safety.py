# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tests that the psf_matching tools are safe for concurrent use.

The kernel-making functions are pure (they copy their inputs and hold no
module-level mutable state) and the window classes are immutable after
construction, so concurrent calls must produce results identical to
serial calls and must not modify shared inputs.
"""

import pytest
from numpy.testing import assert_equal

from photutils.psf_matching import (SplitCosineBellWindow, make_kernel,
                                    make_wiener_kernel, resize_psf)
from photutils.utils.tests.thread_test_helpers import fail_on_warning

pytestmark = [pytest.mark.force_parallel_threads(8),
              pytest.mark.iterations(25)]

MAKE_KERNEL_WINDOW = SplitCosineBellWindow(alpha=0.2, beta=0.3)


@pytest.fixture(name='kernel')
def fixture_kernel(psf1, psf2):
    """
    Return the serial make_kernel result.
    """
    return make_kernel(psf1, psf2, window=MAKE_KERNEL_WINDOW)


def test_concurrent_make_kernel(psf1, psf2, kernel):
    """
    Test that concurrent make_kernel calls on shared input arrays
    return results identical to a serial call and do not modify the
    inputs.
    """
    psf1_orig = psf1.copy()
    psf2_orig = psf2.copy()
    with fail_on_warning():
        result = make_kernel(psf1, psf2, window=MAKE_KERNEL_WINDOW)
    assert_equal(result, kernel)
    assert_equal(psf1, psf1_orig)
    assert_equal(psf2, psf2_orig)


@pytest.fixture(name='wiener_kernel')
def fixture_wiener_kernel(psf1, psf2):
    """
    Return the serial make_wiener_kernel result.
    """
    return make_wiener_kernel(psf1, psf2, penalty='laplacian')


def test_concurrent_make_wiener_kernel(psf1, psf2, wiener_kernel):
    """
    Test that concurrent make_wiener_kernel calls with a penalty
    return results identical to a serial call.
    """
    with fail_on_warning():
        result = make_wiener_kernel(psf1, psf2, penalty='laplacian')
    assert_equal(result, wiener_kernel)


@pytest.fixture(name='resized_psf')
def fixture_resized_psf(psf1):
    """
    Return the serial resize_psf result.
    """
    return resize_psf(psf1, 0.1, 0.05)


def test_concurrent_resize_psf(psf1, resized_psf):
    """
    Test that concurrent resize_psf calls on a shared input array
    return results identical to a serial call and do not modify the
    input.
    """
    psf1_orig = psf1.copy()
    with fail_on_warning():
        result = resize_psf(psf1, 0.1, 0.05)
    assert_equal(result, resized_psf)
    assert_equal(psf1, psf1_orig)


SHARED_WINDOW = SplitCosineBellWindow(alpha=0.4, beta=0.3)
WINDOW_SHAPES = [(25, 25), (51, 51), (25, 51), (51, 25)]


@pytest.fixture(name='windows')
def fixture_windows():
    """
    Return the serial window arrays for each shape.
    """
    return [SHARED_WINDOW(shape) for shape in WINDOW_SHAPES]


def test_concurrent_shared_window_instance(windows):
    """
    Test that a single window instance shared across threads returns
    identical results for concurrent calls with different shapes.
    """
    with fail_on_warning():
        results = [SHARED_WINDOW(shape) for shape in WINDOW_SHAPES]
    for result, expect in zip(results, windows, strict=True):
        assert_equal(result, expect)
