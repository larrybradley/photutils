# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tests that the centroid functions are thread-safe and return identical
results when run concurrently from multiple threads.

The centroid functions hold no shared mutable state. There are no
module-level caches, each call creates its own fitter instance,
and fit nonconvergence is detected from the fitter's ``fit_info``
rather than by capturing warnings (``warnings.catch_warnings``
mutates process-global state). The convergence-warning test turns
warnings into errors itself (rather than relying on the pytest
``filterwarnings`` configuration, which is absent when pytest runs with
``-p no:warnings``), so any spurious warning raised in a worker thread
(e.g., a cross-thread "fit may not have converged" injection) fails the
corresponding future.
"""

import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from photutils.centroids import (centroid_1dg, centroid_2dg, centroid_com,
                                 centroid_quadratic, centroid_sources)
from photutils.centroids.tests.helpers import make_gaussian_source
from photutils.utils.tests.thread_test_helpers import fail_on_warning

N_THREADS = 8
N_CALLS_PER_THREAD = 4

CENTROID_FUNCS = [centroid_com, centroid_quadratic, centroid_1dg,
                  centroid_2dg]

# Centroid functions that accept an error keyword
ERROR_FUNCS = (centroid_1dg, centroid_2dg)


@pytest.fixture(name='source_data', scope='module')
def fixture_source_data():
    """
    Create a single-source cutout with a mask and an error array.
    """
    data = make_gaussian_source((51, 51), 10.0, 24.7, 25.2, 3.0, 3.0, 0)
    mask = np.zeros(data.shape, dtype=bool)
    mask[10, 10] = True
    error = np.sqrt(np.abs(data))
    return data, mask, error


def _centroid(func, data, mask, error):
    """
    Return the centroid of the data computed with the given centroid
    function.
    """
    kwargs = {'mask': mask}
    if func in ERROR_FUNCS:
        kwargs['error'] = error
    return func(data, **kwargs)


@pytest.fixture(name='expected_centroids', scope='module')
def fixture_expected_centroids(source_data):
    """
    Return the serial centroids, keyed by centroid function.
    """
    return {func: _centroid(func, *source_data) for func in CENTROID_FUNCS}


@pytest.mark.force_parallel_threads(N_THREADS)
@pytest.mark.iterations(N_CALLS_PER_THREAD)
@pytest.mark.parametrize('centroid_func', CENTROID_FUNCS)
def test_concurrent_centroid_calls(source_data, expected_centroids,
                                   centroid_func):
    """
    Test that concurrent calls to each centroid function on shared
    input arrays return results identical to a serial call.
    """
    with fail_on_warning():
        result = _centroid(centroid_func, *source_data)
    assert_array_equal(result, expected_centroids[centroid_func])


@pytest.mark.force_parallel_threads(N_THREADS)
@pytest.mark.iterations(N_CALLS_PER_THREAD)
def test_mixed_concurrent_centroid_calls(source_data, expected_centroids,
                                         thread_index, iteration_index):
    """
    Test all of the centroid functions running interleaved in several
    threads.

    Mixing the functions surfaces cross-call interference (e.g., the
    previous warning-capture convergence detection in centroid_2dg could
    suppress another thread's warnings or inject a spurious convergence
    warning into it). Each thread changes the function it calls in
    every iteration.
    """
    index = (thread_index + iteration_index) % len(CENTROID_FUNCS)
    func = CENTROID_FUNCS[index]
    with fail_on_warning():
        result = _centroid(func, *source_data)
    assert_array_equal(result, expected_centroids[func])


def test_concurrent_convergence_warning_isolation():
    """
    Test that converging centroid_2dg fits stay warning-free while
    nonconverging fits warn concurrently in other threads.

    With the previous warning-capture convergence detection, a
    nonconverging fit in one thread could inject its warning into
    a converging fit in another thread (or have its own warning
    suppressed). Warnings are turned into errors for the duration of
    the thread pool (in the main thread, so that all worker threads see
    the same filter), so an injected warning would fail the converging
    futures below and a missing warning would fail the nonconverging
    futures.
    """
    good_data = make_gaussian_source((51, 51), 10.0, 24.7, 25.2, 3.0,
                                     3.0, 0)
    # The large offset makes the fit hit the maximum number of function
    # evaluations without converging
    bad_data = good_data + 100000.0

    def good_task():
        return centroid_2dg(good_data)

    def bad_task():
        try:
            centroid_2dg(bad_data)
        except Warning as exc:
            return str(exc)
        return 'no warning'

    expected = good_task()
    with (warnings.catch_warnings(),
          ThreadPoolExecutor(max_workers=N_THREADS) as executor):
        warnings.simplefilter('error')
        good_futures = [executor.submit(good_task)
                        for _ in range(N_THREADS * N_CALLS_PER_THREAD)]
        bad_futures = [executor.submit(bad_task)
                       for _ in range(N_THREADS * N_CALLS_PER_THREAD)]
        for future in good_futures:
            assert_array_equal(future.result(), expected)
        for future in bad_futures:
            assert 'fit may' in future.result()


CENTROID_SOURCES_XPOS = [25.0, 75.0]
CENTROID_SOURCES_YPOS = [30.0, 70.0]


def _centroid_sources(data, error):
    """
    Return the centroid_sources result for the two-source image.
    """
    return centroid_sources(data, CENTROID_SOURCES_XPOS,
                            CENTROID_SOURCES_YPOS, box_size=21,
                            centroid_func=centroid_2dg, error=error)


@pytest.fixture(name='centroid_sources_inputs')
def fixture_centroid_sources_inputs():
    """
    Return a two-source image, its error array, and the serial
    centroid_sources result.
    """
    xpos = CENTROID_SOURCES_XPOS
    ypos = CENTROID_SOURCES_YPOS
    data = (make_gaussian_source((100, 100), 10.0, xpos[0], ypos[0],
                                 4.0, 4.0, 0)
            + make_gaussian_source((100, 100), 10.0, xpos[1], ypos[1],
                                   4.0, 4.0, 0))
    error = np.ones(data.shape)
    return data, error, _centroid_sources(data, error)


@pytest.mark.force_parallel_threads(N_THREADS)
@pytest.mark.iterations(N_CALLS_PER_THREAD)
def test_concurrent_centroid_sources(centroid_sources_inputs):
    """
    Test that concurrent centroid_sources calls on a shared image
    return results identical to a serial call.
    """
    data, error, expected = centroid_sources_inputs
    with fail_on_warning():
        xcen, ycen = _centroid_sources(data, error)
    assert_array_equal(xcen, expected[0])
    assert_array_equal(ycen, expected[1])
