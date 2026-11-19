# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tools for making a source mask using the Moran's I spatial
autocorrelation statistic.
"""

import math
import warnings
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from itertools import pairwise
from numbers import Real

import numpy as np
from astropy.nddata import NDData
from astropy.units import Quantity
from astropy.utils.exceptions import AstropyUserWarning

from photutils.background._morans_i import (fill_holes, flag_sources,
                                            morans_i_rows, morans_i_rows_rects,
                                            opening)
from photutils.utils._misc import split_masked_array

__all__ = ['make_morans_i_map', 'make_morans_i_mask']

# The minimum fraction of a full patch that must be usable pixels
_MIN_PATCH_FRACTION = 0.25

# The approximate number of pixels sampled to estimate image statistics
_N_SAMPLES = 1_000_000

# The smallest sample from a regularly spaced grid of pixels that is
# used to estimate image statistics
_MIN_SAMPLES = 1000

# The approximate number of pixels in each band of rows in which the
# data and weights that the kernel cannot read are converted
_BAND_PIXELS = 2**21

# The approximate number of pixels in each block of rows in which wide
# weights are scaled to float32 values. The blocks keep the temporary
# arrays small. Much smaller blocks make the threads wait for each
# other between the many short array operations.
_BLOCK_PIXELS = 2**18

# The standard deviation of the statistic for uncorrelated noise is
# about 0.5 / patch_size. Noise that is strongly correlated between
# adjacent pixels increases it by up to about a factor of 2. A larger
# ratio than this means that the background could not be measured.
_MAX_STD_RATIO = 4.0

# If filling the holes in the flagged regions leaves fewer than this
# fraction of the pixels with a value of the statistic unflagged, the
# flagged regions enclose nearly all of the image
_MIN_UNFLAGGED_FRACTION = 0.01

# The ratio of the standard deviation to the median absolute deviation
# of a Gaussian distribution
_MAD_TO_STD = 1.482602218505602

# The mean squared value of the image is limited to this multiple of
# its robust variance. A few extreme unmasked values (e.g., hot pixels)
# would otherwise make every patch look constant.
_MAX_MEAN_SQ_RATIO = 1.0e6

# The data values are limited to this multiple of the robust standard
# deviation of the image from the value subtracted from the data. The
# patch sums are running sums, which keep the rounding error of every
# value that has passed through them. An extreme unmasked value (e.g.,
# a sentinel value) would otherwise leave an error in the sums that is
# larger than the sums of the pixels that follow it.
_MAX_ABS_RATIO = 1.0e6

# The weights are limited to within this factor of their typical value.
# The patch sums are running sums, so a weight that is much larger than
# the weights that follow it would otherwise leave an error in the sums
# that is larger than the sums of those weights.
_MAX_WEIGHT_RATIO = 1.0e6


def _sample_valid(array, valid_func):
    """
    Return a sample of the valid values of a 2D array.

    The sample is taken from a regularly spaced grid of pixels, so
    that a large array is not copied. The grid can miss the valid
    pixels if they are also regularly spaced (e.g., if every other
    column is masked) or if there are few of them. If the grid has
    fewer than ``_MIN_SAMPLES`` valid pixels, the sample is taken from
    all of the valid values instead.

    Parameters
    ----------
    array : 2D `~numpy.ndarray`
        The array.

    valid_func : callable
        A function that takes the stride of the grid along both axes
        and returns the valid pixels of ``array[::stride, ::stride]``
        as a bool array.

    Returns
    -------
    sample : 1D `~numpy.ndarray`
        The valid values on the grid, which has about ``_N_SAMPLES``
        pixels. If there are fewer than ``_MIN_SAMPLES`` of them, about
        ``_N_SAMPLES`` of all of the valid values, or all of them if
        there are fewer. It is empty only if there are no valid values.
    """
    step = max(1, math.ceil(math.sqrt(array.size / _N_SAMPLES)))
    sample = array[::step, ::step][valid_func(step)]
    if sample.size < _MIN_SAMPLES and step > 1:
        sample = array[valid_func(1)]
        sample = sample[::max(1, math.ceil(sample.size / _N_SAMPLES))]
    return sample


def _as_real_array(array, name):
    """
    Return the input as an array with a real numeric dtype.

    Object arrays are converted to float64.

    Parameters
    ----------
    array : array_like
        The input.

    name : str
        The name of the input for the error message.

    Returns
    -------
    result : `~numpy.ndarray`
        The array.

    Raises
    ------
    ValueError
        If the input does not have a real numeric dtype (e.g., if it is
        complex or an array of strings).
    """
    array = np.asarray(array)
    if array.dtype.kind == 'O':
        array = array.astype(float)
    if array.dtype.kind not in 'biuf':
        msg = f'{name} must have a real numeric dtype'
        raise ValueError(msg)
    return array


def _valid_pixels(data, mask, weights, stride):
    """
    Return the valid pixels of a regularly spaced grid of pixels.

    Parameters
    ----------
    data : 2D `~numpy.ndarray`
        The image.

    mask : 2D `~numpy.ndarray` or `None`
        The mask, where nonzero values indicate excluded pixels.

    weights : 2D `~numpy.ndarray` or `None`
        The pixel weights.

    stride : int
        The stride of the grid along both axes.

    Returns
    -------
    valid : 2D bool `~numpy.ndarray`
        The valid pixels of ``data[::stride, ::stride]``. They have a
        finite value, are not masked, and have a finite and positive
        weight.
    """
    grid = (slice(None, None, stride), slice(None, None, stride))
    valid = np.isfinite(data[grid])
    if mask is not None:
        valid &= mask[grid] == 0
    if weights is not None:
        valid &= _positive_pixels(weights, stride)
    return valid


def _finite_pixels(array, stride):
    """
    Return the finite pixels of a regularly spaced grid of pixels.

    Parameters
    ----------
    array : 2D `~numpy.ndarray`
        The array.

    stride : int
        The stride of the grid along both axes.

    Returns
    -------
    finite : 2D bool `~numpy.ndarray`
        The finite pixels of ``array[::stride, ::stride]``.
    """
    return np.isfinite(array[::stride, ::stride])


def _positive_pixels(array, stride):
    """
    Return the finite and positive pixels of a regularly spaced grid
    of pixels.

    Parameters
    ----------
    array : 2D `~numpy.ndarray`
        The array.

    stride : int
        The stride of the grid along both axes.

    Returns
    -------
    positive : 2D bool `~numpy.ndarray`
        The finite and positive pixels of ``array[::stride,
        ::stride]``.
    """
    grid = array[::stride, ::stride]
    return np.isfinite(grid) & (grid > 0)


def _image_scales(values):
    """
    Return the mean squared value of a sample of the image and the
    largest absolute value that is kept in the data.

    The mean squared value is limited to a multiple of the robust
    variance of the sample, and the largest absolute value is a multiple
    of its robust standard deviation. The robust standard deviation
    is calculated from the median absolute value of the nonzero values.
    The zero values are left out because more than half of the values
    are zero if most of the image is a constant region.

    Parameters
    ----------
    values : 1D `~numpy.ndarray`
        The sample of the image after the approximate background level
        is subtracted. Must not be empty.

    Returns
    -------
    mean_sq : float
        The mean squared value.

    max_abs : float
        The largest absolute value that is kept. It is infinite if all
        of the values are zero.
    """
    nonzero = np.abs(values[values != 0])
    if nonzero.size == 0:
        return 0.0, math.inf
    robust_std = _MAD_TO_STD * float(np.median(nonzero))
    max_abs = _MAX_ABS_RATIO * robust_std
    mean_sq = float(np.mean(np.clip(values, -max_abs, max_abs)**2))
    return min(mean_sq, _MAX_MEAN_SQ_RATIO * robust_std**2), max_abs


def _disk_rectangles(patch_size):
    """
    Return the rectangles whose union approximates a disk that has the
    same area as a square patch.

    The patch is the union of three centered rectangles whose corners
    are on a circle at 15, 45, and 75 degrees from the horizontal
    axis. The radius of the circle is chosen so that the union has the
    same area as the square patch. The run time of the statistic
    increases with the number of rectangles, and three rectangles give
    nearly round footprints.

    Parameters
    ----------
    patch_size : int
        The side length of the square patch.

    Returns
    -------
    heights : 1D intp `~numpy.ndarray`
        The half-heights of the rectangles, in decreasing order.

    widths : 1D intp `~numpy.ndarray`
        The half-widths of the rectangles, in increasing order.

    n_pixels : int
        The number of pixels in the patch.
    """
    angles = np.deg2rad([75.0, 45.0, 15.0])
    unit_heights = np.sin(angles)
    unit_widths = np.cos(angles)

    # The area of the union for a unit radius. Each rectangle adds the
    # columns beyond the half-width of the rectangle before it.
    unit_area = 4.0 * np.sum(unit_heights
                             * np.diff(unit_widths, prepend=0.0))
    radius = patch_size / math.sqrt(unit_area)
    heights = np.floor(radius * unit_heights).astype(np.intp)
    widths = np.floor(radius * unit_widths).astype(np.intp)

    n_pixels = int((2 * heights[0] + 1) * (2 * widths[0] + 1)
                   + np.sum((2 * heights[1:] + 1) * 2 * np.diff(widths)))
    return heights, widths, n_pixels


def _kernel_ready(array, dtype):
    """
    Return whether the kernel can read an array without a copy.

    Parameters
    ----------
    array : `~numpy.ndarray`
        The array.

    dtype : `~numpy.dtype`
        The float32 or float64 data type that the kernel reads.

    Returns
    -------
    ready : bool
        Whether ``array`` is C-contiguous and has the data type
        ``dtype`` in the native byte order.
    """
    return array.dtype == dtype and array.flags.c_contiguous


def _scale_weights(weights, scale):
    """
    Divide wide weights by their typical value and return them as
    float32 values.

    The ratios are limited to the range that the kernel keeps, which
    is within the range of float32 values. A weight that is too large
    or too small for a float32 value is therefore limited like any
    other weight, and only the invalid weights are excluded.

    Parameters
    ----------
    weights : 2D `~numpy.ndarray`
        The weights, with a floating-point data type that is wider
        than float32.

    scale : float
        The typical weight.

    Returns
    -------
    result : 2D float32 `~numpy.ndarray`
        The C-contiguous ratios of the weights to ``scale``, limited to
        within a factor of ``_MAX_WEIGHT_RATIO`` of 1. The nonfinite
        and nonpositive weights are zero.
    """
    result = np.empty(weights.shape, dtype=np.float32)
    ny, nx = weights.shape
    block_rows = max(1, _BLOCK_PIXELS // max(1, nx))
    for start in range(0, ny, block_rows):
        block = weights[start:start + block_rows]
        with np.errstate(over='ignore'):
            ratio = block / scale
        invalid = ~(np.isfinite(block) & (block > 0))
        np.clip(ratio, 1.0 / _MAX_WEIGHT_RATIO, _MAX_WEIGHT_RATIO, out=ratio)
        ratio[invalid] = 0.0
        result[start:start + block_rows] = ratio
    return result


def _validate_n_threads(n_threads):
    """
    Validate the number of threads.

    Parameters
    ----------
    n_threads : int
        The number of threads.

    Returns
    -------
    n_threads : int
        The number of threads as a Python `int`.

    Raises
    ------
    ValueError
        If ``n_threads`` is not a positive integer.
    """
    if (isinstance(n_threads, bool)
            or not isinstance(n_threads, (int, np.integer))
            or n_threads < 1):
        msg = 'n_threads must be a positive integer'
        raise ValueError(msg)
    return int(n_threads)


def _make_map(data, *, patch_size, patch_shape, mask, weights, n_threads,
              with_fraction=False):
    """
    Calculate the Moran's I map and, optionally, the usable fraction of
    the patch of each pixel.

    Parameters
    ----------
    data, patch_size, patch_shape, mask, weights, n_threads
        See `make_morans_i_map`.

    with_fraction : bool, optional
        Whether to also return the usable fraction of each patch.

    Returns
    -------
    result : 2D float32 `~numpy.ndarray`
        The Moran's I map.

    fraction : 2D uint16 `~numpy.ndarray` or `None`
        The fraction of the pixels in the patch of each pixel that are
        usable, in units of 1/65535. `None` if ``with_fraction`` is
        `False`.
    """
    if isinstance(data, NDData):
        if data.mask is not None:
            if np.shape(data.mask) != data.data.shape:
                msg = ('the mask of the NDData input must have the same '
                       'shape as its data')
                raise ValueError(msg)
            data = np.ma.MaskedArray(data.data, mask=data.mask)
        else:
            data = data.data
    data, mask = split_masked_array(data, mask)
    if isinstance(data, Quantity):
        data = data.value
    data = _as_real_array(data, 'data')
    if data.ndim != 2:
        msg = 'data must be a 2D array'
        raise ValueError(msg)

    # The kernel reads C-contiguous float32 or float64 values in the
    # native byte order. Other data are converted to the narrower of
    # the two types that holds all of their values.
    max_itemsize = 4 if data.dtype.kind == 'f' else 2
    dtype = np.dtype(np.float32 if data.dtype.itemsize <= max_itemsize
                     else np.float64)

    if (isinstance(patch_size, bool)
            or not isinstance(patch_size, (int, np.integer))
            or patch_size <= 3 or patch_size % 2 == 0):
        msg = 'patch_size must be an odd integer larger than 3'
        raise ValueError(msg)

    if patch_shape not in ('square', 'disk'):
        msg = "patch_shape must be 'square' or 'disk'"
        raise ValueError(msg)

    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != data.shape:
            msg = 'mask must have the same shape as data'
            raise ValueError(msg)

    typical_weight = 1.0
    weight_scale = None
    if weights is not None:
        weights, weights_mask = split_masked_array(weights, None)
        weights = _as_real_array(weights, 'weights')
        if weights.shape != data.shape:
            msg = 'weights must have the same shape as data'
            raise ValueError(msg)
        if weights_mask is not None:
            mask = weights_mask if mask is None else mask | weights_mask

        # The weights of the excluded pixels are not used, so they can
        # have any value (e.g., a placeholder value) and must not
        # change the typical weight
        sample = _sample_valid(weights,
                               partial(_valid_pixels, data, mask, weights))
        if sample.size > 0:
            typical_weight = float(np.median(sample))

        # The kernel reads the weights with the data type of the data.
        # Wider weights can be outside of the range of float32 values
        # (e.g., the inverse variances of data in small flux units),
        # so they are divided by the typical weight and limited when
        # they are converted. The statistic does not depend on the
        # scale of the weights.
        if (dtype == np.float32 and weights.dtype.kind == 'f'
                and weights.dtype.itemsize > dtype.itemsize):
            weight_scale = typical_weight
            typical_weight = 1.0

    if mask is not None:
        mask = np.ascontiguousarray(mask).view(np.uint8)

    n_threads = _validate_n_threads(n_threads)

    # Subtract an approximate background level to limit the rounding
    # error of the running sums. The statistic does not depend on it.
    # The mean squared value of the image sets the scale of that
    # rounding error.
    sample = _sample_valid(
        data, lambda stride: _valid_pixels(data, mask, weights, stride))
    sample = sample.astype(float)
    pedestal = 0.0
    image_mean_sq = 0.0
    max_abs = math.inf
    if sample.size > 0:
        pedestal = float(np.median(sample))
        image_mean_sq, max_abs = _image_scales(sample - pedestal)

    result = np.empty(data.shape, dtype=np.float32)
    fraction = None
    if with_fraction:
        fraction = np.empty(data.shape, dtype=np.uint16)
    kwargs = {'pedestal': pedestal, 'max_abs': max_abs,
              'typical_weight': typical_weight,
              'max_weight_ratio': _MAX_WEIGHT_RATIO,
              'image_mean_sq': image_mean_sq}

    # The statistic of each row depends only on the rows within the
    # margin of it
    if patch_shape == 'disk':
        heights, widths, n_pixels = _disk_rectangles(patch_size)
        kernel = morans_i_rows_rects
        shape_args = (heights, widths)
        kwargs['min_count'] = _MIN_PATCH_FRACTION * n_pixels
        margin = int(heights[0]) + 1
    else:
        kernel = morans_i_rows
        shape_args = ()
        kwargs['patch_size'] = patch_size
        kwargs['min_count'] = _MIN_PATCH_FRACTION * patch_size**2
        margin = patch_size // 2 + 1

    # The image is processed in bands of rows, with at least one band
    # for each thread. Data and weights that the kernel cannot read
    # are converted one band at a time, so that only a small part of
    # a large image is copied at a time. They are divided into more
    # bands to limit the size of those copies.
    ny = data.shape[0]
    n_bands = max(1, min(n_threads, ny))
    if not (_kernel_ready(data, dtype)
            and (weights is None or _kernel_ready(weights, dtype))):
        n_bands = max(n_bands, math.ceil(data.size / _BAND_PIXELS))
        n_bands = min(n_bands, max(1, ny))
    edges = np.linspace(0, ny, n_bands + 1).astype(int)

    def calc_band(rows):
        start, stop = rows
        lower = max(start - margin, 0)
        band = slice(lower, min(stop + margin, ny))
        band_weights = None
        if weight_scale is not None:
            band_weights = _scale_weights(weights[band], weight_scale)
        elif weights is not None:
            band_weights = np.ascontiguousarray(weights[band], dtype=dtype)
        kernel(np.ascontiguousarray(data[band], dtype=dtype),
               None if mask is None else mask[band], band_weights,
               result[band], None if fraction is None else fraction[band],
               *shape_args, row_start=start - lower, row_stop=stop - lower,
               **kwargs)

    # Each band writes separate rows of the results
    bands = list(pairwise(edges))
    if n_threads == 1 or n_bands == 1:
        for rows in bands:
            calc_band(rows)
    else:
        with ThreadPoolExecutor(max_workers=n_threads) as executor:
            list(executor.map(calc_band, bands))
    return result, fraction


def make_morans_i_map(data, *, patch_size=21, patch_shape='square',
                      mask=None, weights=None, n_threads=1):
    """
    Calculate a map of the Moran's I spatial autocorrelation statistic.

    The value at each pixel is the global `Moran's I
    <https://en.wikipedia.org/wiki/Moran%27s_I>`_ statistic of the
    square patch of pixels centered on that pixel. The statistic
    measures how strongly each pixel value is correlated with the
    values of its eight nearest neighbors. Patches that contain only
    uncorrelated background noise have values close to zero, while
    patches that contain sources have large positive values.

    The statistic does not change if a constant is added to the data or
    if the data are multiplied by a nonzero constant. It therefore does
    not require the background level or the background noise to be
    known.

    Parameters
    ----------
    data : 2D array_like, `~astropy.units.Quantity`, or \
            `~astropy.nddata.NDData`
        The 2D image. Nonfinite values (NaN and inf) are excluded. If
        ``data`` is a `~numpy.ma.MaskedArray` or an
        `~astropy.nddata.NDData` with a ``mask``, its mask is combined
        with the input ``mask``.

    patch_size : int, optional
        The side length in pixels of the square patch. It must be an
        odd integer larger than 3. Small patches give a noisier
        statistic, while large patches lose spatial resolution. The
        standard deviation of the statistic for uncorrelated noise is
        approximately ``0.5 / patch_size``.

    patch_shape : {'square', 'disk'}, optional
        The shape of the patch. A disk patch is approximated by the
        union of three centered rectangles whose corners are on a
        circle at 15, 45, and 75 degrees from the horizontal axis. It
        has the same area and about the same noise as the square
        patch. A compact source gives the statistic a footprint with
        the shape of the patch, so a disk patch gives nearly round
        footprints instead of square ones. It takes about three times
        as long to calculate.

    mask : 2D bool array_like, optional
        A boolean mask with the same shape as ``data``, where `True`
        values indicate pixels that are excluded (e.g., bad pixels).

    weights : 2D array_like, optional
        The weights of the pixels, with the same shape as ``data``
        (e.g., an inverse-variance map). The patch means, the patch
        variance, and the neighbor means are then weighted. Pixels with
        a nonfinite or nonpositive weight are excluded, as are the
        masked pixels if ``weights`` is a `~numpy.ma.MaskedArray`. The
        statistic does not change if the weights are multiplied by a
        positive constant. Weights that differ from the median weight
        by more than a factor of ``1e6`` are limited to that factor,
        which limits the rounding error of the patch sums. The weights
        are used with the precision of float32 values if the data are
        processed as float32 values (see Notes) and with the precision
        of float64 values otherwise. If `None`, all of the pixels have
        the same weight.

    n_threads : int, optional
        The number of threads to use. The image rows are divided into
        ``n_threads`` bands that are processed concurrently. The
        results agree with the single-threaded results to within
        floating-point rounding. It must be a positive integer. The
        default is 1 (no multithreading).

    Returns
    -------
    result : 2D float32 `~numpy.ndarray`
        The Moran's I map. A pixel is NaN if it is excluded, if none of
        its eight nearest neighbors is usable, if the usable pixels make
        up less than 25% of a full patch, or if the variance of its
        patch is too small to be measured (see Notes).

    See Also
    --------
    make_morans_i_mask

    Notes
    -----
    For a patch with pixel values :math:`x_i` and pixel weights
    :math:`w_i`, the statistic is

    .. math::

        I = \\frac{\\sum_i w_i (x_i - \\bar{x}) (n_i - \\bar{n})}
            {\\sum_i w_i (x_i - \\bar{x})^2}

    where :math:`n_i` is the weighted mean of the usable pixels among
    the eight nearest neighbors of pixel :math:`i`, and :math:`\\bar{x}`
    and :math:`\\bar{n}` are the means of :math:`x_i` and :math:`n_i`
    over the patch, weighted by :math:`w_i`. This is the global Moran's
    I statistic with row-standardized weights. The neighbor means use
    all of the image pixels, including those just outside of the patch.
    Patches are truncated at the image edges.

    Values that differ from the median of the image by more than about
    ``1e6`` times the robust standard deviation of the image are
    limited to that difference. This limits the rounding error that
    extreme values (e.g., unmasked sentinel values) add to the patch
    sums. For the same reason, the weight of a value that differs from
    the median by more than about ``1e3`` times the robust standard
    deviation is limited, so that the product of the weight and the
    squared difference is not larger than that of a limited value with
    the median weight.

    The variance of a patch is too small to be measured if it is
    smaller than about ``1e-10`` times the sum of the mean squared
    deviations of the patch and of the whole image from the median of
    the image. Regions of constant data (e.g., blank regions that are
    filled with zeros) therefore have no value of the statistic.
    Neither do regions whose values differ from the median of the image
    by more than about ``1e5`` times their standard deviation.

    The image is processed in a single pass using running sums, so
    the run time is independent of ``patch_size``. The working memory
    of each thread is about 24 bytes for each row of the patch and
    column of the image, which is small compared to the image unless
    the patch is large. The data are processed as float32 values if
    their data type is float32, float16, or a boolean or integer type
    with at most 16 bits, and as float64 values otherwise. Data and
    weights that are not C-contiguous arrays of those values in the
    native byte order (e.g., the big-endian data of a FITS file) are
    converted in bands of rows, so that only a small part of a large
    image is copied at a time.

    Noise that is correlated between adjacent pixels (e.g., in
    resampled or drizzled images) has a positive Moran's I even without
    sources. The statistic should then be compared to its typical value
    over the image instead of to zero, as is done by
    `make_morans_i_mask`.

    Examples
    --------
    >>> import numpy as np
    >>> from photutils.background import make_morans_i_map
    >>> rng = np.random.default_rng(0)
    >>> data = rng.normal(5.0, 1.0, (101, 101))
    >>> data[45:56, 45:56] += 5.0
    >>> result = make_morans_i_map(data)
    >>> print(f'{result[50, 50]:.2f}')
    0.68
    >>> print(f'{result[10, 10]:.2f}')
    -0.01
    """
    return _make_map(data, patch_size=patch_size, patch_shape=patch_shape,
                     mask=mask, weights=weights, n_threads=n_threads)[0]


def _sorted_median(values, start, stop):
    """
    Calculate the median of a slice of a sorted 1D array.

    Parameters
    ----------
    values : 1D `~numpy.ndarray`
        The sorted values.

    start, stop : int
        The limits of the slice ``values[start:stop]``, which must not
        be empty.

    Returns
    -------
    median : float
        The median of the slice.
    """
    middle = (start + stop) // 2
    if (stop - start) % 2 == 1:
        return float(values[middle])
    return 0.5 * (float(values[middle - 1]) + float(values[middle]))


def _half_sample_mode(values):
    """
    Calculate the half-sample mode of a sorted 1D array.

    The mode is found by repeatedly keeping the shortest interval that
    contains half of the values (Bickel & Fruhwirth 2006).

    Parameters
    ----------
    values : 1D `~numpy.ndarray`
        The sorted values. Must not be empty.

    Returns
    -------
    mode : float
        The half-sample mode.
    """
    while values.size > 3:
        n_half = (values.size + 1) // 2
        widths = values[n_half - 1:] - values[:values.size - n_half + 1]
        start = int(np.argmin(widths))
        values = values[start:start + n_half]
    return _sorted_median(values, 0, values.size)


def _lower_std(values, center):
    """
    Estimate the standard deviation of the values from the values that
    are not above ``center``.

    The estimate is the median deviation of those values from
    ``center``, scaled to the standard deviation of a Gaussian
    distribution. Unlike an RMS deviation, it changes only moderately
    with outliers (e.g., the extreme negative values of the statistic
    next to unmasked hot pixels) unless they make up at least half of
    the values not above ``center``.

    Parameters
    ----------
    values : 1D `~numpy.ndarray`
        The sorted values. At least one value must not be above
        ``center``.

    center : float
        The center value.

    Returns
    -------
    std : float
        The estimated standard deviation.
    """
    stop = int(np.searchsorted(values, center, side='right'))
    return _MAD_TO_STD * (center - _sorted_median(values, 0, stop))


def _calc_thresholds(sample, fraction_sample, *, n_sigma, patch_size):
    """
    Calculate the Moran's I thresholds above which pixels are sources.

    Parameters
    ----------
    sample : 1D `~numpy.ndarray`
        A sample of the finite values of the Moran's I map. Must not
        be empty.

    fraction_sample : 1D uint16 `~numpy.ndarray`
        The usable fractions of the patches of the pixels of
        ``sample``, in units of 1/65535.

    n_sigma : float
        The number of standard deviations above the background value.

    patch_size : int
        The side length in pixels of the patch used for the map.

    Returns
    -------
    thresholds : 1D float32 `~numpy.ndarray`
        The threshold for each of the 65536 possible values of the
        usable fraction of a patch.
    """
    # Sources only increase the statistic, so the background values
    # form the lowest peak of its distribution. The median is a source
    # value if most of the patches contain sources, but the values
    # below the median still peak at the background value unless
    # nearly all of the patches contain sources. The mode of those
    # values is then refined with the median of the values near it,
    # which removes the bias of the mode for pure noise. The scatter
    # of the background values is measured robustly from the values
    # below the background value, because those values also include
    # the extreme negative values next to any unmasked hot pixels. The
    # center is a median of some of the values, so at least one value
    # is not above it. The sample is sorted once, so that each median
    # and each selection of values is a binary search.
    sample = np.sort(sample).astype(float)
    median = _sorted_median(sample, 0, sample.size)
    stop = int(np.searchsorted(sample, median, side='right'))
    center = _half_sample_mode(sample[:stop])
    std = _lower_std(sample, center)
    for _ in range(2):
        start = int(np.searchsorted(sample, center - 3.0 * std, side='left'))
        stop = int(np.searchsorted(sample, center + 3.0 * std, side='right'))
        center = _sorted_median(sample, start, stop)
        std = _lower_std(sample, center)

    if std > _MAX_STD_RATIO * 0.5 / patch_size:
        msg = ("The background value of the Moran's I statistic could "
               'not be estimated, probably because nearly all of the '
               'patches contain sources or the background changes '
               'strongly across each patch. The source mask may be '
               'incomplete. Use the percent keyword or a smaller '
               'patch_size instead.')
        warnings.warn(msg, AstropyUserWarning, stacklevel=3)

    # The standard deviation of the statistic is inversely proportional
    # to the square root of the number of usable pixels in the patch.
    # The measured value is that of the typical patch, so it is scaled
    # for each pixel to the number of usable pixels in its patch. The
    # patches that are truncated at the image edges or that contain
    # excluded pixels have a noisier statistic and otherwise give more
    # false detections. The usable fraction is zero only where the
    # statistic is undefined.
    typical = float(np.median(fraction_sample))
    fractions = np.arange(np.iinfo(fraction_sample.dtype).max + 1)
    with np.errstate(divide='ignore'):
        thresholds = center + n_sigma * std * np.sqrt(typical / fractions)
    return thresholds.astype(np.float32)


def make_morans_i_mask(data, *, patch_size=21, patch_shape='square',
                       n_sigma=3.0, percent=None, mask=None, weights=None,
                       opening_iterations=None, n_threads=1):
    """
    Make a source mask using the Moran's I spatial autocorrelation
    statistic.

    Pixels are flagged as sources where the Moran's I statistic of the
    surrounding patch of pixels (see `make_morans_i_map`) is above a
    threshold. Holes in the flagged regions are then filled and small
    isolated regions are removed.

    The mask can be made before the background is known because the
    statistic does not depend on the background level or on the
    amplitude of the background noise. It is intended to be used as the
    ``mask`` input to `~photutils.background.Background2D`.

    Parameters
    ----------
    data : 2D array_like, `~astropy.units.Quantity`, or \
            `~astropy.nddata.NDData`
        The 2D image. Nonfinite values (NaN and inf) are excluded. If
        ``data`` is a `~numpy.ma.MaskedArray` or an
        `~astropy.nddata.NDData` with a ``mask``, its mask is combined
        with the input ``mask``.

    patch_size : int, optional
        The side length in pixels of the square patch used to calculate
        the statistic. It must be an odd integer larger than 3. Sources
        are masked out to a distance of approximately half the patch
        size beyond where they are detected.

    patch_shape : {'square', 'disk'}, optional
        The shape of the patch (see `make_morans_i_map`). A disk patch
        gives round masked regions instead of square ones, at a higher
        computational cost.

    n_sigma : float, optional
        The number of standard deviations above the background value of
        the statistic at which pixels are flagged as sources. The
        background value and its standard deviation are estimated from
        the statistic map itself, so the threshold adapts to noise that
        is correlated between pixels. The standard deviation is scaled
        for each pixel to the number of usable pixels in its patch,
        because the statistic is noisier for the patches that are
        truncated at the image edges or that contain excluded pixels.
        The background value is taken from the lowest peak of the
        distribution of the statistic, so it can be estimated even if
        most of the patches contain sources. A warning is raised if
        the background value cannot be estimated, for example because
        nearly all of the patches contain sources or the background
        changes strongly across each patch. It must be positive and
        finite, even if ``percent`` is input, in which case it is
        otherwise ignored.

    percent : float or `None`, optional
        The percentage of the pixels with a value of the statistic to
        flag as sources, selecting the pixels with the largest values.
        It must be larger than 0 and smaller than 100. If input, it is
        used instead of ``n_sigma``. This percentage of the pixels is
        flagged even if the image contains no sources. The final
        masked fraction differs somewhat because holes in the flagged
        regions are then filled and the binary opening removes small
        regions. For images with more than about one million pixels,
        the threshold is calculated from a regularly spaced subsample
        of the statistic, so the percentage is approximate.

    mask : 2D bool array_like, optional
        A boolean mask with the same shape as ``data``, where `True`
        values indicate pixels that are excluded from the statistic
        (e.g., bad pixels). These pixels are not flagged as sources
        unless they are enclosed by flagged pixels, so this mask
        should be combined with the returned source mask (e.g.,
        ``source_mask | mask``) when it is input to
        `~photutils.background.Background2D`. Bad pixels with
        extreme values (e.g., hot pixels) should be excluded, because
        such a pixel dominates the statistic of every patch that
        contains it, which hides the sources near it. Blank regions
        that are filled with a constant value instead of NaN (e.g.,
        the zeros outside of the footprint of a mosaic) should also be
        excluded. The step at their edges is otherwise flagged, and
        the hole filling then flags everything that those edges
        enclose.

    weights : 2D array_like, optional
        The weights of the pixels used to calculate the statistic,
        with the same shape as ``data`` (e.g., an inverse-variance
        map). Pixels with a nonfinite or nonpositive weight are
        excluded, as are the masked pixels if ``weights`` is a
        `~numpy.ma.MaskedArray`. The range of the weights is limited
        (see `make_morans_i_map`). The ``n_sigma`` threshold assumes
        that the weights are inverse variances that change little
        between adjacent pixels. Otherwise, the statistic is noisier
        where the weights differ strongly within a patch, which gives
        more false detections there. If `None`, all of the pixels have
        the same weight.

    opening_iterations : int or `None`, optional
        The number of iterations of the binary opening that is applied
        to the mask. The opening removes flagged regions that are
        narrower than about twice this number of pixels and rounds the
        corners of the remaining regions, without enlarging them.
        Regions are not eroded from the image edges or from pixels
        where the statistic is undefined (e.g., masked pixels or
        regions with too few usable pixels). If `None`,
        ``patch_size // 2 - 2`` iterations are used for a square patch
        and 2 iterations are used for a disk patch. For a square patch,
        a detected source is flagged in a region at least as wide as
        the patch, so the default keeps the sources while rounding the
        square shape that the patch gives their regions. Larger values
        remove compact sources. A disk patch gives round regions
        without the opening. Set to 0 to skip this step.

    n_threads : int, optional
        The number of threads used to calculate the statistic (see
        `make_morans_i_map`). It must be a positive integer. The default
        is 1 (no multithreading).

    Returns
    -------
    source_mask : 2D bool `~numpy.ndarray`
        The source mask, where `True` values indicate source pixels.

    Warns
    -----
    AstropyUserWarning
        If the background value of the statistic cannot be estimated,
        if none of the pixels has a value of the statistic, or if
        filling the holes in the flagged regions flags nearly all of
        the image.

    See Also
    --------
    make_morans_i_map
    photutils.segmentation.SegmentationImage.make_source_mask

    Examples
    --------
    >>> from photutils.background import Background2D, make_morans_i_mask
    >>> from photutils.datasets import make_100gaussians_image
    >>> data = make_100gaussians_image()
    >>> mask = make_morans_i_mask(data)
    >>> bkg = Background2D(data, (50, 50), mask=mask, filter_size=(3, 3),
    ...                    exclude_percentile=50.0)

    The source mask covers a large fraction of the image, so
    ``exclude_percentile`` is increased to keep the boxes that are
    partly covered by the mask.

    Excluded pixels are not included in the returned source mask unless
    they are enclosed by flagged pixels, so a bad-pixel mask must be
    combined with the source mask when it is input to
    `~photutils.background.Background2D`.

    >>> import numpy as np
    >>> bad_mask = np.zeros(data.shape, dtype=bool)
    >>> bad_mask[:, 300] = True
    >>> source_mask = make_morans_i_mask(data, mask=bad_mask)
    >>> bkg = Background2D(data, (50, 50), mask=source_mask | bad_mask,
    ...                    filter_size=(3, 3), exclude_percentile=50.0)
    """
    if (isinstance(n_sigma, bool) or not isinstance(n_sigma, Real)
            or not 0 < n_sigma < math.inf):
        msg = 'n_sigma must be a positive finite number'
        raise ValueError(msg)
    if (percent is not None
            and (isinstance(percent, bool) or not isinstance(percent, Real)
                 or not 0 < percent < 100)):
        msg = 'percent must be a number between 0 and 100 (exclusive)'
        raise ValueError(msg)
    if (opening_iterations is not None
            and (isinstance(opening_iterations, bool)
                 or not isinstance(opening_iterations, (int, np.integer))
                 or opening_iterations < 0)):
        msg = 'opening_iterations must be a nonnegative integer'
        raise ValueError(msg)

    stat, fraction = _make_map(data, patch_size=patch_size,
                               patch_shape=patch_shape, mask=mask,
                               weights=weights, n_threads=n_threads,
                               with_fraction=percent is None)
    has_stat = partial(_finite_pixels, stat)
    sample = _sample_valid(stat, has_stat)
    if sample.size == 0:
        if stat.size > 0:
            msg = ("None of the pixels has a value of the Moran's I "
                   'statistic, so no pixels were flagged as sources. The '
                   'statistic is undefined if all of the pixels are '
                   'excluded, if the data are constant, or if the image '
                   'is much smaller than the patch.')
            warnings.warn(msg, AstropyUserWarning, stacklevel=2)
        return np.zeros(stat.shape, dtype=bool)
    if opening_iterations is None:
        if patch_shape == 'square':
            opening_iterations = patch_size // 2 - 2
        else:
            opening_iterations = 2

    if percent is None:
        thresholds = _calc_thresholds(
            sample, _sample_valid(fraction, has_stat), n_sigma=n_sigma,
            patch_size=patch_size)
        source_mask = np.empty(stat.shape, dtype=bool)
        flag_sources(stat, fraction, thresholds, source_mask.view(np.uint8))
        del fraction
    else:
        source_mask = stat > float(np.percentile(sample, 100.0 - percent))
    del sample
    excluded = np.isnan(stat).view(np.uint8)
    del stat
    work = source_mask.view(np.uint8)
    n_flagged = np.count_nonzero(work)
    fill_holes(work)
    max_flagged = ((1.0 - _MIN_UNFLAGGED_FRACTION)
                   * (excluded.size - np.count_nonzero(excluded)))
    if n_flagged <= max_flagged < np.count_nonzero(work > excluded):
        msg = ('Filling the holes in the flagged regions flagged nearly '
               'all of the image. The edges of a blank region that is '
               'filled with a constant value (e.g., zeros) were probably '
               'flagged, and they enclose the rest of the image. Exclude '
               'such regions with the mask keyword.')
        warnings.warn(msg, AstropyUserWarning, stacklevel=2)

    if opening_iterations > 0:
        opening(work, excluded, opening_iterations)
    return source_mask
