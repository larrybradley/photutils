#!/usr/bin/env python3
# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Monte Carlo calibration of the false detection rate of detect_sources.

This is a validation script rather than a timing benchmark. Source
detection reports no errors, so this script does not compare a
reported error with a scatter. It is a calibration table instead. On
images of pure Gaussian noise, it gives the number of false detections
per megapixel of ``detect_sources`` with a threshold from
``detect_threshold``, against the ``n_sigma`` of the threshold and the
``n_pixels`` minimum source size.

Two checks are run:

* detection on the noise image itself. The pixels are independent,
  so the expected number of detections follows from the probability
  ``p`` that a pixel exceeds the threshold. A group of ``k``
  connected pixels of a given shape, with all of its ``t`` neighbors
  below the threshold, has the probability ``p**k * (1 - p)**t``.
  The expected number of sources is the sum of that probability over
  every shape of at least ``n_pixels`` pixels. The shapes are
  enumerated here up to 7 pixels for the default 8-connectivity, so
  no expected value is given for a larger ``n_pixels``, and the sum
  misses a few percent of the sources at the lowest default
  threshold.

  The ``expected`` column uses the nominal threshold, ``n_sigma``
  times the true sigma. The ``at threshold`` column uses the
  thresholds that ``detect_threshold`` returned. Those are lower,
  because ``detect_threshold`` estimates the noise from the
  sigma-clipped image, and clipping at 3 sigma lowers the standard
  deviation of Gaussian noise by 1.6%. The false detection rate is
  very sensitive to that. It is 1.16 times the nominal rate for one
  pixel above 3 sigma and 1.4 times the nominal rate for 5 connected
  pixels above 2 sigma. The measured rates agree with the
  ``at threshold`` column. The ``sigma`` column is the difference
  between the measured and the at-threshold number of sources in units
  of its Poisson standard deviation. At the lowest threshold, the
  sources of more than 7 pixels make the measured rate of 5 or more
  pixels a few percent higher than the ``at threshold`` value.

* detection on the noise image convolved with a normalized Gaussian
  kernel (``--kernel-fwhm``), with the threshold computed from the
  unconvolved image, as in the photutils documentation. The kernel
  sums to one, so it lowers the pixel sigma of the convolved image and
  the same threshold is a much higher multiple of it. That multiple
  is printed with the table. The pixels are no longer independent,
  so no expected value is given. The false detection rate at a given
  ``n_sigma`` is far below the rate without a kernel, so this check
  uses lower thresholds (``--kernel-n-sigma``).

Each check starts with a short guide to its columns.

Run ``python benchmarks/mc_false_detections.py --help`` to see the
available options.
"""

import argparse
import warnings
from collections import Counter

import numpy as np
from astropy.convolution import convolve
from bench_helpers import parse_int_list, print_environment, print_guide
from scipy.stats import norm

from photutils.segmentation import (detect_sources, detect_threshold,
                                    make_2dgaussian_kernel)

IMAGE_SHAPE = (1024, 1024)
NOISE_SIGMA = 3.0

# The largest group of connected pixels whose shapes are enumerated
MAX_SHAPE_SIZE = 7


def find_neighbors(shape):
    """
    Return the pixels that touch a group of pixels along an edge or a
    corner.

    Parameters
    ----------
    shape : frozenset of tuple of int
        The ``(x, y)`` pixels of the group.

    Returns
    -------
    neighbors : set of tuple of int
        The ``(x, y)`` pixels outside the group that touch it.
    """
    return {(x + dx, y + dy) for x, y in shape
            for dx in (-1, 0, 1) for dy in (-1, 0, 1)} - shape


def count_shape_perimeters():
    """
    Count the shapes of 8-connected pixel groups by their number of
    neighboring pixels.

    Returns
    -------
    perimeters : dict
        For each group size up to ``MAX_SHAPE_SIZE``, a
        `~collections.Counter` that maps a number of neighboring
        pixels to the number of distinct shapes (up to a translation)
        with that many neighbors.
    """
    shapes = {frozenset({(0, 0)})}
    perimeters = {}
    for size in range(1, MAX_SHAPE_SIZE + 1):
        perimeters[size] = Counter(len(find_neighbors(shape))
                                   for shape in shapes)
        if size == MAX_SHAPE_SIZE:
            break
        grown = set()
        for shape in shapes:
            for cell in find_neighbors(shape):
                cells = shape | {cell}
                x_min = min(x for x, _ in cells)
                y_min = min(y for _, y in cells)
                grown.add(frozenset((x - x_min, y - y_min)
                                    for x, y in cells))
        shapes = grown
    return perimeters


def expected_rate(n_sigma, n_pixels, perimeters):
    """
    Return the expected number of false detections per megapixel for
    independent Gaussian pixels.

    Parameters
    ----------
    n_sigma : float or `~numpy.ndarray`
        The threshold in units of the true noise sigma.

    n_pixels : int
        The minimum number of connected pixels of a source, which is
        at most ``MAX_SHAPE_SIZE``.

    perimeters : dict
        The shape counts from `count_shape_perimeters`.

    Returns
    -------
    rate : float or `~numpy.ndarray`
        The expected number of sources per megapixel.
    """
    prob = norm.sf(n_sigma)
    rate = 0.0
    for size in range(n_pixels, MAX_SHAPE_SIZE + 1):
        for n_neighbors, n_shapes in perimeters[size].items():
            rate += n_shapes * prob**size * (1.0 - prob) ** n_neighbors
    return 1.0e6 * rate


def check_false_detections(label, n_sigmas, n_pixels_list, *, kernel=None,
                           n_real=20, seed=0):
    """
    Tabulate the false detection rate on images of pure noise.

    Parameters
    ----------
    label : str
        The name of the check.

    n_sigmas : list of float
        The ``n_sigma`` values of the threshold.

    n_pixels_list : list of int
        The ``n_pixels`` values.

    kernel : `~astropy.convolution.Kernel2D` or `None`, optional
        The kernel that the images are convolved with before the
        detection. The threshold is computed from the unconvolved
        image.

    n_real : int, optional
        The number of noise images.

    seed : int, optional
        The random number generator seed.
    """
    rng = np.random.default_rng(seed)
    n_megapixels = n_real * IMAGE_SHAPE[0] * IMAGE_SHAPE[1] / 1.0e6
    perimeters = None if kernel is not None else count_shape_perimeters()

    # The number of sources and the threshold in units of the true
    # sigma, for each image, n_sigma, and n_pixels
    counts = np.zeros((n_real, len(n_sigmas), len(n_pixels_list)), dtype=int)
    thresholds = np.empty((n_real, len(n_sigmas)))
    for i in range(n_real):
        data = rng.normal(0.0, NOISE_SIGMA, IMAGE_SHAPE)

        # The threshold is always computed from the unconvolved image
        detection_data = data if kernel is None else convolve(data, kernel)
        for j, n_sigma in enumerate(n_sigmas):
            threshold = detect_threshold(data, n_sigma)
            thresholds[i, j] = threshold[0, 0] / NOISE_SIGMA
            for k, n_pixels in enumerate(n_pixels_list):
                segment_img = detect_sources(detection_data, threshold,
                                             n_pixels)
                if segment_img is not None:
                    counts[i, j, k] = segment_img.n_labels

    print(f'\n== {label} ==')
    print(f'Gaussian noise of sigma {NOISE_SIGMA:g}, {n_real} images of '
          f'shape {IMAGE_SHAPE} ({n_megapixels:.1f} megapixels), '
          '8-connectivity.')
    if kernel is not None:
        factor = 1.0 / np.sqrt(np.sum(kernel.array**2))
        print('The threshold in units of the sigma of the convolved image '
              f'is {factor:.2f} times n_sigma.')
        print_guide([('The convolved pixels are correlated, so no expected '
                      'rates are given. The table shows how the false '
                      'detection rate falls with n_sigma and n_pixels for '
                      'a threshold computed from the unconvolved image, '
                      'which is a much higher multiple of the sigma of '
                      'the convolved image.')])
    else:
        print_guide([
            ('The thr/sigma column is the mean threshold that '
             'detect_threshold returned, in units of the true sigma. It is '
             'about 1.5% below n_sigma, because detect_threshold estimates '
             'the noise from the sigma-clipped image. The false detection '
             'rate is very sensitive to that, so the first ratio column, '
             'which uses the nominal threshold, is above 1 by design. The '
             'at threshold column uses the thresholds that were returned, '
             'and its ratio should be 1. The sigma column is the '
             'difference between the measured and the at-threshold number '
             'of sources in units of its Poisson standard deviation, and '
             'it should be within about 3 of zero. A row with only a few '
             'sources can have a ratio far from 1 and still be within a '
             'few sigma.'),
            (f'The expected values count the sources of up to '
             f'{MAX_SHAPE_SIZE} pixels. At the lowest threshold, the larger '
             'sources are a larger share of the sources of 5 or more '
             'pixels, so the measured rate for n_sigma 1.5 and n_pixels 5 '
             'is about 6% (or 5 sigma) above the at-threshold value.'),
        ])
    header = (f'{"n_sigma":>9}{"n_pixels":>10}{"thr/sigma":>11}'
              f'{"n_sources":>11}{"per Mpix":>12}')
    if kernel is None:
        header += (f'{"expected":>12}{"ratio":>8}{"at threshold":>14}'
                   f'{"ratio":>8}{"sigma":>8}')
    print(header)

    # The thr/sigma column is the mean threshold that detect_threshold
    # returned, in units of the true sigma
    for j, n_sigma in enumerate(n_sigmas):
        for k, n_pixels in enumerate(n_pixels_list):
            n_sources = counts[:, j, k].sum()
            measured = n_sources / n_megapixels
            line = (f'{n_sigma:9g}{n_pixels:10d}'
                    f'{thresholds[:, j].mean():11.4f}{n_sources:11d}'
                    f'{measured:12.4g}')
            if kernel is None and n_pixels <= MAX_SHAPE_SIZE:
                nominal = expected_rate(n_sigma, n_pixels, perimeters)
                actual = np.mean(expected_rate(thresholds[:, j], n_pixels,
                                               perimeters))
                # The deviation of the number of sources from the
                # at-threshold expectation, in units of its Poisson
                # standard deviation
                n_expected = actual * n_megapixels
                deviation = (n_sources - n_expected) / np.sqrt(n_expected)
                line += (f'{nominal:12.4g}{measured / nominal:8.3f}'
                         f'{actual:14.4g}{measured / actual:8.3f}'
                         f'{deviation:8.1f}')
            print(line)
    print('Monte Carlo precision of a rate: 1 / sqrt(n_sources).')


def parse_float_list(text):
    """
    Parse a comma-separated list of positive floats.

    Parameters
    ----------
    text : str
        The comma-separated values (e.g., ``'1.5,2,3'``).

    Returns
    -------
    result : list of float
        The parsed values.
    """
    values = [float(item) for item in text.split(',')]
    if any(value <= 0 for value in values):
        msg = 'values must be positive'
        raise argparse.ArgumentTypeError(msg)
    return values


def main():
    """
    Run the false detection rate checks.
    """
    parser = argparse.ArgumentParser(
        description='Monte Carlo calibration of the false detection rate '
                    'of detect_sources.')
    parser.add_argument('--n-sigma', type=parse_float_list,
                        default=[1.5, 2.0, 2.5, 3.0],
                        help='comma-separated n_sigma values of the check '
                             'without a kernel (default: 1.5,2,2.5,3)')
    parser.add_argument('--kernel-n-sigma', type=parse_float_list,
                        default=[0.75, 1.0, 1.25, 1.5],
                        help='comma-separated n_sigma values of the check '
                             'with a kernel (default: 0.75,1,1.25,1.5)')
    parser.add_argument('--n-pixels', type=parse_int_list,
                        default=[1, 3, 5, 10],
                        help='comma-separated n_pixels values '
                             '(default: 1,3,5,10)')
    parser.add_argument('--kernel-fwhm', type=float, default=3.0,
                        help='FWHM in pixels of the Gaussian convolution '
                             'kernel (default: %(default)s)')
    parser.add_argument('--n-real', type=int, default=20,
                        help='number of noise images per check '
                             '(default: %(default)s)')
    parser.add_argument('--seed', type=int, default=0,
                        help='random number generator seed '
                             '(default: %(default)s)')
    parser.add_argument('--which', default='all',
                        choices=['all', 'no-kernel', 'kernel'],
                        help='which check to run (default: %(default)s)')
    args = parser.parse_args()

    print_environment()
    warnings.simplefilter('ignore')

    if args.which in ('all', 'no-kernel'):
        check_false_detections('No convolution kernel', args.n_sigma,
                               args.n_pixels, n_real=args.n_real,
                               seed=args.seed)
    if args.which in ('all', 'kernel'):
        size = 2 * int(np.ceil(args.kernel_fwhm)) - 1
        kernel = make_2dgaussian_kernel(args.kernel_fwhm, size=size)
        check_false_detections('Gaussian convolution kernel of FWHM '
                               f'{args.kernel_fwhm:g} px ({size}x{size})',
                               args.kernel_n_sigma, args.n_pixels,
                               kernel=kernel, n_real=args.n_real,
                               seed=args.seed)


if __name__ == '__main__':
    main()
