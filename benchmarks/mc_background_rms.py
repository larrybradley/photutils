#!/usr/bin/env python3
# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Monte Carlo calibration of the background RMS estimators.

This is a validation script rather than a timing benchmark. The
background RMS estimators report no errors, so this script does not
compare a reported error with a scatter. It is a calibration table
instead. On pure Gaussian noise of known sigma, it gives the mean of
each estimate over the true sigma (the bias) and the scatter of the
estimate over the true sigma. The scatter is listed next to the ideal
value ``1 / sqrt(2 (N - 1))`` of the standard deviation of ``N``
Gaussian pixels, and the last column is their ratio.

Two checks are run:

* the ``StdBackgroundRMS``, ``MADStdBackgroundRMS``, and
  ``BiweightScaleBackgroundRMS`` estimators on samples of several
  sizes (``--sizes``), without sigma clipping and with the default
  clipping at 3 sigma.

* the ``background_rms`` map of ``Background2D`` with each estimator,
  for several box sizes (``--box-sizes``), with the default sigma
  clipping, without the median filter of the low-resolution map
  (``filter_size=1``) and with the default one (``filter_size=3``).
  The mean and the scatter are taken over every pixel of the map and
  every realization.

The known effects are:

* Sigma clipping at 3 sigma removes the tails of the noise, so the
  clipped standard deviation is biased low, by about 1.6% for several
  hundred pixels or more, 2% for 100 pixels, and 4% for 25 pixels.
  ``Background2D`` clips by default and its default estimator is the
  standard deviation, so its default ``background_rms`` map of pure
  Gaussian noise is low by these amounts. The clipped normalized
  median absolute deviation is about 0.4% low for large samples, and
  the clipped biweight scale is unbiased to within 0.1% there.

* Without clipping, the standard deviation is computed with ``N`` in
  the denominator and is biased low by about ``3 / (4 N)``, which is
  3% for 25 pixels. The normalized median absolute deviation of a
  small sample is biased low by a similar amount. The biweight scale
  with its default tuning constant is biased high by just under 1% for
  large samples.

* The scatter of the normalized median absolute deviation is 1.6 to
  1.7 times the ideal value, which is the price of its robustness.
  The scatter of the biweight scale is 3 to 5% above the ideal value,
  or 6 to 10% with sigma clipping. Sigma clipping adds 5 to 7% to the
  scatter of the standard deviation of 100 pixels or more.

* The ``background_rms`` map of ``Background2D`` has the bias of its
  estimator for the box size. Its scatter is smaller than that of a
  single box, because the map is interpolated between the boxes. The
  default median filter of the low-resolution map reduces the scatter
  to less than half of that of a single box.

Each check starts with a short guide to its columns and to the values
that are expected to differ from 1.

Run ``python benchmarks/mc_background_rms.py --help`` to see the
available options.
"""

import argparse
import warnings

import numpy as np
from astropy.stats import SigmaClip
from bench_helpers import parse_int_list, print_environment, print_guide

from photutils.background import (Background2D, BiweightScaleBackgroundRMS,
                                  MADStdBackgroundRMS, StdBackgroundRMS)

NOISE_SIGMA = 2.0

# The shape of the Background2D images, which every default box size
# divides
IMAGE_SHAPE = (600, 600)

ESTIMATORS = (StdBackgroundRMS, MADStdBackgroundRMS,
              BiweightScaleBackgroundRMS)


def make_sigma_clips():
    """
    Return the labeled sigma clipping options of the estimators.

    Returns
    -------
    clips : tuple of (str, `~astropy.stats.SigmaClip` or `None`) tuples
        The label and the value of each ``sigma_clip`` option.
    """
    return (('no clipping', None),
            ('sigma_clip 3', SigmaClip(sigma=3.0, maxiters=10)))


def print_header():
    """
    Print the column names of a calibration table.
    """
    print(f'{"estimator":>28}{"n_pixels":>10}{"mean/true":>11}'
          f'{"scatter/true":>14}{"ideal":>9}{"ratio":>8}')


def print_row(name, n_pixels, values):
    """
    Print the calibration row of one set of estimates.

    Parameters
    ----------
    name : str
        The name of the estimator.

    n_pixels : int
        The number of pixels behind each estimate.

    values : `~numpy.ndarray`
        The estimates.
    """
    mean = values.mean() / NOISE_SIGMA
    scatter = values.std(ddof=1) / NOISE_SIGMA
    ideal = 1.0 / np.sqrt(2.0 * (n_pixels - 1))
    print(f'{name:>28}{n_pixels:>10}{mean:11.4f}{scatter:14.4f}'
          f'{ideal:9.4f}{scatter / ideal:8.4f}')


def check_estimators(sizes, *, n_real=4000, seed=0):
    """
    Tabulate the bias and the scatter of the background RMS estimators
    on samples of Gaussian noise.

    Parameters
    ----------
    sizes : list of int
        The numbers of pixels of the samples.

    n_real : int, optional
        The number of noise realizations of each sample.

    seed : int, optional
        The random number generator seed.
    """
    rng = np.random.default_rng(seed)
    samples = {size: rng.normal(0.0, NOISE_SIGMA, (n_real, size))
               for size in sizes}

    print('\n== Background RMS estimators ==')
    print(f'Gaussian noise of sigma {NOISE_SIGMA:g}, {n_real} realizations '
          'per row.')
    print_guide([
        ('The mean/true column is the mean estimate divided by the true '
         'sigma. The ratio column is the scatter of the estimate divided '
         'by the ideal scatter of the standard deviation of n_pixels '
         'Gaussian pixels. Neither is 1 for every estimator, by design.'),
        ('Without clipping, the standard deviation (computed with N in the '
         'denominator) has a mean/true of about 1 - 3 / (4 N), 0.97 for 25 '
         'pixels, and a ratio of 1. The normalized median absolute '
         'deviation is low by a similar amount for a small sample, and its '
         'ratio is 1.6 to 1.7, which is the price of its robustness. The '
         'biweight scale is just under 1% high for a large sample, with a '
         'ratio of 1.03 to 1.05.'),
        ('Sigma clipping at 3 sigma removes the tails of the noise. It '
         'lowers the mean/true of the standard deviation by about 1.6% for '
         'a large sample (4% for 25 pixels) and raises its ratio by 5 to 7% '
         'for 100 pixels or more. The clipped biweight scale is unbiased '
         'for a large sample, with a ratio of 1.06 to 1.10.'),
    ])
    n_dropped = 0
    for clip_label, sigma_clip in make_sigma_clips():
        print(f'{clip_label}:')
        print_header()
        for estimator_class in ESTIMATORS:
            estimator = estimator_class(sigma_clip=sigma_clip)
            for size, data in samples.items():
                values = estimator(data, axis=1)

                # Nonfinite estimates would corrupt the mean and the
                # scatter, so they are excluded and counted
                finite = np.isfinite(values)
                n_dropped += n_real - np.count_nonzero(finite)
                print_row(estimator_class.__name__, size, values[finite])
    print(f'{n_dropped} realizations with nonfinite values dropped.')
    print_precision(n_real)


def check_background2d(box_sizes, *, n_real=10, seed=0):
    """
    Tabulate the bias and the scatter of the ``Background2D``
    background RMS map on images of Gaussian noise.

    Parameters
    ----------
    box_sizes : list of int
        The box sizes in pixels.

    n_real : int, optional
        The number of noise images.

    seed : int, optional
        The random number generator seed.
    """
    rng = np.random.default_rng(seed)
    images = rng.normal(0.0, NOISE_SIGMA, (n_real, *IMAGE_SHAPE))

    print('\n== Background2D background_rms map ==')
    print(f'Gaussian noise of sigma {NOISE_SIGMA:g}, {n_real} images of '
          f'shape {IMAGE_SHAPE}, default sigma clipping.')
    print_guide([
        ('Background2D clips each box at 3 sigma by default, so the '
         'mean/true column has the bias of the clipped estimator for '
         'n_pixels pixels (the box size squared) in the table above. The '
         'ratio column compares the scatter of the map pixels with the '
         'ideal scatter of one box. The map is interpolated between the '
         'boxes, which averages neighboring boxes, so the ratio is below '
         'the clipped single-box value above (0.93 to 0.96 for the '
         'standard deviation and the biweight scale, and about 1.5 for the '
         'normalized median absolute deviation). The default median '
         'filter of the low-resolution map (filter_size 3) lowers the '
         'ratio further, to about 0.4 to 0.7.'),
    ])
    n_dropped = 0
    n_boxes_min = np.inf
    for filter_size in (1, 3):
        print(f'filter_size {filter_size}:')
        print_header()
        for estimator_class in ESTIMATORS:
            # Background2D applies its own sigma clipping to each box
            # before it calls the estimator
            estimator = estimator_class(sigma_clip=None)
            for box_size in box_sizes:
                values = np.concatenate([
                    Background2D(data, box_size, filter_size=filter_size,
                                 bkg_rms_estimator=estimator,
                                 ).background_rms.ravel()
                    for data in images])
                finite = np.isfinite(values)
                n_dropped += values.size - np.count_nonzero(finite)
                print_row(estimator_class.__name__, box_size**2,
                          values[finite])
                n_boxes_min = min(n_boxes_min, values.size // box_size**2)
    print(f'{n_dropped} map pixels with nonfinite values dropped.')
    print_precision(n_boxes_min)


def print_precision(n_values):
    """
    Print the Monte Carlo precision of a standard deviation.

    Parameters
    ----------
    n_values : int
        The smallest number of independent estimates behind a row.
    """
    precision = 1.0 / np.sqrt(2.0 * n_values)
    print(f'Monte Carlo precision of a standard deviation: {precision:.4f}.')


def main():
    """
    Run the background RMS calibration checks.
    """
    parser = argparse.ArgumentParser(
        description='Monte Carlo calibration of the background RMS '
                    'estimators.')
    parser.add_argument('--sizes', type=parse_int_list,
                        default=[25, 100, 625, 2500],
                        help='comma-separated numbers of pixels of the '
                             'samples of the estimator check '
                             '(default: 25,100,625,2500)')
    parser.add_argument('--box-sizes', type=parse_int_list,
                        default=[10, 25, 50],
                        help='comma-separated box sizes of the '
                             'Background2D check (default: 10,25,50)')
    parser.add_argument('--n-real', type=int, default=4000,
                        help='number of noise realizations of each sample '
                             'in the estimator check '
                             '(default: %(default)s)')
    parser.add_argument('--n-images', type=int, default=10,
                        help='number of noise images in the Background2D '
                             'check (default: %(default)s)')
    parser.add_argument('--seed', type=int, default=0,
                        help='random number generator seed '
                             '(default: %(default)s)')
    parser.add_argument('--which', default='all',
                        choices=['all', 'estimators', 'background2d'],
                        help='which check to run (default: %(default)s)')
    args = parser.parse_args()

    print_environment()
    warnings.simplefilter('ignore')

    if args.which in ('all', 'estimators'):
        check_estimators(args.sizes, n_real=args.n_real, seed=args.seed)
    if args.which in ('all', 'background2d'):
        check_background2d(args.box_sizes, n_real=args.n_images,
                           seed=args.seed)


if __name__ == '__main__':
    main()
