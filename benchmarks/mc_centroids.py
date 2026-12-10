#!/usr/bin/env python3
# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Monte Carlo calibration of the centroid functions.

This is a validation script rather than a timing benchmark. The
centroid functions report no errors, so this script does not compare
a reported error with a scatter. It is a calibration table instead.
For a circular Gaussian source in white Gaussian noise, it gives the
bias (the mean centroid minus the true position) and the scatter of
``centroid_com``, ``centroid_quadratic``, ``centroid_1dg``,
``centroid_2dg``, and ``centroid_symmetry`` over many noise
realizations, for several signal-to-noise ratios (``--snr``) and
subpixel positions of the source. Each function is called with its
default options on the whole cutout.

The reference is the Cramer-Rao bound, the smallest scatter that an
unbiased centroid can have. It is computed from the Fisher matrix of
the amplitude, position, and width of the pixelated source. For a
well-sampled Gaussian of standard deviation ``s`` it is close to
``sqrt(2) * s / snr``, where ``snr`` is the signal-to-noise ratio of
the optimally weighted flux, which is how the signal-to-noise ratio is
defined here. The last columns are the scatter divided by the bound.

The known effects are:

* ``centroid_2dg`` fits the true model and reaches the bound, with no
  significant bias.

* ``centroid_1dg`` fits the marginal sums of the cutout, which add
  the noise of every row or column to the profile. Its scatter is 1.4
  to 1.5 times the bound for the default cutout and grows with the
  cutout size (``--size``).

* ``centroid_com`` weights each pixel by its distance from the
  origin, so the noise far from the source dominates. Its scatter is
  about 3 times the bound for the default cutout and grows quickly
  with the cutout size.

* ``centroid_quadratic`` fits a quadratic polynomial to the 5x5 pixels
  around the brightest pixel. A Gaussian is not a quadratic over that
  box, so the result is biased toward the center of the brightest
  pixel, whatever the signal-to-noise ratio. For this source the bias
  is 0.06 pixels for an offset of 0.3 pixels, which is several times
  the bound at a signal-to-noise ratio of 200. A source halfway
  between pixels has no mean bias, because the brightest pixel changes
  from one realization to the next, but the same effect then appears
  as a scatter of 0.05 pixels. The bias is about a third as large with
  ``fit_boxsize=3`` and is smaller for a broader source. A source
  centered on a pixel has no bias and a scatter at the bound. At a
  signal-to-noise ratio of 20 the brightest pixel is sometimes a noise
  peak, which gives outliers and a few failed fits.

* ``centroid_symmetry`` uses only the pixels within its ``radius`` of
  the center. Its scatter is 1.05 to 1.3 times the bound.

The table starts with a short guide to the typical ratios of each
function and to the size of a significant bias.

Run ``python benchmarks/mc_centroids.py --help`` to see the available
options.
"""

import argparse
import warnings

import numpy as np
from bench_helpers import parse_int_list, print_environment, print_guide

from photutils.centroids import (centroid_1dg, centroid_2dg, centroid_com,
                                 centroid_quadratic, centroid_symmetry)

NOISE_SIGMA = 1.0

# The standard deviation of the Gaussian source in pixels
SOURCE_SIGMA = 1.5

# The (x, y) offsets of the source from the center of the central
# pixel of the cutout
OFFSETS = ((0.0, 0.0), (0.3, 0.1), (0.5, 0.5))

CENTROID_FUNCS = (centroid_com, centroid_quadratic, centroid_1dg,
                  centroid_2dg, centroid_symmetry)


def make_source(size, offset, snr):
    """
    Return the noiseless cutout of the source, its true position, and
    the Cramer-Rao bound of its position.

    Parameters
    ----------
    size : int
        The size of the square cutout in pixels.

    offset : tuple of float
        The ``(x, y)`` offset of the source from the center of the
        central pixel of the cutout.

    snr : float
        The signal-to-noise ratio of the optimally weighted flux of
        the source.

    Returns
    -------
    model : 2D `~numpy.ndarray`
        The noiseless cutout.

    xy_true : `~numpy.ndarray`
        The true ``(x, y)`` position.

    bound : `~numpy.ndarray`
        The Cramer-Rao bounds of the ``x`` and ``y`` positions.
    """
    xy_true = (size - 1) / 2 + np.array(offset)
    yy, xx = np.mgrid[:size, :size]
    dx = xx - xy_true[0]
    dy = yy - xy_true[1]
    profile = np.exp(-(dx**2 + dy**2) / (2.0 * SOURCE_SIGMA**2))
    amplitude = snr * NOISE_SIGMA / np.sqrt(np.sum(profile**2))
    model = amplitude * profile

    # The derivatives of the model with respect to its amplitude,
    # x and y positions, and standard deviation
    jacobian = np.array([profile,
                         model * dx / SOURCE_SIGMA**2,
                         model * dy / SOURCE_SIGMA**2,
                         model * (dx**2 + dy**2) / SOURCE_SIGMA**3])
    jacobian = jacobian.reshape(4, -1)
    fisher = jacobian @ jacobian.T / NOISE_SIGMA**2
    bound = np.sqrt(np.diag(np.linalg.inv(fisher))[1:3])
    return model, xy_true, bound


def check_centroids(snrs, *, size=11, n_real=1000, seed=0):
    """
    Tabulate the bias and the scatter of the centroid functions.

    Parameters
    ----------
    snrs : list of int
        The signal-to-noise ratios of the source.

    size : int, optional
        The size of the square cutout in pixels.

    n_real : int, optional
        The number of noise realizations of each case.

    seed : int, optional
        The random number generator seed.
    """
    rng = np.random.default_rng(seed)

    print('\n== Centroid functions ==')
    print(f'Gaussian source of sigma {SOURCE_SIGMA:g} px in a {size}x{size} '
          f'cutout, noise sigma {NOISE_SIGMA:g}, {n_real} realizations per '
          'case.')
    bias_limit = 3.0 / np.sqrt(n_real)
    print_guide([
        ('The ratio columns are the scatter divided by the Cramer-Rao '
         'bound, the smallest scatter that an unbiased centroid can have. '
         'A ratio of 1 is the best possible, and each function has its own '
         'typical ratio, which is not a bug. For the default 11x11 cutout, '
         'the typical ratios are about 1 for centroid_2dg, 1.05 to 1.3 for '
         'centroid_symmetry, 1.4 to 1.5 for centroid_1dg, and about 3 for '
         'centroid_com. Those of centroid_1dg and centroid_com grow with '
         'the cutout size (--size).'),
        ('centroid_quadratic fits a quadratic polynomial around the '
         'brightest pixel. It is close to the bound for a source centered '
         'on a pixel, but it is biased toward the center of the brightest '
         'pixel for the (0.3, 0.1) offset (by about 0.06 px in x) and '
         'scatters by about 0.05 px for the (0.5, 0.5) offset, whatever '
         'the S/N, so its ratios there grow with the S/N. At S/N 20 the '
         'brightest pixel is sometimes a noise peak, which raises its '
         'ratios and drops a few fits.'),
        ('A bias is significant only if it is larger than about '
         f'{bias_limit:.2f} times the scatter (3 / sqrt({n_real})).'),
    ])
    for snr in snrs:
        for offset in OFFSETS:
            model, xy_true, bound = make_source(size, offset, snr)
            noise = rng.normal(0.0, NOISE_SIGMA, (n_real, size, size))
            print(f'S/N {snr:g}, peak {model.max():.1f} sigma, source '
                  f'offset ({offset[0]:g}, {offset[1]:g}) px, Cramer-Rao '
                  f'bound {bound[0]:.5f} px:')
            print(f'{"function":>20}{"x bias":>10}{"y bias":>10}'
                  f'{"x scatter":>11}{"y scatter":>11}{"x ratio":>9}'
                  f'{"y ratio":>9}{"dropped":>9}')
            for func in CENTROID_FUNCS:
                xy = np.array([func(model + noise_i) for noise_i in noise])

                # Nonfinite centroids (e.g., a quadratic fit with no
                # maximum) would corrupt the bias and the scatter, so
                # they are excluded and counted
                finite = np.all(np.isfinite(xy), axis=1)
                xy = xy[finite]
                bias = xy.mean(axis=0) - xy_true
                scatter = xy.std(axis=0, ddof=1)
                ratio = scatter / bound
                print(f'{func.__name__:>20}{bias[0]:10.5f}{bias[1]:10.5f}'
                      f'{scatter[0]:11.5f}{scatter[1]:11.5f}{ratio[0]:9.3f}'
                      f'{ratio[1]:9.3f}{n_real - len(xy):9d}')
    precision = 1.0 / np.sqrt(2.0 * n_real)
    print(f'Monte Carlo precision of a standard deviation: {precision:.4f}.')


def main():
    """
    Run the centroid calibration check.
    """
    parser = argparse.ArgumentParser(
        description='Monte Carlo calibration of the centroid functions.')
    parser.add_argument('--snr', type=parse_int_list, default=[20, 50, 200],
                        help='comma-separated signal-to-noise ratios of '
                             'the source (default: 20,50,200)')
    parser.add_argument('--size', type=int, default=11,
                        help='size of the square cutout in pixels, an odd '
                             'number (default: %(default)s)')
    parser.add_argument('--n-real', type=int, default=1000,
                        help='number of noise realizations of each case '
                             '(default: %(default)s)')
    parser.add_argument('--seed', type=int, default=0,
                        help='random number generator seed '
                             '(default: %(default)s)')
    args = parser.parse_args()

    print_environment()
    warnings.simplefilter('ignore')

    check_centroids(args.snr, size=args.size, n_real=args.n_real,
                    seed=args.seed)


if __name__ == '__main__':
    main()
