#!/usr/bin/env python3
# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Monte Carlo verification of the ApertureStats error properties.

This is a validation script rather than a timing benchmark. It checks
the ``mean_err``, ``median_err``, and ``sum_err`` properties of
``ApertureStats`` against the scatter of ``mean``, ``median``, and
``sum`` over many noise realizations of a circular aperture, for
several aperture radii, with and without sigma clipping.

Every realization uses the same aperture footprint. The apertures are
placed on a grid with an integer pixel spacing, so each one covers
its pixels in the same way and each one has independent noise.

Two checks are run:

* pure Gaussian noise. The ``mean_err`` and ``median_err`` values
  are computed from the standard deviation of the pixel values in
  the aperture, and ``sum_err`` is propagated from the ``error``
  array. Three effects are expected.

  The sample standard deviation underestimates the true one by
  about ``1 / (4 N)`` for ``N`` pixels, so the mean reported
  ``mean_err`` is a few percent low for an aperture of a few pixels.

  The ``median_err`` is a large-sample approximation. The scatter of
  the median of a few pixels is smaller than that approximation, in
  particular for an even number of pixels, where the median is the
  mean of the two central values.

  Sigma clipping removes the tails of the noise, so the standard
  deviation of the surviving pixels is smaller than the true one, and
  ``mean_err`` and ``median_err`` are about 3% low for clipping at
  3 sigma (more for a tighter clip). The ``sum_err`` is the
  quadrature sum of the ``error`` values of the surviving pixels.
  The sum is clipped separately from the mean and the median, on the
  pixels of its own footprint. With the default
  ``sum_method='exact'``, that footprint is every pixel that overlaps
  the aperture, which includes edge pixels that the mean and the
  median do not use. The clipping limits follow the median of the
  same pixels, which correlates the removed pixels with the sum, so
  the clipped ``sum`` of a large aperture scatters 1 to 2% more than
  ``sum_err``.

* a Gaussian source centered in each aperture (``--amplitude``). The
  ``sum_err`` still matches the scatter of ``sum``. The ``mean_err``
  and ``median_err`` values do not, and are not meant to. They
  describe the spread of the pixel values within the aperture, which
  now includes the profile of the source, so they are many times
  larger than the scatter of the mean and the median over the noise.

  With sigma clipping, the faint edge pixels of the exact-method
  footprint of the sum lower its clipping limit. For some radii the
  limit falls just above the brightest source pixels. With the
  default options and a 4-pixel radius, the limit is about 20.5 and
  the peak pixel is 19.7. The brightest pixels are then removed in
  some realizations only, and each removal lowers the sum by the
  value of that pixel. This adds scatter to the clipped ``sum`` that
  ``sum_err`` does not include, so the ratio is about 1.75.

Each table has one or two rows after the three checked properties.
They remove the effects above that are not noise, so with the
default number of realizations their ratios are within about 2% of 1
even where the other ratios are not. The rest comes from the
clipping limits, which follow the noise of the clipped pixels.

* ``mean (noise only)`` compares the scatter of the mean with the
  noise error ``sigma / sqrt(N)``, where ``N`` is the number of
  pixels in the mean. With sigma clipping, the scatter is measured
  among realizations with the same ``N``.

* ``sum (fixed clip area)``, printed with sigma clipping only,
  compares the scatter of the sum among realizations with the same
  clipped area of the sum footprint with ``sum_err``.

Run ``python benchmarks/mc_aperture_stats_err.py --help`` to see the
available options.
"""

import argparse
import textwrap
import warnings

import numpy as np
from astropy.stats import SigmaClip
from bench_helpers import print_environment

from photutils.aperture import ApertureStats, CircularAperture

NOISE_SIGMA = 1.0

# The subpixel offset of every aperture center from a pixel center
SUBPIXEL_OFFSET = (0.3, -0.2)

# The standard deviation in pixels of the Gaussian source of the
# source check
SOURCE_SIGMA = 2.0

# The number of apertures along each axis of one simulated image
GRID_SIDE = 50

# The (value, error) property pairs that are checked
STAT_KINDS = (('mean', 'mean_err'),
              ('median', 'median_err'),
              ('sum', 'sum_err'))


def make_scene(radius, *, amplitude=0.0):
    """
    Return the noiseless image and the apertures of one simulated
    image.

    Parameters
    ----------
    radius : float
        The aperture radius in pixels.

    amplitude : float, optional
        The peak of the Gaussian source centered in each aperture. No
        source is added if it is zero.

    Returns
    -------
    model : 2D `~numpy.ndarray`
        The noiseless image.

    aperture : `~photutils.aperture.CircularAperture`
        The grid of apertures, which all cover their pixels in the
        same way.
    """
    half = int(np.ceil(radius)) + 2
    spacing = 2 * half + 1
    x_cen = half + SUBPIXEL_OFFSET[0]
    y_cen = half + SUBPIXEL_OFFSET[1]
    yy, xx = np.mgrid[:spacing, :spacing]
    r2 = (xx - x_cen) ** 2 + (yy - y_cen) ** 2
    tile = amplitude * np.exp(-r2 / (2.0 * SOURCE_SIGMA**2))
    model = np.tile(tile, (GRID_SIDE, GRID_SIDE))

    offsets = spacing * np.arange(GRID_SIDE)
    x_grid, y_grid = np.meshgrid(x_cen + offsets, y_cen + offsets)
    positions = np.column_stack((x_grid.ravel(), y_grid.ravel()))
    return model, CircularAperture(positions, r=radius)


def measure(radius, sigma_clip, *, amplitude=0.0, n_real=20000, rng=None):
    """
    Return the measured values and reported errors of the apertures.

    Parameters
    ----------
    radius : float
        The aperture radius in pixels.

    sigma_clip : `~astropy.stats.SigmaClip` or `None`
        The sigma clipping applied by ``ApertureStats``.

    amplitude : float, optional
        The peak of the Gaussian source centered in each aperture.

    n_real : int, optional
        The number of noise realizations of the aperture.

    rng : `~numpy.random.Generator` or `None`, optional
        The random number generator.

    Returns
    -------
    results : 2D `~numpy.ndarray`
        The value and the reported error of each kind in
        ``STAT_KINDS``, with one realization per row.

    n_pixels : 1D `~numpy.ndarray`
        The number of pixels used for the mean and the median of each
        realization.

    sum_area : 1D `~numpy.ndarray`
        The area of the unclipped pixels used for the sum of each
        realization.
    """
    rng = np.random.default_rng(rng)
    model, aperture = make_scene(radius, amplitude=amplitude)
    error = np.full(model.shape, NOISE_SIGMA)
    results = []
    n_pixels = []
    sum_area = []
    n_images = int(np.ceil(n_real / len(aperture)))
    for _ in range(n_images):
        data = model + rng.normal(0.0, NOISE_SIGMA, model.shape)
        stats = ApertureStats(data, aperture, error=error,
                              sigma_clip=sigma_clip)
        columns = []
        for value, err in STAT_KINDS:
            columns.extend((getattr(stats, value), getattr(stats, err)))
        results.append(np.column_stack(columns))
        n_pixels.append(stats.center_aper_area.value)
        sum_area.append(stats.sum_aper_area.value)
    results = np.concatenate(results)[:n_real]
    n_pixels = np.concatenate(n_pixels)[:n_real]
    sum_area = np.concatenate(sum_area)[:n_real]
    return results, n_pixels, sum_area


def fixed_area_scatter(values, areas):
    """
    Return the scatter of values among realizations with the same
    area.

    The scatter is the pooled standard deviation of the values within
    each group of realizations with the same area, which removes the
    scatter caused by differences in the clipped pixels.

    Parameters
    ----------
    values : 1D `~numpy.ndarray`
        The measured value of each realization.

    areas : 1D `~numpy.ndarray`
        The area (or number of pixels) of each realization.

    Returns
    -------
    scatter : float
        The pooled standard deviation.
    """
    _, groups, counts = np.unique(np.round(areas, 6), return_inverse=True,
                                  return_counts=True)
    group_means = np.bincount(groups, weights=values) / counts
    residuals = values - group_means[groups]
    return np.sqrt(np.sum(residuals**2) / (len(values) - len(counts)))


def check_errors(label, radii, *, clip_sigma=3.0, amplitude=0.0,
                 n_real=20000, seed=0):
    """
    Compare the reported errors with the scatter of the statistics
    over noise realizations.

    Parameters
    ----------
    label : str
        The name of the check.

    radii : list of float
        The aperture radii in pixels.

    clip_sigma : float, optional
        The number of standard deviations of the sigma clipping.

    amplitude : float, optional
        The peak of the Gaussian source centered in each aperture.

    n_real : int, optional
        The number of noise realizations of each aperture.

    seed : int, optional
        The random number generator seed.
    """
    rng = np.random.default_rng(seed)
    clips = (('no clipping', None),
             (f'sigma_clip {clip_sigma:g}', SigmaClip(sigma=clip_sigma)))

    print(f'\n== {label} ==')
    print(f'Noise sigma {NOISE_SIGMA:g}, {n_real} realizations per case.')
    guide = [('Each ratio is the Monte Carlo scatter divided by the mean '
              'reported error.')]
    if amplitude == 0:
        guide.append('For a few pixels, the mean ratio is a few percent '
                     'above 1 because the sample standard deviation is '
                     'biased low, and the median ratio can be slightly '
                     'above or below 1. Sigma clipping raises the mean and '
                     'median ratios by 1 to 3%.')
    else:
        guide.append('The mean_err and median_err values include the '
                     'spread of the source profile within the aperture, '
                     'so the mean and median ratios are below 1 by '
                     'design. They are close to 1 only where sigma '
                     'clipping removes the source pixels (a large '
                     'aperture). With sigma clipping, the sum is clipped '
                     'on its exact-method footprint, which can remove its '
                     'brightest source pixels in some realizations only. '
                     'This raises the sum ratio.')
    guide.append('The "noise only" and "fixed clip area" rows remove these '
                 'effects, so with the default number of realizations '
                 'their ratios should be within about 2% of 1. The rest '
                 'comes from the clipping limits, which follow the noise '
                 'of the clipped pixels.')
    for paragraph in guide:
        print(textwrap.fill(paragraph, width=79))

    n_kept_min = n_real
    for radius in radii:
        for clip_label, sigma_clip in clips:
            results, n_pixels, sum_area = measure(
                radius, sigma_clip, amplitude=amplitude, n_real=n_real,
                rng=rng)

            # Realizations with a nonfinite value (e.g., an aperture
            # with every pixel clipped) would corrupt the scatter, so
            # they are excluded and counted
            finite = np.all(np.isfinite(results), axis=1)
            n_dropped = n_real - np.count_nonzero(finite)
            results = results[finite]
            n_pixels = n_pixels[finite]
            sum_area = sum_area[finite]
            n_kept_min = min(n_kept_min, len(results))

            rows = []
            for i, (value, _) in enumerate(STAT_KINDS):
                rows.append((value, results[:, 2 * i].std(ddof=1),
                             results[:, 2 * i + 1].mean()))

            # The mean is the first value column and the sum is the
            # last value column, followed by its error
            rows.append(('mean (noise only)',
                         fixed_area_scatter(results[:, 0], n_pixels),
                         np.mean(NOISE_SIGMA / np.sqrt(n_pixels))))
            if sigma_clip is not None:
                rows.append(('sum (fixed clip area)',
                             fixed_area_scatter(results[:, -2], sum_area),
                             results[:, -1].mean()))

            print(f'\nAperture radius {radius:g} px, {clip_label}, '
                  f'{n_pixels.mean():.1f} pixels in the mean and median, '
                  f'{n_dropped} realizations with nonfinite values '
                  'dropped.')
            print(f'{"quantity":>26}{"MC scatter":>12}{"reported":>12}'
                  f'{"ratio":>8}')
            for name, mc, reported in rows:
                print(f'{name:>26}{mc:12.5f}{reported:12.5f}'
                      f'{mc / reported:8.4f}')
    precision = 1.0 / np.sqrt(2.0 * n_kept_min)
    print(f'Monte Carlo precision of a standard deviation: {precision:.4f}.')


def parse_float_list(text):
    """
    Parse a comma-separated list of positive floats.

    Parameters
    ----------
    text : str
        The comma-separated values (e.g., ``'1.5,4,12'``).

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
    Run the ApertureStats error checks.
    """
    parser = argparse.ArgumentParser(
        description='Monte Carlo verification of the ApertureStats '
                    'error properties.')
    parser.add_argument('--radii', type=parse_float_list,
                        default=[1.5, 4.0, 12.0],
                        help='comma-separated aperture radii in pixels '
                             '(default: 1.5,4,12)')
    parser.add_argument('--clip-sigma', type=float, default=3.0,
                        help='number of standard deviations of the sigma '
                             'clipping (default: %(default)s)')
    parser.add_argument('--amplitude', type=float, default=20.0,
                        help='peak of the Gaussian source of the source '
                             'check in units of the noise sigma '
                             '(default: %(default)s)')
    parser.add_argument('--n-real', type=int, default=20000,
                        help='number of noise realizations of each '
                             'aperture (default: %(default)s)')
    parser.add_argument('--seed', type=int, default=0,
                        help='random number generator seed '
                             '(default: %(default)s)')
    parser.add_argument('--which', default='all',
                        choices=['all', 'noise', 'source'],
                        help='which check to run (default: %(default)s)')
    args = parser.parse_args()

    print_environment()
    warnings.simplefilter('ignore')

    if args.which in ('all', 'noise'):
        check_errors('Pure noise', args.radii, clip_sigma=args.clip_sigma,
                     n_real=args.n_real, seed=args.seed)
    if args.which in ('all', 'source'):
        check_errors(f'Gaussian source (sigma {SOURCE_SIGMA:g} px, peak '
                     f'{args.amplitude:g}) in each aperture', args.radii,
                     clip_sigma=args.clip_sigma,
                     amplitude=args.amplitude * NOISE_SIGMA,
                     n_real=args.n_real, seed=args.seed)


if __name__ == '__main__':
    main()
