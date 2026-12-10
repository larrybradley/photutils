#!/usr/bin/env python3
# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Monte Carlo verification of the ImageDepth flux limit.

This is a validation script rather than a timing benchmark. On pure
noise images of known pixel sigma, it compares the flux limit measured
by ``ImageDepth`` with the value expected for the aperture area if the
pixels are independent, which is ``n_sigma * sigma * sqrt(pi * r**2)``
for an aperture of radius ``r``.

The table lists the mean measured flux limit, the expected one, and
their ratio. The ``predicted`` column is the ratio computed from the
aperture weights and the correlation of the noise, with no other
effect. The ``meas/pred`` column is the measured ratio divided by
the predicted one, which is the actual check. The last column is the
scatter of the flux limit of one image over the noise realizations,
as a fraction of its mean. Each check starts with a short guide to
these columns.

Two checks are run, each for several aperture radii (``--radii``),
without sigma clipping and with the default clipping at 3 sigma:

* white Gaussian noise. The measured limit is below the expected
  one, by 12% for a radius of 1.5 pixels and by 1.4% for a radius of
  12 pixels. ``ImageDepth`` sums the pixels with the exact overlap
  method, and a pixel on the edge of the aperture with a weight ``w``
  adds ``w**2`` of its variance and not ``w``. The ``predicted``
  column includes this effect.

* spatially correlated noise, made by convolving white noise with a
  Gaussian kernel (``--kernel-fwhm``) and scaled to the same pixel
  sigma. Neighboring pixels then vary together, so the noise in an
  aperture is larger than the independent-pixel value and the
  measured limit is shallower. The ratio grows with the aperture
  radius toward the value for an aperture much larger than the
  kernel, which is printed with the table. The depth expected from
  the pixel sigma and the aperture area is therefore too optimistic
  for images with correlated noise, such as resampled images, which
  is the reason to measure the depth with apertures.

The default sigma clipping of the aperture fluxes removes the tails
of their distribution, so the measured limit of pure Gaussian noise
is about 1.5% below the ``predicted`` ratio (a ``meas/pred`` value of
about 0.985). Without clipping the two agree.

Run ``python benchmarks/mc_image_depth.py --help`` to see the
available options.
"""

import argparse
import warnings

import numpy as np
from astropy.stats import SigmaClip
from bench_helpers import print_environment, print_guide
from scipy.signal import fftconvolve

from photutils.aperture import CircularAperture
from photutils.segmentation import make_2dgaussian_kernel
from photutils.utils import ImageDepth

IMAGE_SHAPE = (500, 500)
NOISE_SIGMA = 2.0
N_SIGMA = 5.0
N_APERTURES = 1000

# The number of subpixel aperture offsets along each axis used to
# average the predicted aperture variance
N_SUBPIXEL = 4


def make_kernel(fwhm):
    """
    Return the kernel that correlates the noise.

    Parameters
    ----------
    fwhm : float
        The FWHM of the Gaussian kernel in pixels.

    Returns
    -------
    kernel : 2D `~numpy.ndarray`
        The kernel, scaled so that white noise convolved with it keeps
        its pixel variance.
    """
    size = 2 * int(np.ceil(2.0 * fwhm)) + 1
    kernel = make_2dgaussian_kernel(fwhm, size=size).array
    return kernel / np.sqrt(np.sum(kernel**2))


def make_noise(kernel, rng):
    """
    Return a noise image with the pixel sigma ``NOISE_SIGMA``.

    Parameters
    ----------
    kernel : 2D `~numpy.ndarray` or `None`
        The kernel that correlates the noise. The noise is white if it
        is `None`.

    rng : `~numpy.random.Generator`
        The random number generator.

    Returns
    -------
    data : 2D `~numpy.ndarray`
        The noise image.
    """
    if kernel is None:
        return rng.normal(0.0, NOISE_SIGMA, IMAGE_SHAPE)
    shape = tuple(size + kernel_size - 1 for size, kernel_size
                  in zip(IMAGE_SHAPE, kernel.shape, strict=True))
    white = rng.normal(0.0, NOISE_SIGMA, shape)
    return fftconvolve(white, kernel, mode='valid')


def predict_ratio(radius, kernel):
    """
    Return the predicted ratio of the aperture noise to the value for
    independent pixels and the aperture area.

    The variance of the aperture sum is computed from the exact
    aperture weights and the kernel, and averaged over a grid of
    subpixel aperture positions.

    Parameters
    ----------
    radius : float
        The aperture radius in pixels.

    kernel : 2D `~numpy.ndarray` or `None`
        The kernel that correlates the noise.

    Returns
    -------
    ratio : float
        The predicted ratio.
    """
    half = int(np.ceil(radius)) + 2
    shape = (2 * half + 1, 2 * half + 1)
    offsets = (np.arange(N_SUBPIXEL) + 0.5) / N_SUBPIXEL - 0.5
    variances = []
    for dx in offsets:
        for dy in offsets:
            aperture = CircularAperture((half + dx, half + dy), r=radius)
            weights = aperture.to_mask(method='exact').to_image(shape)
            if kernel is not None:
                weights = fftconvolve(weights, kernel, mode='full')
            variances.append(np.sum(weights**2))
    return np.sqrt(np.mean(variances) / (np.pi * radius**2))


def check_depth(label, radii, *, kernel=None, n_real=200, seed=0):
    """
    Compare the measured flux limits with the values expected for
    independent pixels.

    Parameters
    ----------
    label : str
        The name of the check.

    radii : list of float
        The aperture radii in pixels.

    kernel : 2D `~numpy.ndarray` or `None`, optional
        The kernel that correlates the noise. The noise is white if it
        is `None`.

    n_real : int, optional
        The number of noise images.

    seed : int, optional
        The random number generator seed.
    """
    rng = np.random.default_rng(seed)
    images = [make_noise(kernel, rng) for _ in range(n_real)]
    depth_seeds = rng.integers(2**31, size=n_real)
    clips = (('no clipping', None),
             ('sigma_clip 3', SigmaClip(sigma=3.0, maxiters=10)))

    print(f'\n== {label} ==')
    print(f'Pixel sigma {NOISE_SIGMA:g}, n_sigma {N_SIGMA:g}, '
          f'{N_APERTURES} apertures per image, {n_real} images of shape '
          f'{IMAGE_SHAPE}.')
    if kernel is not None:
        print('Predicted ratio for an aperture much larger than the '
              f'kernel: {np.sum(kernel):.4f}.')
    if kernel is None:
        cause = ('A pixel on the edge of the aperture with the exact '
                 'overlap weight w adds w**2 of its variance and not w, '
                 'so the ratio is below 1 for a small aperture.')
    else:
        cause = ('Neighboring pixels vary together, so the noise in an '
                 'aperture is larger than the independent-pixel value and '
                 'the ratio grows with the aperture radius.')
    print_guide([('The ratio column is the measured flux limit divided by '
                  'the expected one for independent pixels and the '
                  f'aperture area, and it is not 1 by design. {cause} The '
                  'predicted column is the ratio computed from the aperture '
                  'weights and the noise correlation, and the meas/pred '
                  'column compares the two. Without clipping, meas/pred '
                  'should be 1 within the Monte Carlo precision printed '
                  'below the tables. With clipping, it should be about '
                  '0.985, because clipping at 3 sigma lowers the standard '
                  'deviation of the Gaussian aperture fluxes by that '
                  'factor.')])
    n_dropped = 0
    precision = 0.0
    for clip_label, sigma_clip in clips:
        print(f'{clip_label}:')
        print(f'{"aperture radius":>26}{"measured":>12}{"expected":>12}'
              f'{"ratio":>8}{"predicted":>11}{"meas/pred":>11}'
              f'{"scatter":>9}')
        for radius in radii:
            limits = np.empty(n_real)
            for i, (data, depth_seed) in enumerate(
                    zip(images, depth_seeds, strict=True)):
                depth = ImageDepth(radius, n_sigma=N_SIGMA,
                                   n_apertures=N_APERTURES, n_iters=1,
                                   seed=depth_seed, sigma_clip=sigma_clip,
                                   progress_bar=False)
                limits[i] = depth(data, None)[0]

            # Nonfinite limits would corrupt the mean, so they are
            # excluded and counted
            finite = np.isfinite(limits)
            n_dropped += n_real - np.count_nonzero(finite)
            limits = limits[finite]

            measured = limits.mean()
            scatter = limits.std(ddof=1) / measured
            precision = max(precision, scatter / np.sqrt(len(limits)))
            expected = N_SIGMA * NOISE_SIGMA * np.sqrt(np.pi) * radius
            ratio = measured / expected
            predicted = predict_ratio(radius, kernel)
            print(f'{f"{radius:g} px":>26}{measured:12.4f}{expected:12.4f}'
                  f'{ratio:8.4f}{predicted:11.4f}{ratio / predicted:11.4f}'
                  f'{scatter:9.4f}')
    print(f'{n_dropped} realizations with nonfinite values dropped.')
    print(f'Monte Carlo precision of a ratio: {precision:.4f} or better.')


def parse_float_list(text):
    """
    Parse a comma-separated list of positive floats.

    Parameters
    ----------
    text : str
        The comma-separated values (e.g., ``'1.5,3,6'``).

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
    Run the ImageDepth checks.
    """
    parser = argparse.ArgumentParser(
        description='Monte Carlo verification of the ImageDepth flux '
                    'limit.')
    parser.add_argument('--radii', type=parse_float_list,
                        default=[1.5, 3.0, 6.0, 12.0],
                        help='comma-separated aperture radii in pixels '
                             '(default: 1.5,3,6,12)')
    parser.add_argument('--kernel-fwhm', type=float, default=2.5,
                        help='FWHM in pixels of the Gaussian kernel that '
                             'correlates the noise (default: %(default)s)')
    parser.add_argument('--n-real', type=int, default=200,
                        help='number of noise images per check '
                             '(default: %(default)s)')
    parser.add_argument('--seed', type=int, default=0,
                        help='random number generator seed '
                             '(default: %(default)s)')
    parser.add_argument('--which', default='all',
                        choices=['all', 'white', 'correlated'],
                        help='which check to run (default: %(default)s)')
    args = parser.parse_args()

    print_environment()
    warnings.simplefilter('ignore')

    if args.which in ('all', 'white'):
        check_depth('White noise', args.radii, n_real=args.n_real,
                    seed=args.seed)
    if args.which in ('all', 'correlated'):
        check_depth('Correlated noise (Gaussian kernel of FWHM '
                    f'{args.kernel_fwhm:g} px)', args.radii,
                    kernel=make_kernel(args.kernel_fwhm),
                    n_real=args.n_real, seed=args.seed)


if __name__ == '__main__':
    main()
