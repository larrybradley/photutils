#!/usr/bin/env python3
# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Monte Carlo verification of the PSFPhotometry parameter errors.

This is a validation script rather than a timing benchmark. It checks
the reported position and flux errors of ``PSFPhotometry``, and the
reported covariance between the x and y positions, against the scatter
of the fitted values over many noise realizations.

Three scenes are checked, each with an elliptical, rotated Gaussian
PRF, Gaussian noise, and a matching ``error`` array:

* an isolated source.

* a pair of sources fitted as one group whose ``fit_shape`` regions
  do not overlap.

* a blended pair fitted as one group whose ``fit_shape`` regions
  overlap. A pixel in both regions is a single measurement, so the
  group fit must use it only once. A fit that counts it once for each
  source reports errors that are too small, which shows up here as
  ratios well above one. The ratios grow as the sources get closer
  (``--separation``).

Every fit starts from the true positions and fluxes, so the check
isolates the errors from the convergence of the fit.

The other scenes vary one ingredient of the isolated source at a time.
Their tables also list the bias, which is the mean fitted value minus
the true value:

* ``IterativePSFPhotometry`` on a blended pair whose fainter source
  is found only in the second pass, in the ``new`` and ``all`` modes
  (``iterative-new`` and ``iterative-all``). The positions come from
  the source finder instead of the truth. The ``new`` mode fits the
  bright source alone and the faint source alone on the residual
  image, so each fit ignores the other source. The bright source then
  absorbs part of the faint one. Both sources are biased by several
  times their reported errors, and the scatter of the faint source
  does not match its reported errors. The ``all`` mode refits both
  sources as one group on the original data, which removes the bias
  and gives ratios close to one.

* no ``error`` input (``no-error``). The fitter then scales the
  parameter covariance by the variance of the fit residuals. The mean
  reported errors match the ones with an ``error`` array, but each
  reported error carries the scatter of that variance estimate.

* Poisson noise, with the ``error`` array computed by
  ``calc_total_error`` from each noisy image (``poisson``), which is
  how the function is normally used. The weight of a pixel then
  depends on its own noise. A pixel that scattered low gets a smaller
  error and a larger weight, so the fitted flux is biased low by
  about one reported error, the positions are biased by a few tenths
  of their reported errors, and the scatter of every parameter exceeds
  its reported error. This is
  a property of weights estimated from the data and not of the fit.
  The ``poisson-model`` scene uses the same noise with the ``error``
  array computed from the noiseless model image, which gives ratios
  close to one and no bias.

* an ``ImagePSF`` model that samples the same Gaussian PRF on an
  oversampled grid (``image-psf``).

* a ``CircularGaussianPRF`` model with a free FWHM (``free-fwhm``),
  which adds the FWHM error and the covariance between the flux and
  the FWHM.

* the same fit through ``fit_2dgaussian`` with its default initial
  flux and FWHM (``fit-helpers``). The ``fit_fwhm`` function returns
  only the fitted FWHM, so its scatter is compared with the FWHM
  error reported by ``fit_2dgaussian``.

The output starts with a short guide to the table columns. Each table
has a ``precision`` column, the Monte Carlo precision of the ratio of
its row, which is larger for a covariance than for an error. Where a
bias is shown, the ``bias/err`` column is the bias in units of the
reported error. The scenes whose ratios or biases are expected to
differ from the ideal values print a note below their header.

Run ``python benchmarks/mc_psf_err.py --help`` to see the available
options.
"""

import argparse
import warnings

import numpy as np
from astropy.table import Table
from bench_helpers import print_environment, print_guide

from photutils.detection import DAOStarFinder
from photutils.psf import (CircularGaussianPRF, GaussianPRF, ImagePSF,
                           IterativePSFPhotometry, PSFPhotometry,
                           SourceGrouper, fit_2dgaussian, fit_fwhm)
from photutils.utils import calc_total_error

IMAGE_SHAPE = (61, 61)
FIT_SHAPE = (9, 9)
NOISE_SIGMA = 0.5

# The position of the first source and the fluxes of the two sources
XY_FIRST = (28.2, 28.4)
FLUXES = (500.0, 700.0)

# The separation of the grouped pair with fit_shape regions that do
# not overlap
DISJOINT_SEPARATION = (12.1, 1.7)

# The fitted parameters, in the order of their rows in the parameter
# covariance matrix of a source
PARAM_NAMES = ('flux', 'x', 'y')

# The separation and fluxes of the pair fitted with
# IterativePSFPhotometry, and the detection threshold of its source
# finder in units of the noise sigma. The faint source is hidden in
# the wing of the bright one until the bright one is subtracted.
ITERATIVE_SEPARATION = (3.5, -2.0)
ITERATIVE_FLUXES = (700.0, 100.0)
FINDER_NSIGMA = 6.0

# The source flux and the effective gain of the scenes with Poisson
# noise
POISSON_FLUX = 5000.0
POISSON_GAIN = 1.0

# The oversampling factor and the size in detector pixels of the
# ImagePSF model
IMAGE_PSF_OVERSAMPLING = 4
IMAGE_PSF_SIZE = 25

# The FWHM of the circular Gaussian PRF with a free FWHM
CIRCULAR_FWHM = 3.0

# The reading guide printed before the first table
GUIDE = (
    ('Each ratio is the Monte Carlo scatter (or covariance) divided by '
     'the mean reported error (or covariance). It should be 1 within '
     'about 3 times the precision column, which is the Monte Carlo '
     'precision of that ratio. A covariance ratio is less precise than '
     'an error ratio, and more so for a weak correlation.'),
    ('Where they are shown, the bias is the mean fitted value minus the '
     'true value, and bias/err is the bias in units of the mean '
     'reported error. With n realizations, bias/err should be within '
     'about 3 / sqrt(n) of zero (0.05 for 4000 and 0.09 for 1000).'),
    ('A scene whose ratios or biases are expected to differ from these '
     'values says so below its header.'),
)

# The notes printed below the headers of the scenes with known effects
BLENDED_NOTE = (
    'The fit_shape regions of the two sources share pixels. The group fit '
    'must use each shared pixel once. A fit that used it once for each '
    'source would report errors that are too small, which would show up '
    'here as ratios well above 1.')
ITERATIVE_NOTES = {
    'new': ('Expected to differ. The new mode fits the bright source alone '
            'and then the faint source alone on the residual image, so the '
            'bright source absorbs part of the faint one. Both sources are '
            'biased by several times their reported errors (see bias/err), '
            'and the scatter of the faint source does not match its '
            'reported errors. The all mode below removes these effects.'),
    'all': ('The all mode refits both sources as one group on the original '
            'data, so the ratios should be close to 1 and the biases '
            'consistent with zero.'),
}
NO_ERROR_NOTE = (
    'Without an error array, the fitter scales the parameter covariance by '
    'the variance of the fit residuals. Each reported error then carries '
    'the scatter of that variance estimate, but the mean reported errors '
    'still match the Monte Carlo scatter.')
POISSON_DATA_NOTE = (
    'Expected to differ. The error array is computed from each noisy '
    'image, so a pixel that scattered low gets a smaller error and a '
    'larger weight. The flux is then biased low by about one reported '
    'error and the positions by a few tenths of their reported errors, '
    'and the scatter of every parameter exceeds its reported error. '
    'This is a property of weights estimated from the data and not of the '
    'fit. The next scene, with the error array computed from the model, '
    'has ratios close to 1 and no bias.')


def make_psf_model():
    """
    Return the PSF model of the sources.

    Returns
    -------
    model : `~photutils.psf.GaussianPRF`
        An elliptical, rotated Gaussian PRF, for which the x and y
        positions of a source are correlated.
    """
    return GaussianPRF(x_fwhm=2.0, y_fwhm=4.0, theta=30.0)


def make_image_psf_model():
    """
    Return an image-based PSF model of the sources.

    Returns
    -------
    model : `~photutils.psf.ImagePSF`
        The PRF of `make_psf_model` sampled on an oversampled grid.
    """
    size = IMAGE_PSF_SIZE * IMAGE_PSF_OVERSAMPLING + 1
    center = (size - 1) / 2
    yy, xx = np.mgrid[:size, :size]
    psf_model = make_psf_model()
    data = psf_model((xx - center) / IMAGE_PSF_OVERSAMPLING,
                     (yy - center) / IMAGE_PSF_OVERSAMPLING)
    return ImagePSF(data, oversampling=IMAGE_PSF_OVERSAMPLING)


def make_free_fwhm_model():
    """
    Return a circular PSF model with a free FWHM.

    Returns
    -------
    model : `~photutils.psf.CircularGaussianPRF`
        A circular Gaussian PRF whose FWHM is fitted.
    """
    psf_model = CircularGaussianPRF(fwhm=CIRCULAR_FWHM)
    psf_model.fwhm.fixed = False
    return psf_model


def make_model_image(psf_model, x, y, flux):
    """
    Return the noiseless image of the sources of a scene.

    Parameters
    ----------
    psf_model : `astropy.modeling.Model`
        The PSF model of the sources.

    x, y, flux : sequence of float
        The x and y positions and the fluxes of the sources.

    Returns
    -------
    model_image : 2D `~numpy.ndarray`
        The noiseless image.
    """
    yy, xx = np.mgrid[:IMAGE_SHAPE[0], :IMAGE_SHAPE[1]]
    model_image = np.zeros(IMAGE_SHAPE)
    for x_cen, y_cen, flux_val in zip(x, y, flux, strict=True):
        source = psf_model.copy()
        source.x_0 = x_cen
        source.y_0 = y_cen
        source.flux = flux_val
        model_image += source(xx, yy)
    return model_image


def count_shared_pixels(x, y):
    """
    Count the pixels in the ``fit_shape`` regions of both sources of a
    pair.

    Parameters
    ----------
    x, y : sequence of float
        The x and y positions of the two sources.

    Returns
    -------
    n_shared : int
        The number of shared pixels, which is zero for a single
        source.
    """
    if len(x) == 1:
        return 0
    x_offset = abs(np.floor(x[1] + 0.5) - np.floor(x[0] + 0.5))
    y_offset = abs(np.floor(y[1] + 0.5) - np.floor(y[0] + 0.5))
    return int(max(FIT_SHAPE[1] - x_offset, 0)
               * max(FIT_SHAPE[0] - y_offset, 0))


def drop_nonfinite(results):
    """
    Remove the realizations with a nonfinite value.

    Such a realization (e.g., a fit that returned no covariance
    matrix) would corrupt the scatter.

    Parameters
    ----------
    results : `~numpy.ndarray`
        The measurements, with one realization per element of the
        first axis.

    Returns
    -------
    results : `~numpy.ndarray`
        The realizations with only finite values.

    n_dropped : int
        The number of realizations removed.
    """
    axes = tuple(range(1, results.ndim))
    finite = np.all(np.isfinite(results), axis=axes)
    return results[finite], len(results) - np.count_nonzero(finite)


def print_table(rows, *, show_bias=False):
    """
    Print the comparison table of a scene.

    Parameters
    ----------
    rows : list of tuple
        The ``(label, mc, reported, bias, precision)`` values of each
        row. A ``bias`` of `None` leaves the bias cells empty.

    show_bias : bool, optional
        Whether to print the bias columns.
    """
    header = (f'{"quantity":>26}{"MC scatter":>12}{"reported":>12}'
              f'{"ratio":>8}{"precision":>11}')
    if show_bias:
        header += f'{"bias":>12}{"bias/err":>10}'
    print(header)
    for label, mc, reported, bias, precision in rows:
        # The covariances are much smaller than the errors
        fmt = '12.2e' if 'cov' in label else '12.5f'
        line = (f'{label:>26}{mc:{fmt}}{reported:{fmt}}'
                f'{mc / reported:8.4f}{precision:11.4f}')
        if show_bias and bias is not None:
            line += f'{bias:12.5f}{bias / reported:10.3f}'
        print(line)


def source_rows(values, prefix, param_names, *, cov_names=None, truth=None):
    """
    Return the comparison rows of one source.

    Parameters
    ----------
    values : 2D `~numpy.ndarray`
        The measurements of the source, with one realization per row.
        The columns are the fitted parameters, their reported errors,
        and then the reported covariance of the ``cov_names`` pair if
        it is given.

    prefix : str
        The label of the source.

    param_names : tuple of str
        The names of the fitted parameters.

    cov_names : tuple of str or `None`, optional
        The names of the two parameters whose covariance is compared.

    truth : sequence of float or `None`, optional
        The true values of the parameters, used to compute the bias.

    Returns
    -------
    rows : list of tuple
        The ``(label, mc, reported, bias, precision)`` values of each
        row. The precision is the Monte Carlo precision of the ratio of
        the row.
    """
    n_params = len(param_names)
    n_real = len(values)
    rows = []
    for j, name in enumerate(param_names):
        bias = None if truth is None else values[:, j].mean() - truth[j]
        rows.append((f'{prefix} {name}', values[:, j].std(ddof=1),
                     values[:, n_params + j].mean(), bias,
                     1.0 / np.sqrt(2.0 * n_real)))
    if cov_names is not None:
        first, second = (param_names.index(name) for name in cov_names)
        # The x-y label is spelled out. The others are abbreviated to
        # fit the column.
        kind = 'covariance' if cov_names == ('x', 'y') else 'cov'
        # The relative standard error of the sample covariance of two
        # Gaussian variables is the square root of (1 + rho**2) divided
        # by (rho**2 n), where rho is their correlation coefficient
        rho = np.corrcoef(values[:, first], values[:, second])[0, 1]
        rows.append((f'{prefix} {"-".join(cov_names)} {kind}',
                     np.cov(values[:, first], values[:, second])[0, 1],
                     values[:, -1].mean(), None,
                     np.sqrt((1.0 + rho**2) / (rho**2 * n_real))))
    return rows


def check_scene(label, x, y, *, psf_model=None, flux=None,
                param_names=PARAM_NAMES, cov_names=('x', 'y'),
                noise='gaussian', error_kind='true', show_bias=False,
                note=None, n_real=4000, seed=0):
    """
    Compare the reported errors of the sources of one scene with the
    scatter of the fitted values over noise realizations.

    Parameters
    ----------
    label : str
        The name of the scene.

    x, y : sequence of float
        The x and y positions of the sources. Two sources are fitted
        as one group.

    psf_model : `astropy.modeling.Model` or `None`, optional
        The PSF model of the sources. If `None`, the model of
        `make_psf_model` is used.

    flux : sequence of float or `None`, optional
        The fluxes of the sources. If `None`, the first values of
        ``FLUXES`` are used.

    param_names : tuple of str, optional
        The names of the fitted parameters, in the order of their rows
        in the parameter covariance matrix of a source.

    cov_names : tuple of str, optional
        The names of the two parameters whose covariance is compared.

    noise : {'gaussian', 'poisson'}, optional
        The noise of the images. Gaussian noise has the standard
        deviation ``NOISE_SIGMA``. Poisson noise is the Poisson noise
        of the sources for the gain ``POISSON_GAIN`` plus the same
        Gaussian noise.

    error_kind : {'true', 'data', 'none'}, optional
        The ``error`` input. For ``'true'`` it is the true standard
        deviation of each pixel. For ``'data'`` it is computed by
        `~photutils.utils.calc_total_error` from each noisy image. For
        ``'none'`` no ``error`` is given.

    show_bias : bool, optional
        Whether to print the bias columns.

    note : str or `None`, optional
        A note printed below the header of the scene, which explains
        the ratios or biases that are expected to differ from the
        ideal values.

    n_real : int, optional
        The number of noise realizations.

    seed : int, optional
        The random number generator seed.
    """
    n_sources = len(x)
    if psf_model is None:
        psf_model = make_psf_model()
    if flux is None:
        flux = FLUXES[:n_sources]
    model_image = make_model_image(psf_model, x, y, flux)
    bkg_error = np.full(IMAGE_SHAPE, NOISE_SIGMA)
    if noise == 'poisson':
        true_error = calc_total_error(model_image, bkg_error, POISSON_GAIN)
    else:
        true_error = bkg_error
    init_params = Table({'x': x, 'y': y, 'flux': flux})

    grouper = SourceGrouper(min_separation=20) if n_sources > 1 else None
    psfphot = PSFPhotometry(psf_model, FIT_SHAPE, grouper=grouper)

    # For each source, the fitted parameters, their reported errors,
    # and the reported covariance of the cov_names pair
    n_params = len(param_names)
    cov_index = tuple(param_names.index(name) for name in cov_names)
    results = np.empty((n_real, n_sources, 2 * n_params + 1))
    rng = np.random.default_rng(seed)
    for i in range(n_real):
        data = model_image + rng.normal(0.0, NOISE_SIGMA, IMAGE_SHAPE)
        if noise == 'poisson':
            electrons = rng.poisson(model_image * POISSON_GAIN)
            data += electrons / POISSON_GAIN - model_image
        if error_kind == 'true':
            error = true_error
        elif error_kind == 'data':
            error = calc_total_error(data, bkg_error, POISSON_GAIN)
        else:
            error = None
        phot = psfphot(data, error=error, init_params=init_params)
        for j, name in enumerate(param_names):
            results[i, :, j] = phot[f'{name}_fit']
            results[i, :, n_params + j] = phot[f'{name}_err']
        for k, info in enumerate(psfphot.fit_info):
            param_cov = info.get('param_cov')
            results[i, k, -1] = (np.nan if param_cov is None
                                 else param_cov[cov_index])

    # Realizations with a nonfinite value (e.g., a fit that returned no
    # covariance matrix) would corrupt the scatter, so they are
    # excluded and counted
    results, n_dropped = drop_nonfinite(results)

    print(f'\n== {label} ==')
    positions = ', '.join(f'({x_cen:g}, {y_cen:g})'
                          for x_cen, y_cen in zip(x, y, strict=True))
    print(f'Sources at {positions}, group size {phot["group_size"][0]}, '
          f'fit_shape {FIT_SHAPE}, {count_shared_pixels(x, y)} shared '
          f'fit pixels, noise sigma {NOISE_SIGMA}, {n_real} '
          f'realizations, {n_dropped} realizations with nonfinite '
          'values dropped.')
    if note is not None:
        print_guide([note])
    rows = []
    for k in range(n_sources):
        truth = (flux[k], x[k], y[k], CIRCULAR_FWHM)[:n_params]
        rows.extend(source_rows(results[:, k], f'source {k + 1}',
                                param_names, cov_names=cov_names,
                                truth=truth))
    print_table(rows, show_bias=show_bias)


def check_iterative(mode, *, n_real=1000, seed=0):
    """
    Compare the reported errors of ``IterativePSFPhotometry`` with the
    scatter of the fitted values for a blended pair.

    The source finder supplies the positions, and the faint source is
    found only in the second pass. A realization is dropped if the
    result is not one source found in the first pass and one found in
    the second.

    Parameters
    ----------
    mode : {'new', 'all'}
        The ``IterativePSFPhotometry`` mode.

    n_real : int, optional
        The number of noise realizations.

    seed : int, optional
        The random number generator seed.
    """
    x = np.array((XY_FIRST[0], XY_FIRST[0] + ITERATIVE_SEPARATION[0]))
    y = np.array((XY_FIRST[1], XY_FIRST[1] + ITERATIVE_SEPARATION[1]))
    psf_model = make_psf_model()
    model_image = make_model_image(psf_model, x, y, ITERATIVE_FLUXES)
    error = np.full(IMAGE_SHAPE, NOISE_SIGMA)
    finder = DAOStarFinder(threshold=FINDER_NSIGMA * NOISE_SIGMA, fwhm=3.0)
    psfphot = IterativePSFPhotometry(
        psf_model, FIT_SHAPE, finder, mode=mode, aperture_radius=4.0,
        grouper=SourceGrouper(min_separation=20))

    n_params = len(PARAM_NAMES)
    results = np.full((n_real, 2, 2 * n_params), np.nan)
    rng = np.random.default_rng(seed)
    for i in range(n_real):
        data = model_image + rng.normal(0.0, NOISE_SIGMA, IMAGE_SHAPE)
        phot = psfphot(data, error=error)
        if phot is None or len(phot) != 2:
            continue

        # Match the two fitted sources with the true ones
        order = np.argsort(np.hypot(phot['x_fit'] - x[0],
                                    phot['y_fit'] - y[0]))
        if tuple(phot['iter_detected'][order]) != (1, 2):
            continue
        for j, name in enumerate(PARAM_NAMES):
            results[i, :, j] = phot[f'{name}_fit'][order]
            results[i, :, n_params + j] = phot[f'{name}_err'][order]

    results, n_dropped = drop_nonfinite(results)

    print(f'\n== IterativePSFPhotometry in the {mode!r} mode ==')
    positions = ', '.join(f'({x_cen:g}, {y_cen:g})'
                          for x_cen, y_cen in zip(x, y, strict=True))
    print(f'Sources at {positions} with fluxes {ITERATIVE_FLUXES}, '
          f'fit_shape {FIT_SHAPE}, DAOStarFinder threshold '
          f'{FINDER_NSIGMA:g} sigma, noise sigma {NOISE_SIGMA}, {n_real} '
          f'realizations, {n_dropped} realizations dropped for nonfinite '
          'values or because the sources were not found in passes one '
          'and two.')
    print_guide([ITERATIVE_NOTES[mode]])
    rows = []
    for k in range(2):
        truth = (ITERATIVE_FLUXES[k], x[k], y[k])
        rows.extend(source_rows(results[:, k], f'source {k + 1}',
                                PARAM_NAMES, truth=truth))
    print_table(rows, show_bias=True)


def check_fit_helpers(*, n_real=4000, seed=0):
    """
    Compare the errors reported by ``fit_2dgaussian`` with the scatter
    of its fitted values and of the ``fit_fwhm`` values.

    Both functions start from their default flux and FWHM values.

    Parameters
    ----------
    n_real : int, optional
        The number of noise realizations.

    seed : int, optional
        The random number generator seed.
    """
    param_names = (*PARAM_NAMES, 'fwhm')
    flux = FLUXES[0]
    psf_model = CircularGaussianPRF(fwhm=CIRCULAR_FWHM)
    model_image = make_model_image(psf_model, XY_FIRST[:1], XY_FIRST[1:],
                                   (flux,))
    error = np.full(IMAGE_SHAPE, NOISE_SIGMA)

    # The fit_2dgaussian values, their reported errors, and then the
    # fit_fwhm value
    n_params = len(param_names)
    results = np.empty((n_real, 2 * n_params + 1))
    rng = np.random.default_rng(seed)
    for i in range(n_real):
        data = model_image + rng.normal(0.0, NOISE_SIGMA, IMAGE_SHAPE)
        phot = fit_2dgaussian(data, xypos=XY_FIRST, fix_fwhm=False,
                              fit_shape=FIT_SHAPE, error=error).results
        for j, name in enumerate(param_names):
            results[i, j] = phot[f'{name}_fit'][0]
            results[i, n_params + j] = phot[f'{name}_err'][0]
        results[i, -1] = fit_fwhm(data, xypos=XY_FIRST, fit_shape=FIT_SHAPE,
                                  error=error)[0]

    results, n_dropped = drop_nonfinite(results)

    print('\n== fit_2dgaussian and fit_fwhm ==')
    print(f'Source at ({XY_FIRST[0]:g}, {XY_FIRST[1]:g}) with FWHM '
          f'{CIRCULAR_FWHM:g}, fit_shape {FIT_SHAPE}, noise sigma '
          f'{NOISE_SIGMA}, {n_real} realizations, {n_dropped} realizations '
          'with nonfinite values dropped.')
    print_guide([('The fit_fwhm function returns only the fitted FWHM, '
                  'so its scatter is compared with the FWHM error that '
                  'fit_2dgaussian reports. All ratios should be close to '
                  '1.')])
    truth = (flux, *XY_FIRST, CIRCULAR_FWHM)
    rows = source_rows(results[:, :-1], 'fit_2dgaussian', param_names,
                       truth=truth)
    rows.append(('fit_fwhm fwhm', results[:, -1].std(ddof=1),
                 results[:, -2].mean(), results[:, -1].mean() - CIRCULAR_FWHM,
                 1.0 / np.sqrt(2.0 * len(results))))
    print_table(rows, show_bias=True)


def parse_separation(text):
    """
    Parse a separation given as ``dx,dy``.

    Parameters
    ----------
    text : str
        The x and y separations in pixels, separated by a comma.

    Returns
    -------
    separation : tuple of float
        The ``(dx, dy)`` separation.
    """
    values = tuple(float(value) for value in text.split(','))
    if len(values) != 2:
        msg = 'separation must be given as dx,dy'
        raise argparse.ArgumentTypeError(msg)
    return values


def main():
    """
    Run the PSFPhotometry error checks.
    """
    parser = argparse.ArgumentParser(
        description='Monte Carlo verification of the PSFPhotometry '
                    'parameter errors.')
    parser.add_argument('--separation', type=parse_separation,
                        default=(4.1, 2.9),
                        help='x and y separation of the blended pair in '
                             'pixels, as dx,dy (default: 4.1,2.9)')
    parser.add_argument('--n-real', type=int, default=4000,
                        help='number of noise realizations per scene. The '
                             'iterative scenes, which are several times '
                             'slower, use a quarter of it '
                             '(default: %(default)s)')
    parser.add_argument('--seed', type=int, default=0,
                        help='random number generator seed '
                             '(default: %(default)s)')
    parser.add_argument('--which', default='all',
                        choices=['all', 'isolated', 'disjoint', 'blended',
                                 'iterative-new', 'iterative-all',
                                 'no-error', 'poisson', 'poisson-model',
                                 'image-psf', 'free-fwhm', 'fit-helpers'],
                        help='which scene to check (default: %(default)s)')
    args = parser.parse_args()

    print_environment()
    warnings.simplefilter('ignore')
    print('\n== Reading the tables ==')
    print_guide(GUIDE)

    x0, y0 = XY_FIRST
    scenes = {
        'isolated': ('Isolated source', (x0,), (y0,)),
        'disjoint': ('Grouped pair with disjoint fit regions',
                     (x0, x0 + DISJOINT_SEPARATION[0]),
                     (y0, y0 + DISJOINT_SEPARATION[1])),
        'blended': ('Grouped pair with overlapping fit regions',
                    (x0, x0 + args.separation[0]),
                    (y0, y0 + args.separation[1])),
    }
    for name, (label, x, y) in scenes.items():
        if args.which in ('all', name):
            note = BLENDED_NOTE if name == 'blended' else None
            check_scene(label, x, y, note=note, n_real=args.n_real,
                        seed=args.seed)

    for mode in ('new', 'all'):
        if args.which in ('all', f'iterative-{mode}'):
            check_iterative(mode, n_real=max(args.n_real // 4, 1),
                            seed=args.seed)

    poisson_label = (f'Isolated source of flux {POISSON_FLUX:g} with '
                     f'Poisson noise (gain {POISSON_GAIN:g})')
    image_psf_label = ('Isolated source with an ImagePSF model '
                       f'(oversampling {IMAGE_PSF_OVERSAMPLING})')
    free_fwhm_label = ('Isolated source with a free FWHM (FWHM '
                       f'{CIRCULAR_FWHM:g})')
    poisson_keywords = {'flux': (POISSON_FLUX,), 'noise': 'poisson'}
    variants = {
        'no-error': ('Isolated source with no error input',
                     {'error_kind': 'none', 'note': NO_ERROR_NOTE}),
        'poisson': (f'{poisson_label} and the error from the data',
                    {**poisson_keywords, 'error_kind': 'data',
                     'note': POISSON_DATA_NOTE}),
        'poisson-model': (f'{poisson_label} and the error from the model',
                          poisson_keywords),
        'image-psf': (image_psf_label,
                      {'psf_model': make_image_psf_model()}),
        'free-fwhm': (free_fwhm_label,
                      {'psf_model': make_free_fwhm_model(),
                       'param_names': (*PARAM_NAMES, 'fwhm'),
                       'cov_names': ('flux', 'fwhm')}),
    }
    for name, (label, keywords) in variants.items():
        if args.which in ('all', name):
            check_scene(label, (x0,), (y0,), show_bias=True,
                        n_real=args.n_real, seed=args.seed, **keywords)

    if args.which in ('all', 'fit-helpers'):
        check_fit_helpers(n_real=args.n_real, seed=args.seed)


if __name__ == '__main__':
    main()
