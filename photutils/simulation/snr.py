# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tools for calculating the signal-to-noise ratio of simulated sources.
"""

import astropy.units as u
import numpy as np
from astropy.utils.masked import Masked

from photutils.simulation.images import _SourceRenderer
from photutils.utils._validation import validate_array, validate_plain_array

__all__ = ['optimal_snr']


def optimal_snr(model, sources, error, *, psf_model=None, oversample=None,
                n_nodes=None, model_shape=None, x_name=None, y_name=None,
                column_map=None):
    r"""
    Calculate the optimal (matched-filter) signal-to-noise ratio of
    simulated sources.

    For each source, the signal-to-noise ratio (S/N) is

    .. math::

        \mathrm{S/N} = \sqrt{\sum_i \frac{s_i^2}{\sigma_i^2}}

    where :math:`s_i` is the flux of the source in pixel :math:`i`,
    :math:`\sigma_i` is the error of that pixel, and the sum is over
    the pixels of the source that are in the image. This is the S/N
    of the flux measured with a filter matched to the source, so it is
    the highest S/N that any linear estimator of the flux can reach if
    the errors of the pixels are independent. The S/N of an aperture
    or of a fit is lower if the aperture or the fit model does not
    match the source. The S/N depends only on the source and the
    noise, not on a detection algorithm, so it is a good quantity to
    measure the completeness of source detection against (see
    `~photutils.simulation.completeness`).

    Each source is rendered alone, exactly as `make_image` renders it
    with the same keywords, so input the same keywords as for the
    image. Each S/N is that of the source alone, even if sources
    overlap.

    The errors of the pixels are assumed to be independent. For noise
    that is correlated, as in a resampled image, the result is too high
    (see `~photutils.simulation.noise_correlation_factor`).

    Parameters
    ----------
    model : 2D `astropy.modeling.Model`
        The model of the sources (see `make_image`).

    sources : `~astropy.table.Table`
        A table of the model parameters of each source (see
        `make_image`).

    error : 2D `~numpy.ndarray` or `~astropy.units.Quantity`
        The 1-sigma error of each pixel of the image. It sets the shape
        of the image. If the model output has units (e.g., because the
        flux column of ``sources`` has units), ``error`` must have units
        that can be converted to them. Otherwise, ``error`` must not
        have units. It cannot be a masked array. Pixels whose error is
        not finite or not positive are left out of the sum, so set the
        error of pixels to exclude to NaN.

    psf_model : 2D `astropy.modeling.Model` or `None`, optional
        The PSF model that the sources are convolved with (see
        `make_image`).

    oversample : int or `None`, optional
        The number of samples of ``model`` along each axis of each pixel
        (see `make_image`).

    n_nodes : int or `None`, optional
        The number of Gauss-Legendre nodes along each axis of each
        sample cell (see `make_image`).

    model_shape : 2-tuple of int, int, or `None`, optional
        The shape around the center of each source where ``model`` is
        evaluated (see `make_image`).

    x_name : str or `None`, optional
        The name of the ``model`` parameter of the x position (see
        `make_image`).

    y_name : str or `None`, optional
        The name of the ``model`` parameter of the y position (see
        `make_image`).

    column_map : dict-like or `None`, optional
        A dictionary that maps model parameter names to the column names
        of ``sources`` (see `make_image`).

    Returns
    -------
    snr : 1D `~numpy.ndarray`
        The S/N of each source, in the order of the rows of
        ``sources``. The S/N is NaN for a row that has a nonfinite
        model parameter or that is skipped by `make_image`, for a
        source that does not reach the image, and for a source with no
        pixel in the image with a finite, positive error.

    Raises
    ------
    TypeError
        If ``error`` is a masked array or does not contain real numbers,
        or if any other input has an invalid type (see `make_image`).

    ValueError
        If ``error`` is not a 2D array, if ``error`` does not have units
        and the model output has units, or the reverse, if the units
        of ``error`` cannot be converted to those of the model output,
        or if any other input has an invalid value (see `make_image`).

    Warns
    -----
    `~astropy.utils.exceptions.AstropyUserWarning`
        If any sources are skipped because their bounding boxes do not
        have a positive size (see `make_image`).

    See Also
    --------
    make_image, completeness, noise_correlation_factor

    Examples
    --------
    >>> import numpy as np
    >>> from astropy.table import QTable
    >>> from photutils.psf import CircularGaussianPRF
    >>> from photutils.simulation import optimal_snr
    >>> sources = QTable({'x': [20.3, 40.7], 'y': [25.8, 12.2],
    ...                   'flux': [100.0, 400.0]})
    >>> error = np.full((50, 60), 2.0)
    >>> snr = optimal_snr(CircularGaussianPRF(fwhm=3.0), sources, error)
    >>> print(np.round(snr, 2))
    [10.8  43.18]
    """
    if isinstance(error, (np.ma.MaskedArray, Masked)):
        msg = ('error must not be a masked array. Set the error of the '
               'pixels to exclude to NaN instead.')
        raise TypeError(msg)
    error_unit = getattr(error, 'unit', None)
    if error_unit is not None:
        error_values = np.asarray(error.value, dtype=float)
    else:
        error_values = validate_plain_array(error, 'error')
    error_values = validate_array(error_values.astype(float), 'error')
    shape = error_values.shape

    renderer = _SourceRenderer(shape, model, sources, psf_model=psf_model,
                               oversample=oversample, n_nodes=n_nodes,
                               model_shape=model_shape, x_name=x_name,
                               y_name=y_name, column_map=column_map)

    unit = renderer.unit
    if unit is None and error_unit is not None:
        msg = 'error must not have units because the model output has no units'
        raise ValueError(msg)
    if unit is not None:
        if error_unit is None:
            msg = 'error must have units because the model output has units'
            raise ValueError(msg)
        try:
            error_values = error.to_value(unit)
        except u.UnitConversionError as exc:
            msg = ('error units must be convertible to the model output '
                   f'units, {unit}')
            raise ValueError(msg) from exc

    # Pixels with an error that is not finite and positive are excluded
    with np.errstate(invalid='ignore'):
        good = np.isfinite(error_values) & (error_values > 0)

    snr = np.full(len(sources), np.nan)
    for i, slices, cutout in renderer.render():
        cutout = np.asarray(getattr(cutout, 'value', cutout))
        use = good[slices]
        signal = cutout[use]
        if signal.size > 0:
            snr[i] = np.sqrt(np.sum((signal / error_values[slices][use])**2))

    return snr
