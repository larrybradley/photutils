# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tests for the rendering of many sources at once in make_image.

The images are compared with a reference that renders one source at a
time with the public astropy model interface, in the order of the table
rows. The pixel values must be the same to within rounding errors.
"""

import astropy.units as u
import numpy as np
import pytest
from astropy.modeling import Fittable2DModel, InputParameterError, Parameter
from astropy.modeling.models import Gaussian2D, Moffat2D
from astropy.nddata import NDData, NoOverlapError
from astropy.nddata import overlap_slices as astropy_overlap_slices
from astropy.table import MaskedColumn, QTable
from astropy.utils.exceptions import AstropyUserWarning
from numpy.testing import assert_allclose, assert_equal

from photutils.psf import (AiryDiskPRF, CircularGaussianPRF,
                           CircularGaussianPSF, GaussianPRF, GriddedPSFModel,
                           ImagePSF, MoffatPRF)
from photutils.simulation import _batch, make_image
from photutils.simulation.images import (_bbox_moves_with_source, _make_image,
                                         _model_shape_from_bbox)

SHAPE = (61, 73)


def make_image_psf(*, origin=None):
    """
    Make an ImagePSF of a circular Gaussian ePSF.
    """
    yy, xx = (np.mgrid[:61, :61] - 30) / 4
    data = CircularGaussianPRF(fwhm=3)(xx, yy)
    if origin is not None:
        data = np.pad(data, ((0, 16), (0, 0)))
    return ImagePSF(data, oversampling=4, origin=origin)


def make_gridded_psf():
    """
    Make a GriddedPSFModel, whose evaluate method takes one source.
    """
    yy, xx = (np.mgrid[:61, :61] - 30) / 4
    data = np.array([CircularGaussianPRF(fwhm=fwhm)(xx, yy)
                     for fwhm in (2.0, 4.0, 2.0, 4.0)])
    meta = {'grid_xypos': [(0, 0), (72, 0), (0, 60), (72, 60)],
            'oversampling': 4}
    return GriddedPSFModel(NDData(data, meta=meta))


class FirstSourceModel(Fittable2DModel):
    """
    A model whose evaluate method gives wrong values for more than one
    source, because it uses the parameters of only the first one.
    """

    flux = Parameter(default=1)
    x_0 = Parameter(default=0)
    y_0 = Parameter(default=0)

    @staticmethod
    def evaluate(x, y, flux, x_0, y_0):
        flux, x_0, y_0 = (np.ravel(param)[0] for param in (flux, x_0, y_0))
        return flux * np.exp(-0.5 * ((x - x_0)**2 + (y - y_0)**2))


class OneSourceModel(FirstSourceModel):
    """
    A model whose evaluate method raises an error for more than one
    source.
    """

    @staticmethod
    def evaluate(x, y, flux, x_0, y_0):
        if np.ndim(x) > 2:
            msg = 'x and y must be 1D or 2D'
            raise RuntimeError(msg)
        return FirstSourceModel.evaluate(x, y, flux, x_0, y_0)


class FlatModel(FirstSourceModel):
    """
    A model that does not depend on the position.
    """

    @staticmethod
    def evaluate(x, y, flux, x_0, y_0):  # noqa: ARG004
        return flux


class ScaledWidthModel(Fittable2DModel):
    """
    A model with a parameter that has a setter and a getter.
    """

    flux = Parameter(default=1)
    x_0 = Parameter(default=0)
    y_0 = Parameter(default=0)
    width = Parameter(default=2, getter=lambda value: value / 2,
                      setter=lambda value: value * 2)

    @staticmethod
    def evaluate(x, y, flux, x_0, y_0, width):
        return flux * np.exp(-((x - x_0)**2 + (y - y_0)**2) / width)


def assert_same_image(image, expected):
    """
    Assert that two images are the same to within rounding errors.
    """
    atol = 1.0e-13 * np.max(np.abs(expected), initial=0.0)
    assert_allclose(image, expected, rtol=0, atol=atol)


def reference_image(shape, model, sources, *, names, model_shape=None,
                    position_names=('x_0', 'y_0')):
    """
    Render the sources one at a time, in the order of the rows.

    Parameters
    ----------
    shape : 2-tuple of int
        The shape of the image.

    model : `astropy.modeling.Model`
        The source model.

    sources : `~astropy.table.Table`
        The table of sources.

    names : dict
        A dictionary that maps model parameter names to column names.

    model_shape : 2-tuple of int or `None`, optional
        The shape of the region of every source. If `None`, the
        ``'model_shape'`` column is used if there is one, and otherwise
        the bounding box of the model.

    position_names : 2-tuple of str, optional
        The names of the x and y position parameters of the model.

    Returns
    -------
    image : 2D `~numpy.ndarray`
        The image.
    """
    model = model.copy()
    image = np.zeros(shape)
    bbox_moves = None
    if model_shape is None and 'model_shape' not in sources.colnames:
        bbox_moves = _bbox_moves_with_source(model, *position_names)
    for row in sources:
        values = [row[colname] for colname in names.values()]
        if not all(np.isfinite(value) for value in values):
            continue
        for name, value in zip(names, values, strict=True):
            setattr(model, name, value)
        ypos = getattr(model, position_names[1]).value
        xpos = getattr(model, position_names[0]).value
        if model_shape is not None:
            source_shape = model_shape
        elif 'model_shape' in sources.colnames:
            source_shape = np.broadcast_to(row['model_shape'], 2)
        else:
            position = (ypos, xpos) if bbox_moves else None
            source_shape = _model_shape_from_bbox(model, position=position)
            if min(source_shape) < 1:
                continue
        try:
            slices, _ = astropy_overlap_slices(shape, tuple(source_shape),
                                               (ypos, xpos), mode='trim')
        except NoOverlapError:
            continue
        yy, xx = np.mgrid[slices]
        image[slices] += model(xx, yy)
    return image


def make_table(n_sources, *, rng=0, **columns):
    """
    Make a table of sources with random positions and fluxes, including
    sources that are partly or fully outside of the image.
    """
    rng = np.random.default_rng(rng)
    table = QTable()
    table['x'] = rng.uniform(-25, SHAPE[1] + 25, n_sources)
    table['y'] = rng.uniform(-25, SHAPE[0] + 25, n_sources)
    table['flux'] = rng.uniform(1, 100, n_sources)
    for name, (lower, upper) in columns.items():
        table[name] = rng.uniform(lower, upper, n_sources)
    return table


MODELS = [
    (CircularGaussianPRF(fwhm=3), {}),
    (CircularGaussianPRF(), {'fwhm': (2, 5)}),
    (GaussianPRF(), {'x_fwhm': (2, 5), 'y_fwhm': (2, 5), 'theta': (0, 180)}),
    (CircularGaussianPSF(fwhm=2.5), {}),
    (MoffatPRF(), {'alpha': (2, 4)}),
    (AiryDiskPRF(radius=3), {}),
    (make_image_psf(), {}),
    (make_image_psf(origin=(30, 30)), {}),
    (make_gridded_psf(), {}),
]


@pytest.mark.parametrize(('model', 'columns'), MODELS)
@pytest.mark.parametrize('model_shape', [None, (9, 13), 'column'])
def test_same_as_one_source_at_a_time(model, columns, model_shape):
    """
    Test that the image is the same as rendering one source at a time,
    for each way to set the size of the sources.
    """
    sources = make_table(80, **columns)
    names = {'x_0': 'x', 'y_0': 'y', 'flux': 'flux',
             **{name: name for name in columns}}
    kwargs = {}
    if model_shape == 'column':
        rng = np.random.default_rng(1)
        sources['model_shape'] = rng.integers(1, 20, (len(sources), 2))
    elif model_shape is not None:
        kwargs['model_shape'] = model_shape

    image = make_image(SHAPE, model, sources, **kwargs)
    expected = reference_image(SHAPE, model, sources, names=names, **kwargs)
    assert np.count_nonzero(expected) > 0.3 * expected.size
    assert_same_image(image, expected)


@pytest.mark.parametrize('max_pixels', [1, 50, 2000])
def test_small_batches(monkeypatch, max_pixels):
    """
    Test that the image does not depend on how the sources are divided
    into batches.
    """
    monkeypatch.setattr(_batch, 'MAX_BATCH_PIXELS', max_pixels)
    model = CircularGaussianPRF(fwhm=3)
    sources = make_table(60)
    sources['model_shape'] = [5, 9, 13] * 20
    image = make_image(SHAPE, model, sources)
    names = {'x_0': 'x', 'y_0': 'y', 'flux': 'flux'}
    assert_same_image(image,
                      reference_image(SHAPE, model, sources, names=names))


@pytest.mark.parametrize('model', [Gaussian2D(x_stddev=2, y_stddev=3,
                                              theta=0.4),
                                   Moffat2D(gamma=2, alpha=3)])
def test_astropy_models(model):
    sources = make_table(40)
    sources.rename_column('flux', 'amplitude')
    xy_names = ('x_mean', 'y_mean') if 'x_mean' in model.param_names else (
        'x_0', 'y_0')
    names = {xy_names[0]: 'x', xy_names[1]: 'y', 'amplitude': 'amplitude'}
    image = make_image(SHAPE, model, sources, model_shape=11)
    expected = reference_image(SHAPE, model, sources, names=names,
                               model_shape=(11, 11), position_names=xy_names)
    assert_same_image(image, expected)


@pytest.mark.parametrize('model_cls', [FirstSourceModel, OneSourceModel,
                                       FlatModel, ScaledWidthModel])
def test_models_that_cannot_be_batched(model_cls):
    """
    Test models whose evaluate method cannot be called for many sources
    at once, or gives other values if it is.
    """
    model = model_cls()
    sources = make_table(30)
    names = {'x_0': 'x', 'y_0': 'y', 'flux': 'flux'}
    if model_cls is ScaledWidthModel:
        sources['width'] = np.linspace(2, 6, len(sources))
        names['width'] = 'width'
    image = make_image(SHAPE, model, sources, model_shape=9)
    expected = reference_image(SHAPE, model, sources, names=names,
                               model_shape=(9, 9))
    assert np.count_nonzero(expected) > 0
    assert_same_image(image, expected)


def test_skipped_rows():
    """
    Test rows with nonfinite or masked parameters and integer columns.
    """
    model = CircularGaussianPRF(fwhm=3)
    sources = QTable()
    sources['x'] = MaskedColumn([10, 20, 30, 40, 50],
                                mask=[False, True, False, False, False])
    sources['y'] = [10.0, 20.0, np.nan, 30.0, 40.0]
    sources['flux'] = [5, 6, 7, np.inf, 9]
    image = make_image(SHAPE, model, sources, model_shape=11)
    names = {'x_0': 'x', 'y_0': 'y', 'flux': 'flux'}
    expected = reference_image(SHAPE, model, sources[[0, 4]], names=names,
                               model_shape=(11, 11))
    assert_same_image(image, expected)
    assert expected[10, 10] > 0
    assert expected[40, 50] > 0


def test_invalid_bounding_boxes():
    """
    Test that sources with invalid bounding boxes are skipped with a
    warning that gives their rows.
    """
    model = CircularGaussianPRF()
    sources = make_table(6)
    sources['fwhm'] = [3.0, 0.0, 2.0, 0.0, 4.0, 2.5]
    match = r'Skipped the sources in table rows \[1, 3\] \(2 in total\)'
    with pytest.warns(AstropyUserWarning, match=match):
        image = make_image(SHAPE, model, sources)
    names = {'x_0': 'x', 'y_0': 'y', 'flux': 'flux', 'fwhm': 'fwhm'}
    expected = reference_image(SHAPE, model, sources[[0, 2, 4, 5]],
                               names=names)
    assert_same_image(image, expected)


@pytest.mark.parametrize('unit', [None, u.Jy])
def test_local_bkg(unit):
    """
    Test the local backgrounds, which use the regions of the sources.
    """
    model = CircularGaussianPRF(fwhm=3)
    sources = make_table(20)
    local_bkg = np.linspace(1, 3, len(sources))
    local_bkg[3] = np.nan
    if unit is not None:
        sources['flux'] <<= unit
        local_bkg <<= unit
    image0 = make_image(SHAPE, model, sources, model_shape=9)
    image = _make_image(SHAPE, model, sources, model_shape=9,
                        local_bkg=local_bkg)

    bkg_sum = np.zeros(SHAPE)
    n_sources = np.zeros(SHAPE)
    for row, bkg in zip(sources, u.Quantity(local_bkg).value, strict=True):
        if not np.isfinite(bkg):
            continue
        try:
            slices, _ = astropy_overlap_slices(SHAPE, (9, 9),
                                               (row['y'], row['x']),
                                               mode='trim')
        except NoOverlapError:
            continue
        bkg_sum[slices] += bkg
        n_sources[slices] += 1
    expected = bkg_sum / np.maximum(n_sources, 1)
    assert_same_image(u.Quantity(image - image0).value, expected)


def test_column_types():
    """
    Test integer columns, which are converted to floats, and bool
    columns, which astropy models do not accept.
    """
    model = CircularGaussianPRF(fwhm=3)
    sources = QTable({'x': [10, 30, 50], 'y': [20, 30, 40],
                      'flux': [1.0, 0.0, 1.0]})
    expected = make_image(SHAPE, model, sources[[0, 2]], model_shape=9)
    assert_equal(make_image(SHAPE, model, sources, model_shape=9), expected)
    sources['flux'] = [1, 0, 1]
    assert_equal(make_image(SHAPE, model, sources, model_shape=9), expected)
    assert expected[20, 10] > 0

    sources['flux'] = [True, False, True]
    match = "Don't know how to convert parameter"
    with pytest.raises(InputParameterError, match=match):
        make_image(SHAPE, model, sources, model_shape=9)


@pytest.mark.parametrize('progress_bar', [False, True])
def test_units_one_source_at_a_time(progress_bar):
    """
    Test that sources with units, which are rendered one at a time, give
    the same image as sources without units, including the rows that
    are skipped.
    """
    if progress_bar:
        pytest.importorskip('tqdm')
    model = CircularGaussianPRF()
    sources = make_table(12)
    sources['fwhm'] = [3.0, 0.0, 2.0] * 4
    sources['flux'][5] = np.nan
    match = r'Skipped the sources in table rows \[1, 4, 7, 10\]'
    with pytest.warns(AstropyUserWarning, match=match):
        expected = make_image(SHAPE, model, sources)
    sources['flux'] <<= u.Jy
    with pytest.warns(AstropyUserWarning, match=match):
        image = make_image(SHAPE, model, sources, progress_bar=progress_bar)
    assert image.unit == u.Jy
    assert_same_image(image.value, expected)
    assert np.count_nonzero(expected) > 0

    # A shape for each source
    sources['fwhm'] = 3.0
    sources['model_shape'] = [5, 7, 9] * 4
    image = make_image(SHAPE, model, sources, progress_bar=progress_bar)
    sources['flux'] = sources['flux'].value
    assert_same_image(image.value, make_image(SHAPE, model, sources))


def test_no_sources():
    model = CircularGaussianPRF(fwhm=3)
    sources = make_table(5)
    assert_equal(make_image(SHAPE, model, sources[:0], model_shape=9), 0)
    sources['x'] = 1.0e300
    assert_equal(make_image(SHAPE, model, sources, model_shape=9), 0)
    sources['x'] = np.nan
    assert_equal(make_image(SHAPE, model, sources, model_shape=9), 0)


def test_input_model_and_table_unchanged():
    model = CircularGaussianPRF(fwhm=3)
    parameters = model.parameters.copy()
    sources = make_table(10)
    expected = sources.copy()
    make_image(SHAPE, model, sources, model_shape=9)
    assert_equal(model.parameters, parameters)
    for name in sources.colnames:
        assert_equal(sources[name], expected[name])


def test_progress_bar():
    pytest.importorskip('tqdm')
    model = CircularGaussianPRF(fwhm=3)
    sources = make_table(30)
    sources['flux'][4] = np.nan
    image = make_image(SHAPE, model, sources, model_shape=9,
                       progress_bar=True)
    assert_equal(image, make_image(SHAPE, model, sources, model_shape=9))


@pytest.mark.parametrize('model', [FirstSourceModel(), OneSourceModel()])
def test_evaluated_one_source_at_a_time(monkeypatch, model):
    """
    Test that a model that fails for many sources at once is not called
    in that way again in the same call.
    """
    calls = []
    evaluate = type(model).evaluate

    def counting_evaluate(x, y, *params):
        calls.append(np.ndim(x))
        return evaluate(x, y, *params)

    model.evaluate = counting_evaluate
    sources = make_table(40)
    sources['model_shape'] = [5, 7] * 20
    make_image(SHAPE, model, sources)
    assert calls.count(3) == 1

    # The same is true if the sources are divided into several batches
    calls.clear()
    monkeypatch.setattr(_batch, 'MAX_BATCH_PIXELS', 200)
    make_image(SHAPE, model, sources)
    assert calls.count(3) == 1
