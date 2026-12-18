# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Private tools for rendering many sources at once at the pixel centers.

The ``evaluate`` method of a model is called once for a batch of
sources, with the pixel coordinates and the parameters of all of them
as arrays that broadcast against each other. This avoids the overhead
of calling the model for each source. The x and y coordinates are
input as separate one-dimensional axes, so a model that is a product
of a function of x and a function of y evaluates each function only
along one axis.

Not every model can be evaluated in this way. The first batch is
therefore compared with the values from calling the model for one
source at a time, which is also used for all of the sources if they
differ or if the ``evaluate`` method raises an error.

The values of a batch can differ from those of one source at a time by
rounding errors, e.g., for a model that sums over integration nodes,
because NumPy adds the elements of arrays with other shapes in another
order.
"""

import numpy as np
from astropy.modeling import CompoundModel

from photutils.utils._misc import split_masked_array

__all__ = []

# The maximum number of pixels in the regions of the sources of a batch,
# which limits the memory used by the batch
MAX_BATCH_PIXELS = 1_000_000


def get_batch_values(model, sources, column_map):
    """
    Get the parameter values of the sources as arrays, if the sources
    can be rendered in batches.

    Parameters
    ----------
    model : `astropy.modeling.Model`
        The source model.

    sources : `~astropy.table.Table`
        The table of sources.

    column_map : dict
        A dictionary that maps the names of the model parameters that
        are set by the table to column names.

    Returns
    -------
    values : dict or `None`
        A dictionary that maps the parameter names in ``column_map`` to
        float arrays with one value for each source. It is `None` if
        the model or a column is not supported, i.e., for a compound
        model or a set of models, for model parameters that have units,
        are arrays, or have a setter, getter, or validator, and for
        columns that have more than one dimension or are not integers
        or floats. A column with units gives its units to the model
        parameter, so it is not supported either.

    valid : 1D bool `~numpy.ndarray` or `None`
        Whether each source has only finite values that are not masked.
    """
    if isinstance(model, CompoundModel) or len(model) != 1:
        return None, None
    for name in model.param_names:
        param = getattr(model, name)
        if (param.unit is not None or param.shape != ()
                or any(getattr(param, attr, None) is not None
                       for attr in ('_setter', '_getter', '_validator'))):
            return None, None

    values = {}
    valid = np.ones(len(sources), dtype=bool)
    for name, colname in column_map.items():
        data, mask = split_masked_array(sources[colname], None)
        data = np.asarray(data)
        if data.ndim != 1 or data.dtype.kind not in 'fiu':
            return None, None
        data = data.astype(float)
        valid &= np.isfinite(data)
        if mask is not None:
            valid &= ~mask
        values[name] = data
    return values, valid


class BatchRenderer:
    """
    Class to add sources to an image in batches.

    Parameters
    ----------
    model : `astropy.modeling.Model`
        The source model, which is changed. All of its parameters are
        scalars without units.

    values : dict
        A dictionary that maps the names of the model parameters that
        are set for each source to float arrays with one value for each
        source.

    xy_names : 2-tuple of str
        The names of the (x, y) position parameters of ``model``.
    """

    def __init__(self, model, values, xy_names):
        self.model = model
        self.values = values
        self.xy_names = xy_names
        # Whether the model can be evaluated for many sources at once,
        # and whether that was checked
        self.use_batches = True
        self.checked = False

    def _evaluate_source(self, row, slices):
        """
        Evaluate the model of one source by calling the model.

        Parameters
        ----------
        row : int
            The row of the source.

        slices : tuple of 2 slice
            The (y, x) slices of the pixels to evaluate.

        Returns
        -------
        cutout : 2D `~numpy.ndarray`
            The model values.
        """
        for name, values in self.values.items():
            setattr(self.model, name, values[row])
        yy, xx = np.mgrid[slices]
        return self.model(xx, yy)

    def _evaluate_batch(self, rows, ymin, xmin, shape):
        """
        Evaluate the model of many sources with regions of the same
        shape.

        Parameters
        ----------
        rows : 1D int `~numpy.ndarray`
            The rows of the sources.

        ymin, xmin : 1D int `~numpy.ndarray`
            The lower pixel indices of the region of each source.

        shape : 2-tuple of int
            The (ny, nx) shape of the regions.

        Returns
        -------
        cutouts : 3D `~numpy.ndarray` or `None`
            The model values of each source over its whole region, or
            `None` if the model cannot be evaluated for many sources at
            once.
        """
        yy = (ymin[:, None, None] + np.arange(shape[0])[:, None]).astype(float)
        xx = (xmin[:, None, None] + np.arange(shape[1])).astype(float)
        params = []
        for name in self.model.param_names:
            if name in self.values:
                params.append(self.values[name][rows, None, None])
            else:
                params.append(getattr(self.model, name).value)

        # Any error means that the evaluate method does not accept the
        # inputs of many sources. It is then called for one source at a
        # time, which raises the error if the model itself is invalid.
        try:
            cutouts = self.model.evaluate(xx, yy, *params)
            cutouts = np.broadcast_to(cutouts, (len(rows), *shape))
        except Exception:
            return None

        if not self.checked:
            self.checked = True
            for index in {0, len(rows) - 1}:
                slices = tuple(slice(start[index], start[index] + size)
                               for start, size in zip((ymin, xmin), shape,
                                                      strict=True))
                expected = self._evaluate_source(rows[index], slices)
                # Rounding errors are allowed
                atol = 1.0e-12 * np.max(np.abs(expected), initial=0.0)
                if not np.allclose(cutouts[index], expected, rtol=1.0e-9,
                                   atol=atol, equal_nan=True):
                    return None
        return cutouts

    def add_sources(self, image, rows, shapes, *, add_local_bkg=None,
                    progress_bar=None):
        """
        Add sources to an image.

        The sources are added in the order of ``rows``, so that the
        image does not depend on how they are divided into batches.

        Parameters
        ----------
        image : 2D `~numpy.ndarray`
            The image, which is changed.

        rows : 1D int `~numpy.ndarray`
            The rows of the sources to add, in increasing order.

        shapes : 2D int `~numpy.ndarray`
            The (ny, nx) shape of the region of each source in ``rows``.

        add_local_bkg : callable or `None`, optional
            A function that is called with the row and the (y, x) image
            slices of each source that overlaps the image.

        progress_bar : `tqdm.tqdm` or `None`, optional
            A progress bar that is updated with the number of sources
            added.
        """
        ypos, xpos = (self.values[name][rows] for name in self.xy_names[::-1])
        # The lower pixel indices of the regions, kept as floats until
        # the sources that do not overlap the image are removed
        ymin = np.ceil(ypos - shapes[:, 0] / 2.0)
        xmin = np.ceil(xpos - shapes[:, 1] / 2.0)
        overlap = ((ymin + shapes[:, 0] > 0) & (ymin < image.shape[0])
                   & (xmin + shapes[:, 1] > 0) & (xmin < image.shape[1]))
        rows = rows[overlap]
        if len(rows) == 0:
            return
        shapes = shapes[overlap]
        ymin = ymin[overlap].astype(int)
        xmin = xmin[overlap].astype(int)

        # Divide the sources into batches of consecutive rows
        n_pixels = np.cumsum(shapes[:, 0] * shapes[:, 1])
        batch_ids = (n_pixels - 1) // MAX_BATCH_PIXELS
        starts = np.flatnonzero(np.diff(batch_ids, prepend=-1))
        for start, stop in zip(starts, [*starts[1:], len(rows)],
                               strict=True):
            batch = slice(start, stop)
            self._add_batch(image, rows[batch], shapes[batch], ymin[batch],
                            xmin[batch], add_local_bkg)
            if progress_bar is not None:
                progress_bar.update(stop - start)

    def _add_batch(self, image, rows, shapes, ymin, xmin, add_local_bkg):
        """
        Add one batch of sources to an image.

        Parameters
        ----------
        image : 2D `~numpy.ndarray`
            The image, which is changed.

        rows : 1D int `~numpy.ndarray`
            The rows of the sources.

        shapes : 2D int `~numpy.ndarray`
            The (ny, nx) shape of the region of each source.

        ymin, xmin : 1D int `~numpy.ndarray`
            The lower pixel indices of the region of each source.

        add_local_bkg : callable or `None`
            A function that is called with the row and the (y, x) image
            slices of each source.
        """
        # The model values of each source over its whole region, or
        # None if the source is evaluated on its own
        cutouts = [None] * len(rows)
        if self.use_batches:
            unique_shapes, group_ids = np.unique(shapes, axis=0,
                                                 return_inverse=True)
            group_ids = group_ids.ravel()
            for group_id, shape in enumerate(unique_shapes):
                group = np.flatnonzero(group_ids == group_id)
                values = self._evaluate_batch(rows[group], ymin[group],
                                              xmin[group], tuple(shape))
                if values is None:
                    self.use_batches = False
                    break
                for index, cutout in zip(group, values, strict=True):
                    cutouts[index] = cutout

        ny, nx = image.shape
        for index, row in enumerate(rows):
            y0 = ymin[index]
            x0 = xmin[index]
            slices = (slice(max(y0, 0), min(y0 + shapes[index, 0], ny)),
                      slice(max(x0, 0), min(x0 + shapes[index, 1], nx)))
            cutout = cutouts[index]
            if cutout is None:
                image[slices] += self._evaluate_source(row, slices)
            else:
                image[slices] += cutout[slices[0].start - y0:
                                        slices[0].stop - y0,
                                        slices[1].start - x0:
                                        slices[1].stop - x0]
            if add_local_bkg is not None:
                add_local_bkg(row, slices)
