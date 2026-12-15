# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tools for detecting sources in an image.
"""

from photutils.segmentation.clean import get_spurious_labels
from photutils.segmentation.deblend import (_validate_deblend_kwargs,
                                            deblend_sources)
from photutils.segmentation.detect import detect_sources
from photutils.utils._deprecation import (deprecated_getattr,
                                          deprecated_positional_kwargs,
                                          deprecated_renamed_argument)
from photutils.utils._misc import split_masked_array
from photutils.utils._repr import make_repr, make_str
from photutils.utils._validation import (as_pair, validate_bool,
                                         validate_choice, validate_number)

__all__ = ['SourceFinder']

# Remove in 4.0
_FINDER_DEPRECATED_ATTRIBUTES = {
    'npixels': 'n_pixels',
    'nlevels': 'n_levels',
    'nproc': 'n_processes',
}


class SourceFinder:
    """
    Class to detect sources, including deblending and cleaning, in an
    image using segmentation.

    This is a convenience class that combines the functionality
    of `~photutils.segmentation.detect_sources`,
    `~photutils.segmentation.deblend_sources`, and
    `~photutils.segmentation.get_spurious_labels`.

    Sources are deblended using a combination of
    multithresholding and `watershed segmentation
    <https://en.wikipedia.org/wiki/Watershed_(image_processing)>`_. In
    order to deblend sources, they must be separated enough that there
    is a saddle point between them.

    Parameters
    ----------
    n_pixels : int or array_like of 2 int
        The minimum number of connected pixels, each greater than a
        specified threshold, that an object must have to be detected. If
        ``n_pixels`` is an integer, then the value will be used for both
        source detection and deblending (which internally uses source
        detection at multiple thresholds). If ``n_pixels`` contains two
        values, then the first value will be used for source detection
        and the second value used for source deblending. ``n_pixels``
        values must be positive integers.

    connectivity : {4, 8}, optional
        The type of pixel connectivity used in determining how pixels
        are grouped into a detected source. The options are 4 or
        8 (default). 4-connected pixels touch along their edges.
        8-connected pixels touch along their edges or corners.

    deblend : bool, optional
        Whether to deblend overlapping sources.

    n_levels : int, optional
        The number of multithresholding levels to use for deblending.
        Each source will be rethresholded at ``n_levels`` levels spaced
        between its minimum and maximum values (noninclusive). The
        ``mode`` keyword determines how the levels are spaced. This
        keyword is ignored unless ``deblend=True``.

    contrast : float, optional
        The fraction of the total source flux that a local peak must
        have (at any one of the multithresholds) to be deblended
        as a separate object. ``contrast`` must be between 0 and 1,
        inclusive. If ``contrast=0`` then every local peak will be made
        a separate object (maximum deblending). If ``contrast=1`` then
        no deblending will occur. The default is 0.001, which will
        deblend sources with a 7.5 magnitude difference. This keyword is
        ignored unless ``deblend=True``.

    contrast_method : {`None`, 'basin', 'saddle'}, optional
        The flux used by the contrast criterion. For ``'basin'``, the
        fraction is the total flux in the source's watershed basin.
        For ``'saddle'``, the fraction is the flux the source holds
        above the saddle level where it separates from its neighbors.
        If `None` (default), the ``'basin'`` method is currently used.
        The default may change to ``'saddle'`` in version 4.0. See
        :func:`~photutils.segmentation.deblend_sources` for details.
        This keyword is ignored unless ``deblend=True``.

    mode : {'exponential', 'linear', 'sinh'}, optional
        The mode used in defining the spacing between the
        multithresholding levels (see the ``n_levels`` keyword)
        during deblending. The ``'exponential'`` and ``'sinh'`` modes
        have more threshold levels near the source minimum and fewer
        near the source maximum. The ``'linear'`` mode evenly spaces
        the threshold levels between the source minimum and maximum.
        The ``'exponential'`` and ``'sinh'`` modes differ in that
        the ``'exponential'`` levels are dependent on the source
        maximum/minimum ratio (smaller ratios are more linear and
        larger ratios are more exponential), while the ``'sinh'`` levels
        are not. Unlike the ``'exponential'`` mode, the ``'sinh'``
        and ``'linear'`` modes are well defined for sources with
        nonpositive minimum data values. For such sources, the
        ``'exponential'`` mode will be changed to ``'sinh'``. This
        keyword is ignored unless ``deblend=True``.

    relabel : bool, optional
        If `True` (default), then the segmentation image will be
        relabeled after deblending and cleaning such that the labels
        are in consecutive order starting from 1. This keyword is
        ignored unless ``deblend=True`` or ``clean=True``.

    n_threads : int, optional
        The number of threads to use to deblend the sources. The
        default is 1 (no multithreading). When ``n_threads`` > 1,
        the sources are divided into chunks and processed
        concurrently, producing results identical to the
        single-threaded computation. This keyword is ignored unless
        ``deblend=True``.

    clean : bool, optional
        Whether to merge spurious detections in the wings of brighter
        sources into the sources that absorb them, using the
        `SourceExtractor`_ CLEAN test implemented by
        :func:`~photutils.segmentation.get_spurious_labels`. Cleaning
        runs after deblending, so deblended children are eligible.
        The detection image passed when calling the finder serves as
        both the unfiltered and the convolved image of the test, and
        the detection ``n_pixels`` sets the comparison level. The
        default is `False`.

    clean_param : float, optional
        The exponent of the cleaning wing model, i.e., the
        `SourceExtractor`_ ``CLEAN_PARAM`` parameter. Larger values
        make the wings fall off more slowly and absorb more neighbors.
        Must be positive. SourceExtractor restricts it to the range
        0.1 to 10, outside of which the test either absorbs nothing or
        absorbs every fainter neighbor within the cleaning zone. This
        keyword is ignored unless ``clean=True`` and
        ``wing_model='moffat'``.

    wing_model : {'moffat', 'measured'}, optional
        The cleaning wing model. ``'moffat'`` (default) is the
        analytic SourceExtractor model, a prior tuned for stellar
        profiles. ``'measured'`` uses the brighter source's own light
        measured in an elliptical annulus at the fainter source's
        distance, which follows galaxy profiles. See
        :func:`~photutils.segmentation.get_spurious_labels` for the
        details and caveats. This keyword is ignored unless
        ``clean=True``.

    nproc : int, optional
        This keyword is deprecated and has no effect. It was the name of
        the ``n_processes`` keyword before version 3.0.

        .. deprecated:: 3.0
            The ``nproc`` keyword is deprecated and will be removed in
            version 4.0.

    n_processes : int, optional
        This keyword is deprecated and has no effect. Multiprocessing
        no longer provides any benefit for source deblending. Use the
        ``n_threads`` keyword instead.

        .. deprecated:: 3.1
            The ``n_processes`` keyword is deprecated and will be
            removed in version 4.0.

    progress_bar : bool, optional
        This keyword is deprecated and has no effect. Deblending no
        longer displays a progress bar.

        .. deprecated:: 3.1
            The ``progress_bar`` keyword is deprecated and will be
            removed in version 4.0.

    See Also
    --------
    :func:`photutils.segmentation.detect_sources`
    :func:`photutils.segmentation.deblend_sources`
    :func:`photutils.segmentation.get_spurious_labels`

    Notes
    -----
    With ``clean=True``, the finder passes its single detection
    image to :func:`~photutils.segmentation.get_spurious_labels`
    as both the unfiltered ``data`` and the ``convolved_data``.
    The test's centroids, moments, fluxes, and comparison levels
    come from the convolved image in either case, so this affects
    only the area correction of the wing model, which uses the
    unfiltered peak and pixel counts and is capped at 1 for
    Gaussian-like sources. To give the test the unfiltered image as
    well, as `SourceExtractor`_ does when a filter is used, run the
    detection, deblending, and cleaning steps explicitly (see the
    second example).

    Examples
    --------
    .. plot::
        :include-source:

        import matplotlib.pyplot as plt
        from astropy.convolution import convolve
        from astropy.visualization import simple_norm
        from photutils.background import Background2D, MedianBackground
        from photutils.psf import CircularGaussianPRF
        from photutils.simulation import make_galaxy_image, make_gaussian_noise
        from photutils.segmentation import SourceFinder, make_2dgaussian_kernel

        # Make a simulated image
        psf_model = CircularGaussianPRF(fwhm=2.5)
        data, _ = make_galaxy_image((300, 500), psf_model, 100, rng=0)
        data += 5.0 + make_gaussian_noise(data.shape, sigma=2.0, rng=1)

        # Estimate the background using Background2D and subtract it
        bkg_estimator = MedianBackground()
        bkg = Background2D(data, (50, 50), filter_size=(3, 3),
                           bkg_estimator=bkg_estimator)
        data -= bkg.background  # subtract the background

        # Convolve the data
        kernel = make_2dgaussian_kernel(3.0, size=5)
        convolved_data = convolve(data, kernel)

        # Detect the sources
        threshold = 1.5 * bkg.background_rms  # per-pixel detection threshold
        finder = SourceFinder(n_pixels=10)
        segment_map = finder(convolved_data, threshold)

        # Plot the image and the segmentation image
        fig, (ax1, ax2) = plt.subplots(nrows=2, figsize=(8, 10))
        norm = simple_norm(data, 'sqrt', percent=99.5)
        ax1.imshow(data, norm=norm, origin='lower')
        segment_map.imshow(ax=ax2)
        fig.tight_layout()

    The finder with ``clean=True`` is equivalent to running the
    steps explicitly with the detection image alone. To clean with
    both the unfiltered and the convolved image, run the steps
    yourself. Here a faint blob in the wing of a bright star is
    merged into the star's segment:

    >>> import numpy as np
    >>> from astropy.convolution import convolve
    >>> from astropy.modeling.models import Gaussian2D
    >>> from photutils.segmentation import (deblend_sources,
    ...                                     detect_sources,
    ...                                     get_spurious_labels,
    ...                                     make_2dgaussian_kernel)
    >>> yy, xx = np.mgrid[0:100, 0:60]
    >>> data = (Gaussian2D(1000, 30, 70, 3.5, 3.5)(xx, yy)
    ...         + Gaussian2D(7, 30, 52, 2.5, 2.5)(xx, yy))
    >>> kernel = make_2dgaussian_kernel(3.0, size=5)
    >>> convolved_data = convolve(data, kernel)
    >>> segment_map = detect_sources(convolved_data, 5.0, n_pixels=4)
    >>> segment_map = deblend_sources(convolved_data, segment_map,
    ...                               n_pixels=4)
    >>> segment_map.n_labels
    2
    >>> spurious = get_spurious_labels(data, segment_map, 5.0, n_pixels=4,
    ...                                convolved_data=convolved_data)
    >>> segment_map.reassign_labels(spurious['label'],
    ...                             spurious['absorbed_by'])
    >>> segment_map.n_labels
    1
    """

    _repr_params = ('n_pixels', 'deblend', 'connectivity', 'n_levels',
                    'contrast', 'contrast_method', 'mode', 'relabel',
                    'n_threads', 'clean', 'clean_param', 'wing_model',
                    'n_processes', 'progress_bar')

    @deprecated_renamed_argument('npixels', 'n_pixels', '3.0', until='4.0')
    @deprecated_renamed_argument('nlevels', 'n_levels', '3.0', until='4.0')
    @deprecated_renamed_argument('nproc', None, '3.0', until='4.0')
    @deprecated_renamed_argument('n_processes', None, '3.1', until='4.0')
    @deprecated_renamed_argument('progress_bar', None, '3.1', until='4.0')
    def __init__(self, n_pixels, *, connectivity=8, deblend=True, n_levels=32,
                 contrast=0.001, contrast_method=None,
                 mode='exponential', relabel=True,
                 n_threads=1, clean=False, clean_param=1.0,
                 wing_model='moffat',
                 nproc=1,  # noqa: ARG002
                 n_processes=1, progress_bar=True):
        self.n_pixels = as_pair('n_pixels', n_pixels, minimum=1)
        deblend = validate_bool(deblend, 'deblend')
        relabel = validate_bool(relabel, 'relabel')
        clean = validate_bool(clean, 'clean')
        _validate_deblend_kwargs(n_levels=n_levels, contrast=contrast,
                                 contrast_method=contrast_method,
                                 mode=mode, connectivity=connectivity,
                                 n_threads=n_threads)
        validate_number(clean_param, 'clean_param')
        validate_choice(wing_model, 'wing_model', ('moffat', 'measured'))
        self.deblend = deblend
        self.connectivity = connectivity
        self.n_levels = n_levels
        self.contrast = contrast
        self.contrast_method = contrast_method
        self.mode = mode
        self.relabel = relabel
        self.n_threads = n_threads
        self.clean = clean
        self.clean_param = clean_param
        self.wing_model = wing_model
        self.n_processes = n_processes
        self.progress_bar = progress_bar

    def __repr__(self):
        return make_repr(self, self._repr_params)

    def __str__(self):
        return make_str(self, self._repr_params)

    # Remove in 4.0
    def __getattr__(self, name):
        return deprecated_getattr(self, name,
                                  _FINDER_DEPRECATED_ATTRIBUTES,
                                  since='3.0', until='4.0')

    @deprecated_positional_kwargs(since='3.0', until='4.0')
    def __call__(self, data, threshold, mask=None):
        """
        Detect sources, including deblending and cleaning, in an image
        using segmentation.

        Parameters
        ----------
        data : 2D `~numpy.ndarray`, `~numpy.ma.MaskedArray`, or \
                `~astropy.utils.masked.Masked`
            The 2D array from which to detect sources. Typically, this
            array should be an image that has been convolved with a
            smoothing kernel. If ``data`` is a `~numpy.ma.MaskedArray`
            or an `~astropy.utils.masked.Masked` array, its mask is
            combined with the input ``mask``. If ``clean=True``, the same
            array is used for both the unfiltered and the convolved image
            of the cleaning test.

        threshold : 2D `~numpy.ndarray` or float
            The data value or pixel-wise data values (as an array) to be
            used as the per-pixel detection threshold. If ``data`` is
            a `~astropy.units.Quantity` array, then ``threshold`` must
            have the same units as ``data``. A 2D ``threshold`` array must
            have the same shape as ``data``. A warning is emitted if the
            threshold is negative (or, for an array, has any negative
            values), because pixels with zero or negative values can then
            be included in the detected sources.

        mask : 2D bool `~numpy.ndarray`, optional
            A boolean mask with the same shape as ``data``, where a
            `True` value indicates the corresponding element of ``data``
            is masked. Masked pixels will not be included in any source
            and are ignored when cleaning.

        Returns
        -------
        segment_image : `~photutils.segmentation.SegmentationImage` or `None`
            A 2D segmentation image, with the same shape as the input data,
            where sources are marked by different positive integer values. A
            value of zero is reserved for the background. If no sources are
            found then `None` is returned.

        Warns
        -----
        NoDetectionsWarning
            If no sources are found.

        AstropyUserWarning
            If ``threshold`` is negative or, for an array, has any
            negative values.

        DeblendWarning
            If ``deblend=True`` and the deblending mode for one or more
            sources was changed from ``mode`` to "sinh" due to
            nonpositive minimum data values or to "linear" due to too
            many potential deblended sources.
        """
        data, mask = split_masked_array(data, mask)
        segment_img = detect_sources(data, threshold, self.n_pixels[0],
                                     mask=mask, connectivity=self.connectivity)
        if segment_img is None:
            return None

        if self.deblend:
            segment_img = deblend_sources(data, segment_img, self.n_pixels[1],
                                          n_levels=self.n_levels,
                                          contrast=self.contrast,
                                          contrast_method=(
                                              self.contrast_method),
                                          mode=self.mode,
                                          connectivity=self.connectivity,
                                          relabel=self.relabel,
                                          n_threads=self.n_threads)

        if self.clean:
            segment_img = self._clean(data, segment_img, threshold,
                                      mask=mask)

        return segment_img

    def _clean(self, data, segment_img, threshold, *, mask=None):
        """
        Merge the spurious segments into the sources that absorb them.

        Parameters
        ----------
        data : 2D `~numpy.ndarray`
            The detection image.

        segment_img : `~photutils.segmentation.SegmentationImage`
            The segmentation image, modified in place.

        threshold : 2D `~numpy.ndarray` or float
            The detection threshold.

        mask : 2D bool `~numpy.ndarray`, optional
            The detection mask. Masked pixels are ignored.

        Returns
        -------
        segment_img : `~photutils.segmentation.SegmentationImage`
            The cleaned segmentation image.
        """
        spurious = get_spurious_labels(data, segment_img, threshold,
                                       self.n_pixels[0], mask=mask,
                                       clean_param=self.clean_param,
                                       wing_model=self.wing_model)
        if len(spurious) == 0:
            return segment_img

        # Every absorber is a surviving source, so the merge is one
        # direct reassignment of each spurious label to its absorber.
        segment_img.reassign_labels(spurious['label'],
                                    spurious['absorbed_by'],
                                    relabel=self.relabel)
        return segment_img
