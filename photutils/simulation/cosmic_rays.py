# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tools for making simulated cosmic ray tracks.
"""

import numpy as np

from photutils.simulation.distributions import Uniform
from photutils.simulation.sources import _sample_values
from photutils.utils._validation import as_pair, validate_int, validate_number

__all__ = ['make_cosmic_ray_image']

# The number of samples per pixel along each track
_SAMPLES_PER_PIXEL = 10


def make_cosmic_ray_image(shape, n_cosmic_rays, *, flux=None, length=None,
                          width=0.5, mask_threshold=1.0, rng=None):
    """
    Make an image of simulated cosmic ray tracks and its mask.

    Each cosmic ray is a straight track that starts at a random position
    in the image and has a random direction. Its flux is spread evenly
    along its length and spread around it by a Gaussian with a
    standard deviation of ``width``, as for the diffusion of charge in a
    detector. Flux that falls outside of the image is lost.
    The tracks are a simple model, which does not include, e.g., the
    variation of the deposited charge along a track or the worms and
    spots of low-energy events.

    Add the image to a simulated image to test the rejection of cosmic
    rays, and compare the result with the mask.

    Parameters
    ----------
    shape : 2-tuple of int or int
        The (ny, nx) shape of the output image. If a single integer is
        provided, it is used for both dimensions.

    n_cosmic_rays : int
        The number of cosmic rays.

    flux : float, 1D array_like, distribution, or `None`, optional
        The total flux of each cosmic ray. It is a number, which is used
        for every cosmic ray, a list or 1D array with one value for each
        cosmic ray, or a distribution that the values are drawn from
        (see ``params`` in `~photutils.simulation.make_sources`). The
        values must be positive. If `None`, the values are drawn from
        ``Uniform(500, 2000)``.

    length : float, 1D array_like, distribution, or `None`, optional
        The length of each track in pixels, as a number, a list or 1D
        array with one value for each cosmic ray, or a distribution.
        The values must be positive. If `None`, the values are drawn
        from ``Uniform(5, 30)``.

    width : float, optional
        The standard deviation in pixels of the Gaussian spread of the
        flux around the track. It must be positive. Typical
        values are 0.4 to 1.0. The spread is truncated at 3 standard
        deviations.

    mask_threshold : float, optional
        The value above which a pixel is included in the mask, in the
        units of ``flux``. It must be finite and nonnegative. The value
        0 includes every pixel with any flux from a cosmic ray, which
        includes the faint wings of the Gaussian spread.

    rng : `None`, int, or `numpy.random.Generator`, optional
        The random number generator, or the seed used to create one,
        as for `~photutils.simulation.make_sources`. The x and y start
        positions are drawn first, then the directions, the lengths, and
        the fluxes.

    Returns
    -------
    image : 2D `~numpy.ndarray`
        The image of the cosmic ray tracks.

    mask : 2D `~numpy.ndarray` of bool
        The mask of the pixels whose value in ``image`` is larger than
        ``mask_threshold``.

    Raises
    ------
    TypeError
        If ``shape`` is not an integer or a pair of integers, if
        ``n_cosmic_rays`` is not an integer, if ``width`` or
        ``mask_threshold`` is not a real number, or if a value of
        ``flux`` or ``length`` is not a number, a list or array of
        numbers, or a distribution.

    ValueError
        If a ``shape`` value is smaller than 1, if ``n_cosmic_rays`` is
        negative, if ``width`` is not a finite positive number, if
        ``mask_threshold`` is not a finite nonnegative number, if a
        ``flux`` or ``length`` value is not finite and positive, or if
        an array or a distribution does not give one value for each
        cosmic ray.

    Examples
    --------
    .. plot::
        :include-source:

        import matplotlib.pyplot as plt
        from photutils.simulation import make_cosmic_ray_image

        image, mask = make_cosmic_ray_image((200, 200), 20, rng=0)

        fig, (ax1, ax2) = plt.subplots(ncols=2, figsize=(8, 4))
        ax1.imshow(image, vmax=50, origin='lower')
        ax1.set_title('Cosmic rays')
        ax2.imshow(mask, origin='lower')
        ax2.set_title('Mask')
    """
    shape = tuple(int(n) for n in as_pair('shape', shape, minimum=1))
    n_cosmic_rays = validate_int(n_cosmic_rays, 'n_cosmic_rays', minimum=0)
    width = validate_number(width, 'width')
    mask_threshold = validate_number(mask_threshold, 'mask_threshold',
                                     allow_zero=True)
    if flux is None:
        flux = Uniform(500, 2000)
    if length is None:
        length = Uniform(5, 30)

    rng = np.random.default_rng(rng)
    # Pixel edges are at half-integer coordinates
    x_start = rng.uniform(-0.5, shape[1] - 0.5, n_cosmic_rays)
    y_start = rng.uniform(-0.5, shape[0] - 0.5, n_cosmic_rays)
    angles = rng.uniform(0, 2 * np.pi, n_cosmic_rays)
    lengths = _sample_values(length, 'length', n_cosmic_rays, rng,
                             positive=True, noun='cosmic rays')
    fluxes = _sample_values(flux, 'flux', n_cosmic_rays, rng, positive=True,
                            noun='cosmic rays')

    image = np.zeros(shape)
    for track in zip(x_start, y_start, angles, lengths, fluxes, strict=True):
        _add_track(image, *track, width)

    return image, image > mask_threshold


def _add_track(image, x_start, y_start, angle, length, flux, width):
    """
    Add a cosmic ray track to an image in place.

    The track is sampled ``_SAMPLES_PER_PIXEL`` times per pixel of its
    length, with at least one sample. The flux of each sample is spread
    over the pixels within ``ceil(3 * width)`` pixels of the pixel that
    contains it, with Gaussian weights that are normalized over all of
    those pixels, so flux that falls outside of the image is lost.

    Parameters
    ----------
    image : 2D `~numpy.ndarray`
        The image, which is modified in place.

    x_start, y_start : float
        The position of the start of the track.

    angle : float
        The direction of the track in radians, counterclockwise from
        the +x axis.

    length : float
        The length of the track in pixels.

    flux : float
        The total flux of the track.

    width : float
        The standard deviation in pixels of the Gaussian spread.
    """
    n_samples = max(int(length * _SAMPLES_PER_PIXEL), 1)
    distance = np.linspace(0, length, n_samples)
    half_size = int(np.ceil(3 * width))
    offsets = np.arange(-half_size, half_size + 1)

    pixels = []
    weights = []
    for start, step in ((x_start, np.cos(angle)), (y_start, np.sin(angle))):
        pos = start + step * distance
        pix = np.floor(pos + 0.5).astype(int)[:, None] + offsets
        dist2 = ((pix - pos[:, None]) / width)**2
        # Subtracting the smallest value of each row keeps the
        # exponential from underflowing to 0 for a very narrow width.
        # It does not change the normalized weights.
        weight = np.exp(-0.5 * (dist2 - dist2.min(axis=1, keepdims=True)))
        pixels.append(pix)
        weights.append(weight / weight.sum(axis=1, keepdims=True))
    (xpix, ypix), (xweight, yweight) = pixels, weights

    # The (sample, y, x) arrays of the pixels and their flux
    ypix, xpix = np.broadcast_arrays(ypix[:, :, None], xpix[:, None, :])
    values = (flux / n_samples) * (yweight[:, :, None]
                                   * xweight[:, None, :])
    keep = ((ypix >= 0) & (ypix < image.shape[0])
            & (xpix >= 0) & (xpix < image.shape[1]))
    np.add.at(image, (ypix[keep], xpix[keep]), values[keep])
