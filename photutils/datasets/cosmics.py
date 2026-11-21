# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Provide tools for making simulated example images for documentation
examples and tests.
"""

import numpy as np


def make_cosmic_ray_image1(*, shape=(512, 512), num_cr=15,
                           intensity_range=(500, 2000),
                           length_range=(5, 30),
                           width=0.5,
                           seed=None):
    """
    Make a 2D image containing simulated cosmic ray tracks.

    Parameters
    ----------
    shape : 2-tuple of int, optional
        The shape ``(ny, nx)`` of the output image.

    num_cr : int, optional
        The number of cosmic rays to generate.

    intensity_range : 2-tuple of float, optional
        The minimum and maximum total flux of each cosmic ray.

    length_range : 2-tuple of float, optional
        The minimum and maximum length of the tracks in pixels.

    width : float, optional
        The standard deviation of the charge diffusion in pixels. It
        must be positive. Typical values are 0.4 to 1.0.

    seed : int, optional
        A seed to initialize the `numpy.random.BitGenerator`. If `None`,
        then fresh, unpredictable entropy will be pulled from the OS.

    Returns
    -------
    result : 2D `~numpy.ndarray`
        An image containing only the cosmic rays.
    """
    if width <= 0:
        msg = 'width must be positive'
        raise ValueError(msg)

    # Initialize the modern NumPy random generator
    rng = np.random.default_rng(seed=seed)

    h, w = shape
    cr_image = np.zeros(shape)

    for _ in range(num_cr):
        # Randomize the track properties using the generator
        length = rng.uniform(*length_range)
        angle = rng.uniform(0, 2 * np.pi)
        flux = rng.uniform(*intensity_range)
        start = (rng.integers(0, h), rng.integers(0, w))

        cr_image += draw_cosmic_ray(shape, start, angle, length, flux,
                                    sigma=width)

    return cr_image


def draw_cosmic_ray(
    shape,
    start,
    angle_rad,
    length,
    total_flux,
    *,
    sigma=0.5,
    oversample=10,
):
    """
    Draw an anti-aliased cosmic ray track into a 2D image.

    Parameters
    ----------
    shape : 2-tuple of int
        The shape ``(ny, nx)`` of the output image.

    start : 2-tuple of float
        The ``(row, column)`` position of the start of the track.

    angle_rad : float
        The track angle in radians, counterclockwise from the +x axis.

    length : float
        The track length in pixels.

    total_flux : float
        The total deposited signal.

    sigma : float, optional
        The Gaussian standard deviation in pixels, which sets the track
        thickness.

    oversample : int, optional
        The number of samples per pixel along the track.

    Returns
    -------
    result : 2D `~numpy.ndarray`
        An image containing the cosmic ray track.
    """
    img = np.zeros(shape)
    h, w = shape
    r0, c0 = start

    # Direction vector
    dr = np.sin(angle_rad)
    dc = np.cos(angle_rad)

    # Subpixel samples along the track
    n = int(length * oversample)
    t = np.linspace(0, length, n, endpoint=True)

    rows = r0 + dr * t
    cols = c0 + dc * t

    # Flux per sample
    flux = total_flux / n

    # Kernel half-size (3-sigma)
    k = int(np.ceil(3 * sigma))

    for r, c in zip(rows, cols, strict=True):
        rr = int(np.floor(r))
        cc = int(np.floor(c))

        # Normalize over the full kernel so that flux falling outside
        # the image is lost instead of being added to the edge pixels.
        y, x = np.mgrid[rr - k:rr + k + 1, cc - k:cc + k + 1]
        d2 = (y - r)**2 + (x - c)**2

        weights = np.exp(-0.5 * d2 / sigma**2)
        weights /= weights.sum()

        keep = (y >= 0) & (y < h) & (x >= 0) & (x < w)
        img[y[keep], x[keep]] += flux * weights[keep]

    return img
