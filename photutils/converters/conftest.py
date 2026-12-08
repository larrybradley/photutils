# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Configuration file for the pytest test suite.
"""

from photutils.utils._optional_deps import HAS_ASDF, HAS_ASDF_ASTROPY

# The deprecated modules import the converter modules that they
# replace, which need asdf and, for the PSF converters, asdf-astropy.
# They cannot be collected without those packages.
collect_ignore = []
if not HAS_ASDF:
    collect_ignore.append('apertures.py')
if not HAS_ASDF_ASTROPY:
    collect_ignore += ['functional_models.py', 'image_models.py']
