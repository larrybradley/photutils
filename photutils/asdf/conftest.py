# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Configuration file for the pytest test suite.
"""

from photutils.utils._optional_deps import HAS_ASDF, HAS_ASDF_ASTROPY

collect_ignore_glob = []
if not HAS_ASDF:
    # The extension, the converter modules, and the test modules of
    # this subpackage import asdf, so the subpackage is not collected
    # without it.
    collect_ignore_glob.append('*')
elif not HAS_ASDF_ASTROPY:
    # The PSF converter modules and their tests also import
    # asdf-astropy.
    collect_ignore_glob += ['converters/functional_models.py',
                            'converters/image_models.py',
                            'converters/tests/test_psf.py']
