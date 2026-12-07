# Copyright (C) 2022 Intel Corporation
#
# SPDX-License-Identifier: MIT

import pickle  # nosec B403

import numpy

try:
    # numpy >= 2
    from numpy._core import multiarray as _np_multiarray
    from numpy._core import numeric as _np_numeric
except ImportError:
    # numpy < 2
    from numpy.core import multiarray as _np_multiarray
    from numpy.core import numeric as _np_numeric

# Pickled data can refer to both the numpy 1 and numpy 2 module names
_SAFE_NUMPY_MODULES = {
    "numpy": numpy,
    "numpy.core.multiarray": _np_multiarray,
    "numpy._core.multiarray": _np_multiarray,
    # Used for arrays pickled with protocol 5
    "numpy.core.numeric": _np_numeric,
    "numpy._core.numeric": _np_numeric,
}


class RestrictedUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        np_module = _SAFE_NUMPY_MODULES.get(module)
        if np_module is not None and name in PickleLoader.safe_numpy:
            obj = getattr(np_module, name, None)
            if obj is not None:
                return obj

        raise pickle.UnpicklingError("Global '%s.%s' is forbidden" % (module, name))


class PickleLoader:
    safe_numpy = {
        "dtype",
        "ndarray",
        "_reconstruct",
        "_frombuffer",
    }

    def restricted_load(s):
        return RestrictedUnpickler(s, encoding="latin1").load()
