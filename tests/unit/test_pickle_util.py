# Copyright (C) 2026 CVAT.ai Corporation
#
# SPDX-License-Identifier: MIT

import io
import pickle  # nosec B403

import numpy as np
import pytest

from datumaro.util.pickle_util import PickleLoader

from tests.requirements import Requirements, mark_requirement


def _load(data: bytes):
    return PickleLoader.restricted_load(io.BytesIO(data))


class RestrictedUnpicklerTest:
    @mark_requirement(Requirements.DATUM_GENERAL_REQ)
    # Protocol 2 pickles of Python 3 bytes need "_codecs.encode", which is not allowed.
    # The supported datasets were pickled in Python 2, where this is not used.
    @pytest.mark.parametrize("protocol", range(3, pickle.HIGHEST_PROTOCOL + 1))
    def test_can_load_numpy_arrays(self, protocol: int):
        expected = {
            "data": np.arange(12, dtype=np.uint8).reshape((3, 4)),
            "labels": [1, 2, 3],
        }

        actual = _load(pickle.dumps(expected, protocol=protocol))

        assert actual.keys() == expected.keys()
        assert actual["labels"] == expected["labels"]
        assert actual["data"].dtype == expected["data"].dtype
        assert np.array_equal(actual["data"], expected["data"])

    @mark_requirement(Requirements.DATUM_GENERAL_REQ)
    def test_can_load_numpy1_module_names(self):
        # Pickles written with numpy 1 refer to "numpy.core" instead of "numpy._core".
        # Protocol 3 stores the names as newline-terminated text,
        # so they can be replaced without breaking the stream.
        expected = np.arange(6, dtype=np.int32)
        data = pickle.dumps(expected, protocol=3)
        assert b"numpy._core" in data

        actual = _load(data.replace(b"numpy._core", b"numpy.core"))

        assert np.array_equal(actual, expected)

    @mark_requirement(Requirements.DATUM_GENERAL_REQ)
    @pytest.mark.parametrize(
        "module, name",
        [
            ("os", "system"),
            ("builtins", "eval"),
            ("numpy", "load"),
            ("numpy._core.multiarray", "scalar"),
        ],
    )
    def test_rejects_unsafe_globals(self, module: str, name: str):
        data = b"\x80\x02c" + f"{module}\n{name}\n".encode() + b"."

        with pytest.raises(pickle.UnpicklingError, match="is forbidden"):
            _load(data)
