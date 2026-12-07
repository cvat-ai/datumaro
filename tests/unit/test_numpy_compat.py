# Copyright (C) 2026 CVAT.ai Corporation
#
# SPDX-License-Identifier: MIT

import numpy as np

from tests.requirements import Requirements, mark_requirement


class NumpyCompatibilityTest:
    @mark_requirement(Requirements.DATUM_GENERAL_REQ)
    def test_unique_values_are_sorted(self):
        # numpy 2.3.0 changes unique() so that the result sorting is optional (enabled by default):
        # https://numpy.org/devdocs/release/2.3.0-notes.html#performance-improvements-to-np-unique
        #
        # A lot of places that call unique() actually rely on the sorted results. Changing the order
        # can result in either incorrect results or correct, but with different order, changing the
        # observed behavior.
        # This test ensures a new numpy version still produces the same sorted results.

        direct_array = np.arange(0, 10, 1)
        inverse_array = np.arange(9, -1, -1)

        direct_unique = np.unique(direct_array)
        inverse_unique = np.unique(inverse_array)
        sorted_unique = sorted(direct_unique)

        assert np.array_equal(direct_unique, inverse_unique)
        assert np.array_equal(direct_unique, sorted_unique)
