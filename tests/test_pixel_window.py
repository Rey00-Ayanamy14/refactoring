import unittest
from pathlib import Path
from unittest.mock import Mock, call, patch

import numpy as np

from converter1 import (
    PixelWindow,
    ProcessingConfig,
    compute_window_from_coords,
    read_array_window,
)


class PixelWindowTests(unittest.TestCase):
    def setUp(self):
        self.dataset = Mock(RasterXSize=10, RasterYSize=10)
        self.dataset.GetGeoTransform.return_value = (0, 1, 0, 10, 0, -1)
        self.enterContext(patch("builtins.print"))

    def window(self, left, right, bottom, top):
        config = ProcessingConfig(
            Path("."),
            left=left,
            right=right,
            bottom=bottom,
            top=top,
        )
        return compute_window_from_coords(self.dataset, config)

    def test_exact_extent(self):
        self.assertEqual(
            self.window(0, 10, 0, 10),
            PixelWindow(0, 0, 10, 10),
        )

    def test_internal_window(self):
        self.assertEqual(
            self.window(2, 5, 3, 7),
            PixelWindow(2, 3, 3, 4),
        )

    def test_reversed_edges_are_normalized(self):
        self.assertEqual(
            self.window(5, 2, 7, 3),
            PixelWindow(2, 3, 3, 4),
        )

    def test_window_is_clipped_to_raster(self):
        self.assertEqual(
            self.window(8, 14, 7, 12),
            PixelWindow(8, 0, 2, 3),
        )

    def test_external_window_returns_none(self):
        self.assertIsNone(self.window(12, 15, 12, 15))

    def test_touching_edge_returns_none(self):
        self.assertIsNone(self.window(10, 11, 0, 2))

    def test_subpixel_window_collapses_after_conversion(self):
        self.assertIsNone(self.window(2.1, 2.4, 5, 8))

    def test_mock_read_passes_named_offsets_and_sizes_to_gdal(self):
        band = self.dataset.GetRasterBand.return_value
        pixels = np.array([[10, 11, 12], [20, 21, 22]], dtype=np.uint16)
        band.ReadAsArray.return_value = pixels

        result = read_array_window(self.dataset, PixelWindow(2, 3, 3, 2))

        self.assertEqual(
            self.dataset.mock_calls,
            [
                call.GetRasterBand(1),
                call.GetRasterBand().ReadAsArray(2, 3, 3, 2),
            ],
        )
        np.testing.assert_array_equal(result, pixels)
        self.assertEqual(result.dtype, np.dtype("float32"))

    def test_read_preserves_legacy_tuple_input(self):
        band = self.dataset.GetRasterBand.return_value
        band.ReadAsArray.return_value = np.array([[20]], dtype=np.uint16)

        result = read_array_window(self.dataset, (2, 3, 1, 1))

        np.testing.assert_array_equal(result, [[20]])
