import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import Mock, call, patch

import numpy as np

import converter1 as converter


class ArchiveProcessingTests(unittest.TestCase):
    def setUp(self):
        self.archive_path = Path("tile_20250501.zip")
        self.config = converter.ProcessingConfig(
            Path("."),
            band_patterns=["*B04.jp2", "*B08.jp2"],
            index_pairs=[converter.IndexBandPair(0, 1)],
        )
        self.red = Mock(RasterXSize=10, RasterYSize=10)
        self.nir = Mock(RasterXSize=10, RasterYSize=10)
        grid = (0, 1, 0, 10, 0, -1)
        self.red.GetGeoTransform.return_value = grid
        self.nir.GetGeoTransform.return_value = grid
        self.window = converter.PixelWindow(1, 2, 3, 4)

        self.list_paths = self.patch_converter(
            "list_jp2_paths_in_zip",
            return_value={0: "red.jp2", 1: "nir.jp2"},
        )
        self.open_band = self.patch_converter(
            "open_band_from_zip",
            side_effect=[self.red, self.nir],
        )
        self.warp = self.patch_converter(
            "warp_to_target",
            side_effect=[self.red, self.nir],
        )
        self.crop = self.patch_converter(
            "compute_window_from_coords",
            return_value=self.window,
        )
        self.read = self.patch_converter(
            "read_array_window",
            side_effect=[
                np.array([[10]], dtype=np.float32),
                np.array([[30]], dtype=np.float32),
            ],
        )
        self.enterContext(patch("builtins.print"))

    def patch_converter(self, name, **options):
        return self.enterContext(patch.object(converter, name, **options))

    def test_reads_both_bands_with_the_same_window(self):
        results = converter.process_one_archive(self.archive_path, self.config)

        expected = converter.ArchiveResult(
            datetime(2025, 5, 1),
            self.archive_path.name,
            "(*B04.jp2 -> *B08.jp2)",
            0.5,
        )
        self.assertEqual(results, [expected])
        self.list_paths.assert_called_once_with(
            self.archive_path,
            self.config.band_patterns,
        )
        self.assertEqual(
            self.open_band.call_args_list,
            [
                call(self.archive_path, "red.jp2"),
                call(self.archive_path, "nir.jp2"),
            ],
        )
        self.assertEqual(
            self.warp.call_args_list,
            [call(self.red, self.config), call(self.nir, self.config)],
        )
        self.crop.assert_called_once_with(self.red, self.config)
        self.assertEqual(
            self.read.call_args_list,
            [call(self.red, self.window), call(self.nir, self.window)],
        )

    def test_missing_band_produces_no_results(self):
        self.list_paths.return_value = {0: "red.jp2"}

        self.assertEqual(
            converter.process_one_archive(self.archive_path, self.config),
            [],
        )

    def test_invalid_archive_produces_no_results(self):
        self.list_paths.side_effect = OSError("unreadable")

        self.assertEqual(
            converter.process_one_archive(self.archive_path, self.config),
            [],
        )

    def test_warp_error_produces_no_results(self):
        self.warp.side_effect = RuntimeError("warp failed")

        self.assertEqual(
            converter.process_one_archive(self.archive_path, self.config),
            [],
        )

    def test_mismatched_sizes_produce_no_results(self):
        self.nir.RasterXSize = 12

        self.assertEqual(
            converter.process_one_archive(self.archive_path, self.config),
            [],
        )

    def test_mismatched_transform_produces_no_results(self):
        self.nir.GetGeoTransform.return_value = (1, 1, 0, 10, 0, -1)

        self.assertEqual(
            converter.process_one_archive(self.archive_path, self.config),
            [],
        )

    def test_no_intersection_produces_no_results(self):
        self.crop.return_value = None

        self.assertEqual(
            converter.process_one_archive(self.archive_path, self.config),
            [],
        )

    def test_zero_denominator_skips_the_index(self):
        self.read.side_effect = [np.zeros((1, 1)), np.zeros((1, 1))]

        self.assertEqual(
            converter.process_one_archive(self.archive_path, self.config),
            [],
        )

    def test_legacy_reversed_tuple_keeps_subtraction_order(self):
        self.config.index_pairs = [(1, 0)]

        results = converter.process_one_archive(self.archive_path, self.config)

        self.assertEqual(
            [(result.index_name, result.mean_value) for result in results],
            [("(*B08.jp2 -> *B04.jp2)", -0.5)],
        )
