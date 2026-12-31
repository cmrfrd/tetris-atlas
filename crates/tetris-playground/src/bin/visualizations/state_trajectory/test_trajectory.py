# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "scipy"]
# ///
"""Run with uv run --script test_trajectory.py. No display or recordings needed."""

import argparse
import contextlib
import io
import struct
import tempfile
import unittest
from itertools import pairwise
from pathlib import Path
from unittest.mock import patch

import numpy as np

import trajectory as t
import trajectory_playback as playback


def reference_features(board):
    """Count above each gap and across each boundary directly."""
    heights, holes, blockades = [], [], []
    vertical = horizontal = 0
    for column in board:
        stack = list(column)
        height = max((r for r, cell in enumerate(stack, 1) if cell), default=0)
        heights.append(height)
        holes.append(height - sum(map(int, stack)))
        blockades.append(
            sum(
                sum(map(int, stack[i + 1 :]))
                for i, cell in enumerate(stack)
                if not cell
            )
        )
        vertical += sum(a != b for a, b in zip([1, *stack], [*stack, 0]))
    for row in board.T:
        horizontal += sum(a != b for a, b in zip([1, *row], [*row, 1]))
    bumps = [abs(a - b) for a, b in pairwise(heights)]
    return [*heights, *holes, *bumps, *blockades, horizontal, vertical]


class TrajectoryTests(unittest.TestCase):
    def test_record_offsets_match_rust_writer(self):
        flat = bytearray(200)
        flat[0] = flat[69] = flat[199] = 1
        record = struct.pack("<200sBB4I", flat, 64, 37, 19, 2, 0x12345678, 3)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "records.bin"
            path.write_bytes(record + bytes(218))
            rows = t.read_trajectory(path)
            self.assertEqual(len(rows), 2)
            self.assertFalse(rows.flags.writeable)
            self.assertEqual(rows[0]["board"].sum(), 3)
            self.assertEqual(rows[0]["board"][3, 9], 1)
            self.assertEqual(rows[0]["board"][9, 19], 1)
            for key, expected in [
                ("piece", 64),
                ("placement", 37),
                ("height", 19),
                ("lines_cleared", 2),
                ("cumulative_lines", 0x12345678),
                ("cell_count", 3),
            ]:
                self.assertEqual(rows[0][key], expected)
                self.assertEqual(rows[1][key], 0)
            self.assertEqual(t.project(rows, 2).cumulative_lines[0], 0x12345678)

    def test_truncated_record_at_any_byte_is_an_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "partial.bin"
            for size in [0, *range(1, 218), *range(219, 436)]:
                path.write_bytes(bytes(size))
                with self.assertRaises(ValueError):
                    t.read_trajectory(path)

    def test_features_match_independent_cell_counts(self):
        boards = np.random.default_rng(17).integers(0, 2, (67, 10, 20), dtype=np.uint8)
        boards[0] = 0
        boards[1] = 1
        boards[2, :, ::2] = 0
        actual = t.extract_features(boards)
        np.testing.assert_array_equal(
            actual, [reference_features(board) for board in boards]
        )
        self.assertEqual(actual.dtype, np.float32)
        self.assertEqual(actual[0, -2:].tolist(), [40, 10])

    def test_column_values_are_normalized_across_batches(self):
        boards = np.zeros((t.FEATURE_BATCH + 1, 10, 20), dtype=np.uint8)
        boards[0, 0, 0] = boards[-1, 0, 19] = boards[-1, 1, 7] = 1
        columns = t.extract_features(boards, colvals=True)
        self.assertEqual(columns[0, 0], 2**-19)
        self.assertEqual(columns[-1].tolist(), [1, 1] + [0] * 8)
        self.assertEqual(np.count_nonzero(columns), 3)
        boards[-1, 9, 19] = 2
        for colvals in (True, False):
            with self.assertRaises(ValueError):
                t.extract_features(boards, colvals=colvals)

    def test_projection_preserves_distances_and_orientation(self):
        rows = np.zeros(40, dtype=t.RECORD)
        rows["board"][:, 0, 0] = np.arange(40) % 2
        rows["board"][:, 2, 4] = np.arange(40) % 3 == 1
        expected = t.extract_features(rows["board"], colvals=True)
        norms = np.linalg.norm(expected, axis=1)
        expected[:, :3:2] /= expected[:, :3:2].std(axis=0)
        projection = t.project(rows, 2, colvals=True)
        np.testing.assert_array_equal(projection.norms, norms)
        np.testing.assert_allclose(
            projection.coords @ projection.coords.T, expected @ expected.T, atol=2e-6
        )
        self.assertAlmostEqual(float(projection.energy_share.sum()), 1, places=6)
        for column in projection.coords.T:
            self.assertGreaterEqual(np.corrcoef(column, norms)[0, 1], 0)
        smoothed = t.project(rows, 2, colvals=True, temporal=True)
        self.assertLess(
            np.linalg.norm(np.diff(smoothed.coords, axis=0)),
            np.linalg.norm(np.diff(projection.coords, axis=0)),
        )

    def test_invalid_playback_controls_are_rejected_before_loading(self):
        for flag, value in [
            ("--speed", "-1"),
            ("--speed", "inf"),
            ("--speed", "nan"),
            ("--duration", "0"),
            ("--tail", "-1"),
        ]:
            with (
                patch("sys.argv", ["animate", flag, value]),
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit) as failure,
            ):
                playback.playback_options(argparse.ArgumentParser())
            self.assertEqual(failure.exception.code, 2)

    def test_fast_and_slow_playback_include_correct_steps_and_lines(self):
        rows = np.zeros(5, dtype=t.RECORD)
        rows["cumulative_lines"] = [0, 1, 1, 2, 4]
        rows["height"] = [1, 2, 3, 4, 6]
        projection = t.project(rows, 2)
        points = np.arange(10).reshape(5, 2)
        frames, tail = playback.timeline(5, 2, 0, 9)
        self.assertEqual((len(frames), frames[0], frames[-1], tail), (60, 0, 4, 9))
        index, point, hud = playback.sample_frame(projection, points, frames[-1])
        self.assertEqual(index, 4)
        np.testing.assert_array_equal(point, [8, 9])
        self.assertEqual(hud.split()[-1], "4")
        index, point, hud = playback.sample_frame(projection, points, 3.5)
        self.assertEqual(index, 3)
        np.testing.assert_array_equal(point, [7, 8])
        self.assertEqual(hud.split()[-1], "2")
        frames, tail = playback.timeline(5, 1, 0.5, 0)
        self.assertEqual(len(frames), 30)
        self.assertAlmostEqual(frames[15], 0.25)
        self.assertEqual(tail, 10)
        self.assertLess(playback.timeline(5, 1, 50, 0)[0][-1], 5)

    def test_degenerate_recordings(self):
        rows = np.zeros(4, dtype=t.RECORD)
        for dimensions in (2, 3):
            with self.assertRaises(ValueError):
                t.project(rows[: dimensions - 1], dimensions)
            with np.errstate(all="raise"):
                projection = t.project(rows, dimensions, colvals=True)
                self.assertFalse(projection.coords.any())
                self.assertFalse(projection.energy_share.any())
                self.assertTrue(np.isfinite(t.project(rows, dimensions).coords).all())


if __name__ == "__main__":
    unittest.main()
