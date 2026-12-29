"""Tests for tolerance report time alignment and nominal input."""

import datetime as dt
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import analyze_noise_tolerance as report


class NoiseToleranceReportTest(unittest.TestCase):
    def test_class_timezone_and_midnight(self):
        start = report.utc_start("2026-12-30T05:00:00Z")
        offset = report.utc_offset("-05:00")
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "class.log"
            path.write_text(
                "23:59:59.950000 6\n00:00:00.050000 6\n"
                "00:00:00.175000 7\n")
            times, values = report.read_classes(path, start, offset)
            np.testing.assert_allclose(times, [-0.05, 0.05, 0.175])
            np.testing.assert_array_equal(values, [6, 6, 7])
            active, classes, gap, changes = report.class_summary(times, values)
            np.testing.assert_allclose(active, [0.05, 0.175])
            np.testing.assert_array_equal(classes, [6, 7])
            np.testing.assert_array_equal(changes, [2])
            self.assertAlmostEqual(gap, report.TOTAL - 0.175)

            path.write_text("00:00:01.0 6\n00:00:00.0 6\n")
            with self.assertRaisesRegex(ValueError, "backwards"):
                report.read_classes(path, start, offset)
            path.write_text("00:00:00.0 256\n")
            with self.assertRaisesRegex(ValueError, "Invalid clock class"):
                report.read_classes(path, start, offset)

    def test_nominal_input_uses_schedule(self):
        time = np.array([-1, 0, 1 / (4 * report.STEPS[0][0]),
                         report.EDGES[1], report.TOTAL])
        wave = report.nominal_input(time)
        np.testing.assert_allclose(wave, [0, 0, report.STEPS[0][1], 0, 0],
                                   atol=1e-9)
        self.assertAlmostEqual(
            report.nominal_input(np.array([1]))[0],
            report.STEPS[0][1] * np.sin(2 * np.pi * report.STEPS[0][0]))

    def test_class_changes_and_incomplete_coverage(self):
        times = np.array([-1.0, 0.1, 5.0, 5.125, 100.0])
        values = np.array([6, 6, 7, 7, 6])
        active, classes, gap, changes = report.class_summary(times, values)
        np.testing.assert_array_equal(changes, [2, 4])
        np.testing.assert_array_equal(classes, [6, 7, 7, 6])
        self.assertAlmostEqual(active[0], 0.1)
        self.assertAlmostEqual(gap, report.TOTAL - 100)

    def test_inferred_onset_with_missing_samples(self):
        steps = ((0.02, 100, 200), (0.05, 80, 120), (0.125, 60, 80))
        edges = np.cumsum([0] + [s[2] for s in steps])
        onset = 13.625
        rng = np.random.default_rng(82732)
        t = np.arange(430 * 16) / 16
        t = t[rng.random(len(t)) > 0.02]
        with patch.object(report, "STEPS", steps), \
             patch.object(report, "EDGES", edges), \
             patch.object(report, "TOTAL", 400):
            y = report.nominal_input(t - onset)
            y += rng.normal(0, 0.1, len(y))
            self.assertLess(abs(report.find_monitor_onset(t, y) - onset), 0.25)
            with self.assertRaisesRegex(ValueError, "Cannot infer"):
                report.find_monitor_onset(t, np.zeros_like(t))

    def test_start_requires_timezone(self):
        with self.assertRaises(report.argparse.ArgumentTypeError):
            report.utc_start("2026-12-29T08:34:24")
        self.assertEqual(report.utc_start("2026-12-29T03:34:24-05:00"),
                         dt.datetime(2026, 12, 29, 8, 34, 24,
                                     tzinfo=dt.timezone.utc))

    def test_timeline_shares_time_bounds(self):
        start = report.utc_start("2026-12-29T08:34:24Z")
        t = np.arange(-130, report.TOTAL + 10, 16, dtype=float)
        data = np.sin(t)
        ct = np.array([-100.0, 0.0, 1.0, report.TOTAL + 1.0])
        classes = np.full(len(ct), 6)
        fig = report.timeline("test.log", start, t, data, data, ct, classes,
                              80, 123456, True, dt.timezone.utc)
        bounds = [axis.get_xlim() for axis in fig.axes]
        self.assertEqual(bounds[0], bounds[1])
        self.assertEqual(bounds[1], bounds[2])
        self.assertIn("Grandmaster", fig.axes[2].get_title(loc="left"))


if __name__ == "__main__":
    unittest.main()
