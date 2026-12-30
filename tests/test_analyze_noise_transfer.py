"""Tests for noise transfer limits and report layout."""

import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import DEFAULT, patch

import numpy as np
from matplotlib.text import Text

import analyze_noise_transfer as report
from noise_transfer import TONES


class NoiseAllowanceTest(unittest.TestCase):
    def setUp(self):
        self.hz = np.array([hz for hz, _ in TONES])
        self.lower, self.upper, self.low_gain, self.high_gain = (
            report.vi4_limits(self.hz))

    def test_adjusted_bounds_and_gain_conversion(self):
        self.assertEqual(report.NOISE_ALLOWANCE_NS, 10)
        np.testing.assert_array_equal(self.lower[:4], [130] * 4)
        self.assertTrue(np.isnan(self.lower[4:]).all())
        np.testing.assert_array_equal(
            self.upper, [215] * 5 + [140, 90, 50, 35, 30])
        np.testing.assert_allclose(
            self.low_gain[:4], 20 * np.log10(130 / 200))
        self.assertTrue(np.isnan(self.low_gain[4:]).all())
        np.testing.assert_allclose(
            self.high_gain, 20 * np.log10(self.upper / 200))

    def test_amplitude_and_gain_agree_at_boundaries(self):
        at_limit = self.upper.astype(float)
        at_limit[:4] = self.lower[:4]
        self.assertTrue(
            report.within_vi4(at_limit, self.lower, self.upper).all())
        below = at_limit.copy()
        below[:4] -= 0.001
        above = self.upper + 0.001
        self.assertFalse(
            report.within_vi4(below, self.lower, self.upper)[:4].any())
        self.assertFalse(report.within_vi4(above, self.lower, self.upper).any())
        self.assertFalse(report.within_vi4(
            np.full(10, np.nan), self.lower, self.upper).any())

    def test_report_colors_use_adjusted_amplitudes(self):
        rows = np.zeros((10, 13))
        rows[:, 0] = self.hz
        rows[:, 3] = 100
        rows[:, 5] = [212, 200, 200, 200, 200, 100, 80, 50.001, 30, 20]
        rows[:, 6] = 20 * np.log10(rows[:, 5] / 200)
        fig = report.response_plot("test.log", rows, 80)
        table = fig.axes[2].tables[0]
        self.assertEqual(table[1, 4].get_text().get_text(), "130–215")
        self.assertEqual(table[1, 3].get_text().get_color(), report.BLUE)
        self.assertEqual(table[8, 3].get_text().get_color(), report.AMBER)
        self.assertEqual(table[8, 5].get_text().get_color(), report.AMBER)
        mask = fig.axes[1].patches[0].get_data()
        np.testing.assert_allclose(mask.values, self.high_gain)
        np.testing.assert_allclose(mask.baseline[:4], self.low_gain[:4])
        self.assertTrue((mask.edges[:-1] <= self.hz).all())
        self.assertTrue((self.hz <= mask.edges[1:]).all())
        text = " ".join(item.get_text() for item in fig.findobj(match=Text))
        self.assertNotRegex(text, r"\bN\b|(?i:allowance)")


class ReportDetailsTest(unittest.TestCase):
    def setUp(self):
        self.rows = np.zeros((len(TONES), 13))
        self.rows[:, 0] = [hz for hz, _ in TONES]
        self.rows[:, 1] = np.arange(len(TONES)) * 100 + 50
        self.rows[:, 2] = self.rows[:, 1] + 50
        self.rows[:, 3] = 100
        self.rows[:, 5] = 100
        self.rows[:, -3:] = [0, 10, 1]

    def test_offset_overview_and_details(self):
        t = np.arange(1200, dtype=float)
        logged = np.sin(t)
        overview = report.time_plot("test.log", t, logged, logged, self.rows)
        detailed = report.time_plot("test.log", t, logged, logged, self.rows,
                                    details=True)
        self.assertEqual(len(overview.axes), 1)
        self.assertEqual(len(detailed.axes), len(TONES) + 1)
        self.assertEqual(overview.axes[0].get_xlabel(),
                         "Minutes from first offset")
        np.testing.assert_array_equal(overview.axes[0].lines[0].get_ydata(),
                                      detailed.axes[0].lines[0].get_ydata())

    def test_optional_pages_preserve_csv_and_existing_phase_image(self):
        t = np.arange(4, dtype=float)
        samples = np.ones_like(t)
        csv_files = ("offsets.csv", "transfer.csv", "phase.csv")
        for details in (False, True):
            with self.subTest(details=details), \
                 tempfile.TemporaryDirectory() as d:
                path = Path(d) / "test.log"
                out = path.with_name("test_analysis")
                if not details:
                    out.mkdir()
                    (out / "phase.png").write_bytes(b"existing")
                argv = ["analyze_noise_transfer.py", str(path)]
                if details:
                    argv.append("--details")
                with patch.object(sys, "argv", argv), \
                     patch("sys.stdout", new_callable=io.StringIO), \
                     patch("sys.stderr", new_callable=io.StringIO) as stderr, \
                     patch.multiple(
                         report, read_offsets=DEFAULT, find_onset=DEFAULT,
                         analyze=DEFAULT, phase_averages=DEFAULT,
                         response_plot=DEFAULT, time_plot=DEFAULT,
                         phase_plot=DEFAULT, PdfPages=DEFAULT) as mocked:
                    mocked["read_offsets"].return_value = (t, samples, samples)
                    mocked["find_onset"].return_value = 0
                    mocked["analyze"].return_value = (
                        self.rows, samples, samples)
                    mocked["phase_averages"].return_value = (
                        np.zeros((1, 6)), self.rows[:, 5])
                    report.main()
                    self.assertIs(mocked["time_plot"].call_args.args[-1],
                                  details)
                    self.assertEqual(mocked["phase_plot"].call_count,
                                     int(details))
                    pdf = mocked["PdfPages"].return_value.__enter__.return_value
                    self.assertEqual(pdf.savefig.call_count, 2 + int(details))
                    mocked["phase_averages"].assert_called_once()
                    if not details:
                        self.assertEqual((out / "phase.png").read_bytes(),
                                         b"existing")
                        self.assertIn("phase.png", stderr.getvalue())
                        self.assertIn("not updated", stderr.getvalue())
                csv = [(out / name).read_bytes() for name in csv_files]
                if details:
                    self.assertEqual(csv, without_details)
                else:
                    without_details = csv


if __name__ == "__main__":
    unittest.main()
