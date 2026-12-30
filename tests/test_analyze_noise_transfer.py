"""Tests for the Table VI.4 peak-to-peak noise allowance."""

import unittest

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


if __name__ == "__main__":
    unittest.main()
