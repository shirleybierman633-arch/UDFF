"""Mathematical checks with constructed inputs. No study records are required."""

import math
import unittest

import numpy as np

import pd_score as pd


class ScoreTests(unittest.TestCase):
    def test_center_and_absolute_risk(self):
        score, risk = pd.e4_from_lp(9.239363498685115)
        self.assertEqual(score, 0.5)
        self.assertAlmostEqual(risk, 0.026449884542584894, places=14)

    def test_reported_equation_and_units(self):
        # The first pair increases by two percentage points, the second declines.
        scores, risks = pd.score_e4([[1, 1, 4, 6], [1, 1, 4, 3]])
        for s, r, delta in zip(scores, risks, (2, -1)):
            lp = 0.591 + 0.054 + 4 * 0.490 + delta * 0.773
            self.assertAlmostEqual(s, 1 / (1 + math.exp(9.239363498685115 - lp)))
            self.assertAlmostEqual(r, 1 - math.exp(-2.60391640566121e-6 * math.exp(lp)))

    def test_fixed_reference(self):
        row = [1, 1, 5, 5]
        alone = pd.score_e4([row])
        together = pd.score_e4([row, [2, 2, 2, 2]])
        for a, b in zip(alone, together):
            self.assertEqual(a[0], b[0])

    def test_e4_boundaries(self):
        for value, expected in [(0.673, "lower"), (0.75, "intermediate"), (0.829, "upper")]:
            self.assertEqual(pd.band(value, pd.E4_CUTS), expected)

    def test_bad_measurements(self):
        for x in ([], [[1, 2, 3]], [[1, 1, -1, 4]], [[1, 1, 4, 101]],
                  [[np.nan, 1, 1, 1]], [[1, 0, 1, 1]]):
            with self.assertRaises(ValueError):
                pd.score_e4(x)

    def test_expanded_cutoff_order_and_ties(self):
        y = np.repeat([True, False], [30, 420])
        s = np.linspace(0.01, 0.99, len(y))
        self.assertEqual(pd.development_cuts(s, y), (s[2], s[-42]))
        s[3] = s[2]
        self.assertIsNone(pd.development_cuts(s, y))

    def test_expanded_prediction_keeps_development_reference(self):
        # Deterministic numerical fixture for the fit, independent of study data.
        rng = np.random.default_rng(4)
        x = rng.uniform(1.0, 10.0, (150, 6))
        matrix = np.column_stack((x, x[:, 5] - x[:, 4]))
        y = np.arange(len(x)) % 3 == 0
        t = np.where(y, np.arange(len(x)) + 1, 365)
        dev = t, y, matrix
        score, risk, cuts = pd.score_expanded(dev)
        a, b, new_cuts = pd.score_expanded(dev, x[10:13])
        np.testing.assert_allclose(a, score[10:13], rtol=0, atol=1e-12)
        np.testing.assert_allclose(b, risk[10:13], rtol=0, atol=1e-12)
        self.assertEqual(cuts, new_cuts)
        self.assertAlmostEqual(float(np.mean(np.log(score / (1 - score)))), 0.0)


if __name__ == "__main__":
    unittest.main()
