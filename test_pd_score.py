"""Offline checks using constructed numbers only. Run with python -B -m unittest."""

import io
import json
import math
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np

import landmark
import pd_score as pd


# Arbitrary constants for algebraic tests, independent of any fitted model.
TOY = {
    "model": "M5",
    "coefficients": dict(zip(("homa_ir_0", "lsm_0", "bmi_0", "hba1c_0", "udff_0", "delta_udff"),
                             (1, -1, 0.5, -0.25, 0.125, 2))),
    "center": 2,
    "hazard_at_center_365": 0.25,
    "cutoffs": {"lower": 0.25, "upper": 0.75},
}


def read_fixture(text):
    with patch.object(Path, "open", return_value=io.StringIO(text)):
        return pd.read_parameters(Path("unused"))


class ScoreTests(unittest.TestCase):
    def setUp(self):
        self.params = read_fixture(json.dumps(TOY))

    def test_parameter_validation(self):
        for text in ("{}", "{", '{"model": 0, "model": 1}',
                     json.dumps(dict(TOY, hazard_at_center_365=-1)),
                     json.dumps(dict(TOY, coefficients={})),
                     json.dumps(dict(TOY, center=float("nan"))),
                     json.dumps(dict(TOY, cutoffs={"lower": 0.9, "upper": 0.1}))):
            with self.assertRaises(ValueError):
                read_fixture(text)

    def test_fixed_equation_and_change_direction(self):
        rows = np.arange(1, 13, dtype=float).reshape(2, 6)
        rows[1, 4:] = rows[1, 4:][::-1]
        scores, risks, cuts = pd.score_fixed(rows, self.params)
        for i, (a, b, c, d, baseline, month6) in enumerate(rows):
            z = a - b + c / 2 - d / 4 + baseline / 8 + 2 * (month6 - baseline) - 2
            self.assertEqual(scores[i], round(1 / (1 + math.exp(-z)), 12))
            self.assertAlmostEqual(risks[i], -math.expm1(-0.25 * math.exp(z)), 14)
        self.assertEqual(cuts, (0.25, 0.75))

    def test_fixed_center(self):
        row = np.ones((1, 6))
        beta, center, hazard, _ = self.params
        row[0, 0] = (center - sum(beta[1:5])) / beta[0]
        score, risk, _ = pd.score_fixed(row, self.params)
        self.assertEqual(score[0], 0.5)
        self.assertAlmostEqual(risk[0], -math.expm1(-hazard), 14)

    def test_frozen_scoring_does_not_fit_or_recenter(self):
        rows = np.arange(1, 19, dtype=float).reshape(3, 6)
        with patch.object(pd.cox_core, "fit_cox", side_effect=AssertionError):
            single = pd.score_fixed(rows[:1], self.params)
            full = pd.score_fixed(rows, self.params)
        for a, b in zip(single[:2], full[:2]):
            self.assertEqual(a[0], b[0])
        self.assertEqual(single[2], full[2])

    def test_inclusive_cutoffs(self):
        low, high = self.params[3]
        for value, expected in ((low, "lower"), (low + 1e-12, "intermediate"),
                                (high - 1e-12, "intermediate"), (high, "upper")):
            self.assertEqual(pd.band(value, self.params[3]), expected)

    def test_invalid_input(self):
        for rows in ([], np.ones((1, 4)), np.ones((1, 7))):
            with self.assertRaises(ValueError):
                pd.score_fixed(rows, self.params)
        for i, value in ((0, np.nan), (1, 0), (2, np.inf), (3, 101), (4, -1), (5, 101)):
            rows = np.ones((1, 6))
            rows[0, i] = value
            with self.assertRaises(ValueError):
                pd.score_fixed(rows, self.params)

    def test_no_extra_columns_and_header_only_templates(self):
        folder = Path(__file__).resolve().parent
        for name, fields in (("predictors.csv", pd.EXPANDED_FIELDS), ("schema.csv", landmark.COLUMNS)):
            self.assertEqual((folder / name).read_text("utf-8").splitlines(), [",".join(fields)])
        for fields in (pd.EXPANDED_FIELDS[:4], ("extra",) + pd.EXPANDED_FIELDS):
            with patch.object(Path, "open", return_value=io.StringIO(",".join(fields))):
                with self.assertRaises(ValueError):
                    pd.read_predictors(Path("unused"), pd.EXPANDED_FIELDS)

    def test_mode_mismatch_and_private_outputs(self):
        for args in (["--model", "e4", "--development", "unused"],
                     ["--model", "expanded", "--data", "unused"],
                     ["--data", "unused", "--parameters", "unused", "--output", str(Path(__file__).resolve())]):
            with patch("sys.argv", ["pd_score.py", *args]), redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    pd.main()
            self.assertEqual(error.exception.code, 2)

    def test_private_values_never_appear_in_cli_output(self):
        parent = Path(__file__).resolve().parent.parent
        args = ["pd_score.py", "--model", "e4", "--data", str(parent / "inputs.csv"),
                "--parameters", str(parent / "settings.json")]
        for params in (json.dumps(TOY), "malformed-private-content"):
            out, err = io.StringIO(), io.StringIO()
            with patch("sys.argv", args), redirect_stdout(out), redirect_stderr(err), \
                    patch.object(pd, "read_predictors", return_value=np.ones((1, 6))), \
                    patch.object(Path, "open", return_value=io.StringIO(params)):
                if params.startswith("{"):
                    pd.main()
                    self.assertEqual(out.getvalue().strip(), "Scoring complete. No file saved.")
                else:
                    with self.assertRaises(SystemExit) as caught:
                        pd.main()
                    self.assertNotIn(params, str(caught.exception))
                    self.assertNotIn(str(parent), str(caught.exception))
                    self.assertEqual(out.getvalue(), "")
                self.assertEqual(err.getvalue(), "")

    def test_refit_cutoff_order_and_ties(self):
        y = np.repeat([True, False], [20, 50])
        s = np.linspace(0.01, 0.99, len(y))
        self.assertEqual(pd.development_cuts(s, y), (s[1], s[-5]))
        s[2] = s[1]
        self.assertIsNone(pd.development_cuts(s, y))

    def test_refit_keeps_development_center_and_cutoffs(self):
        rng = np.random.default_rng(4)
        x = rng.uniform(1, 10, (150, 6))
        matrix = np.column_stack((x, x[:, 5] - x[:, 4]))
        y = np.arange(len(x)) % 3 == 0
        t = np.where(y, np.arange(len(x)) + 1, 365)
        development = t, y, matrix
        scores, risks, cuts = pd.score_expanded(development)
        s, p, other_cuts = pd.score_expanded(development, x[:4])
        np.testing.assert_allclose(s, scores[:4], rtol=0, atol=1e-12)
        np.testing.assert_allclose(p, risks[:4], rtol=0, atol=1e-12)
        self.assertEqual(cuts, other_cuts)


if __name__ == "__main__":
    unittest.main()
