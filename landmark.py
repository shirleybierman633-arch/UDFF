"""Cox models and bootstrap validation for a complete six-month landmark cohort."""

import argparse
import csv
import json
import os
import platform
import sys
from pathlib import Path

import numpy as np
import scipy
from scipy.stats import chi2, norm

import cox_core as c


COLUMNS = ("days", "pd", "homa_ir_0", "lsm_0", "bmi_0", "hba1c_0", "udff_0", "udff_6")
TERMS = COLUMNS[2:] + ("delta_udff",)
BASE = (0, 1, 2, 3)
MODELS = {
    "M1": BASE,
    "M2": BASE + (4,),
    "M3": BASE + (5,),
    "M4": BASE + (6,),
    "M5": BASE + (4, 6),
    "UDFF6_only": (5,),
}
METRICS = ("auc", "harrell_c", "brier", "calibration_intercept", "calibration_slope")
GRID = np.arange(2, 21) / 100.0
REPEATS = 1000
SEED = 274156


def read_cohort(stream):
    """Accept only the eight specified fields and never include row contents in errors."""
    rows = csv.reader(stream, strict=True)
    if tuple(next(rows, [])) != COLUMNS:
        raise ValueError("Use exactly the eight columns in the README, in the listed order.")
    values = []
    for i, row in enumerate(rows, start=2):
        if len(row) != len(COLUMNS):
            raise ValueError(f"Unexpected field count at row {i}.")
        try:
            values.append([float(v) for v in row])
        except ValueError:
            raise ValueError(f"Non-numeric or missing field at row {i}.") from None
    if not values:
        raise ValueError("The cohort is empty.")
    data = np.asarray(values, dtype=float)
    if not np.isfinite(data).all():
        raise ValueError("All fields must be finite.")
    days, pd = data[:, 0], data[:, 1]
    if not np.array_equal(np.unique(pd), [0, 1]):
        raise ValueError("PD must include both 0 and 1, with no other codes.")
    event = pd.astype(bool)
    if (days < 1).any() or (days > c.HORIZON).any() or (days != np.floor(days)).any():
        raise ValueError("Expected whole days from 1 to 365 after the landmark.")
    if (days[~event] != c.HORIZON).any():
        raise ValueError("Complete 365-day follow-up is required for every non-event.")
    if (data[:, 2:6] <= 0).any() or (data[:, 5:] > 100).any() or (data[:, 6:] < 0).any():
        raise ValueError("Check clinical units and percentage ranges.")
    matrix = np.column_stack((data[:, 2:], data[:, 7] - data[:, 6]))
    return days, event, matrix


def benefit(risk, event):
    flag = risk[:, None] >= GRID
    return (flag[event].sum(axis=0) - flag[~event].sum(axis=0) * GRID / (1 - GRID)) / len(event)


def intervals(values):
    return np.quantile(values, [0.025, 0.975], axis=0).T.tolist()


PAIRED = 100_000
REFERENCES = ("M2", "M3")


def estimate(design, time, event, samples, pairs, names):
    beta, variance, ll = c.fit_cox(design, time, event)
    risk, lp = c._forecast(design, time, event, beta, design)
    observed = c._performance(event, risk, lp, pairs)
    net = benefit(risk, event)
    train = np.zeros((len(samples), len(METRICS)))
    test = np.zeros_like(train)
    fixed = np.zeros((len(samples), 2))
    net_change = np.zeros((len(samples), len(GRID)))
    bootstrap_beta = np.empty((len(samples), len(beta)))
    oob = np.full(len(samples), np.nan)
    for j, s in enumerate(samples):
        x, t, y = design[s], time[s], event[s]
        if not y.any() or y.all():
            raise ValueError("A resample lacks one outcome class. No resamples were discarded.")
        b = c.fit_cox(x, t, y)[0]
        bootstrap_beta[j] = b
        pr, sc = c._forecast(x, t, y, b, design)
        # Evaluate the same omitted participants for every model in each refit.
        omitted = np.bincount(s, minlength=len(time)) == 0
        if event[omitted].any() and not event[omitted].all():
            oob[j] = concordance(sc[omitted], event[omitted]).mean()
        sampled_pairs = c._concordance_pairs(t, y)
        train[j] = c._performance(y, pr[s], sc[s], sampled_pairs)
        test[j] = c._performance(event, pr, sc, pairs)
        fixed[j] = c._performance(y, risk[s], lp[s], sampled_pairs)[[0, 2]]
        net_change[j] = benefit(pr[s], y) - benefit(pr, event)
    if not all(np.isfinite(a).all() for a in (observed, train, test, fixed)):
        raise ValueError("At least one performance estimate is undefined.")
    corrected = observed - np.mean(train - test, axis=0)
    coef = {}
    for name, b, se in zip(names, beta, np.sqrt(np.diag(variance))):
        margin = norm.ppf(0.975) * se
        coef[name] = {
            "beta": b, "se": se, "hr": np.exp(b),
            "hr_ci95": [np.exp(b - margin), np.exp(b + margin)],
            "p": 2 * norm.sf(abs(b / se)),
        }
    result = {
        "coefficients": coef, "log_likelihood": ll, "aic": 2 * (len(names) - ll),
        "apparent": dict(zip(METRICS, observed)),
        "corrected": dict(zip(METRICS, corrected)),
        "refitted_training_percentiles": dict(zip(METRICS, intervals(train))),
        "fixed_prediction_ci95": dict(zip(("auc", "brier"), intervals(fixed))),
        "net_benefit": net.tolist(),
        "corrected_net_benefit": (net - net_change.mean(axis=0)).tolist(),
    }
    result["coefficient_stability"] = {
        name: {"same_sign_fraction": float(np.mean(np.sign(bs) == np.sign(b))),
               "beta_percentiles": intervals(bs)}
        for name, b, bs in zip(names, beta, bootstrap_beta.T)
    }
    result["omitted_auc"] = describe(oob)
    return result, risk, lp, oob


def describe(a):
    a = a[np.isfinite(a)]
    if a.size == 0:
        return {"replicates": 0}
    return {"replicates": int(a.size), "mean": float(a.mean()),
            "median": float(np.median(a)), "percentiles": intervals(a)}


def concordance(score, event):
    score = np.round(score, 12)
    diff = score[event, None] - score[None, ~event]
    return (diff > 0) + 0.5 * (diff == 0)


def holm(rows, source, target):
    previous = 0.0
    for i, row in enumerate(sorted(rows, key=lambda v: v[source])):
        previous = min(1.0, max(previous, row[source] * (len(rows) - i)))
        row[target] = previous


def paired_differences(event, risks, scores):
    """Paired row bootstrap with fixed predictions, evaluated via frequency weights."""
    n = len(event)
    base = concordance(scores["M5"], event)
    matrices = [base - concordance(scores[k], event) for k in REFERENCES]
    loss = np.column_stack([(risks["M5"] - event)**2 - (risks[k] - event)**2
                            for k in REFERENCES])
    rng = np.random.default_rng(SEED)
    auc = np.empty((PAIRED, len(REFERENCES)))
    brier = np.empty_like(auc)
    for start in range(0, PAIRED, 1000):
        size = min(1000, PAIRED - start)
        row = slice(start, start + size)
        draws = rng.integers(0, n, (size, n))
        idx = draws + n * np.arange(size)[:, None]
        w = np.bincount(idx.ravel(), minlength=n * size).reshape(size, n).astype(float)
        cases, controls = w[:, event], w[:, ~event]
        denominator = cases.sum(1) * controls.sum(1)
        if (denominator == 0).any():
            raise ValueError("A paired resample lacks one outcome class. No draws were discarded.")
        for j, matrix in enumerate(matrices):
            auc[row, j] = ((cases @ matrix) * controls).sum(1) / denominator
        brier[row] = w @ loss / n
    return auc, brier


def compare(models, event, risks, scores, oob):
    auc, brier = paired_differences(event, risks, scores)
    comparisons = {}
    first = models["M5"]
    for i, key in enumerate(REFERENCES):
        second = models[key]
        # Baseline plus change spans baseline plus six-month UDFF, including M3.
        lr = 2 * (first["log_likelihood"] - second["log_likelihood"])
        df = len(MODELS["M5"]) - len(MODELS[key])
        diff = oob["M5"] - oob[key]
        valid = diff[np.isfinite(diff)]
        result = {
            "paired_replicates": PAIRED,
            "fixed_prediction_delta_ci95": {"auc": intervals(auc[:, i]),
                                             "brier": intervals(brier[:, i])},
            "fixed_prediction_auc_tail_probability": c._paired_fixed_p(auc[:, i]),
            "lr": lr, "df": df, "lr_p": chi2.sf(lr, df),
            "omitted_delta_auc": describe(valid),
            "omitted_positive_fraction": float((valid > 0).mean()) if valid.size else None,
        }
        for kind in ("apparent", "corrected"):
            result[kind + "_delta"] = {
                m: first[kind][m] - second[kind][m] for m in ("auc", "brier")
            }
        comparisons["M5_minus_" + key] = result
    rows = list(comparisons.values())
    holm(rows, "lr_p", "lr_p_holm")
    holm(rows, "fixed_prediction_auc_tail_probability", "auc_p_holm")
    return comparisons


def coefficient_tests(time, event, matrix, models):
    univariable = {}
    for j, term in enumerate(TERMS):
        b, v, _ = c.fit_cox(matrix[:, [j]], time, event)
        se = np.sqrt(v[0, 0])
        univariable[term] = {
            "hr": np.exp(b[0]), "hr_ci95": np.exp(b[0] + norm.ppf([.025, .975]) * se).tolist(),
            "p": 2 * norm.sf(abs(b[0] / se)),
        }
    single = list(univariable.values())
    multiple = [term for key in MODELS if key != "UDFF6_only"
                for term in models[key]["coefficients"].values()]
    holm(single, "p", "p_holm")
    holm(multiple, "p", "p_holm")
    holm(single + multiple, "p", "p_holm_joint")
    return univariable


def analyze(time, event, matrix):
    n = len(time)
    samples = np.random.default_rng(SEED).integers(0, n, (REPEATS, n))
    pairs = c._concordance_pairs(time, event)
    models, risks, scores, oob = {}, {}, {}, {}
    for name, columns in MODELS.items():
        design = matrix[:, list(columns)]
        names = [TERMS[k] for k in columns]
        models[name], risks[name], scores[name], oob[name] = estimate(
            design, time, event, samples, pairs, names
        )
    univariable = coefficient_tests(time, event, matrix, models)
    return {
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "scipy": scipy.__version__},
        "seed": SEED, "bootstrap_replicates": REPEATS,
        "n": n, "events": int(event.sum()), "thresholds": GRID.tolist(),
        "treat_all": (event.mean() - (1 - event.mean()) * GRID / (1 - GRID)).tolist(),
        "models": models, "univariable": univariable,
        "comparisons": compare(models, event, risks, scores, oob),
    }


class PrivateParser(argparse.ArgumentParser):
    """Avoid echoing paths, invalid options or private values to the terminal."""

    def error(self, message):
        self.exit(2, "Check the command arguments and private file locations. See --help.\n")


def main():
    parser = PrivateParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--data", default=os.environ.get("DATA_PATH"), metavar="DATA_PATH",
                        help="Local CSV. Defaults to the DATA_PATH environment variable.")
    parser.add_argument("--output", type=Path, required=True,
                        help="New private JSON file outside the source directory.")
    args = parser.parse_args()
    if not args.data:
        parser.error("Specify --data or DATA_PATH.")
    try:
        for path in (Path(args.data), args.output):
            if path.resolve().is_relative_to(Path(__file__).resolve().parent):
                parser.error("Keep private files outside the source directory.")
        if args.output.exists():
            sys.exit("Choose a new output file.")
        with Path(args.data).open(encoding="utf-8-sig", newline="") as source:
            cohort = read_cohort(source)
        report = json.dumps(analyze(*cohort), ensure_ascii=True, allow_nan=False, indent=2)
        with args.output.open("x", encoding="utf-8") as out:
            out.write(report + "\n")
        print("Analysis complete.")
    except (OSError, UnicodeError, csv.Error):
        sys.exit("Check the input CSV, file encoding and output location.")
    except (ValueError, RuntimeError, OverflowError, FloatingPointError, np.linalg.LinAlgError):
        sys.exit("Analysis stopped. Check input fields, follow-up and model fit.")


if __name__ == "__main__":
    main()
