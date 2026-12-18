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


def estimate(design, time, event, samples, pairs, names):
    beta, variance, ll = c.fit_cox(design, time, event)
    risk, lp = c._forecast(design, time, event, beta, design)
    observed = c._performance(event, risk, lp, pairs)
    net = benefit(risk, event)
    train = np.zeros((len(samples), len(METRICS)))
    test = np.zeros_like(train)
    fixed = np.zeros((len(samples), 2))
    net_change = np.zeros((len(samples), len(GRID)))
    for j, s in enumerate(samples):
        x, t, y = design[s], time[s], event[s]
        if not y.any() or y.all():
            raise ValueError("A resample lacks one outcome class. No resamples were discarded.")
        b = c.fit_cox(x, t, y)[0]
        pr, sc = c._forecast(x, t, y, b, design)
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
    return result, fixed


def compare(models, fixed):
    nested = [("M5", k) for k in ("M2", "M3", "M1", "M4")]
    nested += [(k, "M1") for k in ("M2", "M3", "M4")]
    other = [("M3", "M2"), ("M4", "M2"), ("M4", "M3")]
    single = [("M5", "UDFF6_only"), ("M3", "UDFF6_only")]
    comparisons = {}
    for a, b in nested + other + single:
        first, second = models[a], models[b]
        diff = fixed[a] - fixed[b]
        result = {
            "fixed_prediction_delta_ci95": dict(zip(("auc", "brier"), intervals(diff))),
            "fixed_prediction_auc_tail_probability": c._paired_fixed_p(diff[:, 0]),
        }
        for kind in ("apparent", "corrected"):
            result[kind + "_delta"] = {
                m: first[kind][m] - second[kind][m] for m in ("auc", "brier")
            }
        if (a, b) not in other:
            # With linear terms, baseline UDFF plus change also spans six-month UDFF.
            lr = 2 * (first["log_likelihood"] - second["log_likelihood"])
            df = len(MODELS[a]) - len(MODELS[b])
            result.update(lr=lr, df=df, lr_p=chi2.sf(lr, df))
        comparisons[a + "_minus_" + b] = result
    for family in (nested, single):
        rows = [comparisons[a + "_minus_" + b] for a, b in family]
        prev = 0
        for i, row in enumerate(sorted(rows, key=lambda r: r["lr_p"])):
            prev = min(1, max(prev, row["lr_p"] * (len(rows) - i)))
            row["lr_p_holm"] = prev
    return comparisons


def analyze(time, event, matrix):
    n = len(time)
    samples = np.random.default_rng(SEED).integers(0, n, (REPEATS, n))
    pairs = c._concordance_pairs(time, event)
    models, fixed = {}, {}
    for name, columns in MODELS.items():
        design = matrix[:, list(columns)]
        names = [TERMS[k] for k in columns]
        models[name], fixed[name] = estimate(design, time, event, samples, pairs, names)
    return {
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "scipy": scipy.__version__},
        "seed": SEED, "bootstrap_replicates": REPEATS,
        "n": n, "events": int(event.sum()), "thresholds": GRID.tolist(),
        "treat_all": (event.mean() - (1 - event.mean()) * GRID / (1 - GRID)).tolist(),
        "models": models, "comparisons": compare(models, fixed),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=os.environ.get("DATA_PATH"), metavar="DATA_PATH",
                        help="Local CSV. Defaults to the DATA_PATH environment variable.")
    args = parser.parse_args()
    if not args.data:
        parser.error("Specify a local CSV with --data or set DATA_PATH.")
    try:
        with Path(args.data).open(encoding="utf-8-sig", newline="") as source:
            cohort = read_cohort(source)
        report = analyze(*cohort)
        print(json.dumps(report, ensure_ascii=True, allow_nan=False, indent=2))
    except (OSError, UnicodeError, csv.Error):
        sys.exit("Cannot read the local UTF-8 CSV. Check the file and delimiter.")
    except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as error:
        sys.exit(f"Analysis stopped: {error}")


if __name__ == "__main__":
    main()
