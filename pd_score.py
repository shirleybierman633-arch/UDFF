"""Offline PD scoring at the six-month landmark. Research use only."""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import expit


E4_FIELDS = ("homa_ir_0", "lsm_0", "udff_0", "udff_6")
EXPANDED_FIELDS = ("homa_ir_0", "lsm_0", "bmi_0", "hba1c_0", "udff_0", "udff_6")
E4_CENTER = 9.239363498685115
E4_H0 = 2.60391640566121e-6  # Breslow cumulative hazard at 12 months, LP = 0.
E4_CUTS = (0.673, 0.829)


def e4_from_lp(lp):
    """Supplementary Methods E4. Center for scoring only."""
    lp = np.asarray(lp, dtype=float)
    if not np.isfinite(lp).all():
        raise ValueError("The linear predictor must be finite.")
    score = expit(lp - E4_CENTER)
    # For very large LP the limiting risk is 1.
    with np.errstate(over="ignore"):
        risk = -np.expm1(-E4_H0 * np.exp(lp))
    return score, risk


def check_predictors(rows, fields):
    x = np.asarray(rows, dtype=float)
    if x.ndim != 2 or x.shape[1] != len(fields) or not len(x):
        raise ValueError("Expected a nonempty matrix in the documented column order.")
    if not np.isfinite(x).all() or (x[:, :-2] <= 0).any():
        raise ValueError("Use finite measurements and positive clinical predictors.")
    if (x[:, -2:] < 0).any() or (x[:, -2:] > 100).any():
        raise ValueError("UDFF must be a percentage between 0 and 100.")
    if "hba1c_0" in fields and (x[:, fields.index("hba1c_0")] > 100).any():
        raise ValueError("HbA1c must be a percentage.")
    return x


def score_e4(rows):
    """Four-predictor equation using the coefficients printed to three decimals."""
    homa, lsm, udff0, udff6 = check_predictors(rows, E4_FIELDS).T
    delta = udff6 - udff0
    lp = 0.773 * delta + 0.490 * udff0 + 0.054 * lsm + 0.591 * homa
    return e4_from_lp(lp)


def development_cuts(score, event):
    """Empirical 90% targets for the expanded model, using development rows only."""
    cases, controls = np.sort(score[event]), np.sort(score[~event])
    a, b = len(cases) // 10, len(controls) // 10
    if not a or not b:
        return None
    low, high = cases[a - 1], controls[-b]
    # Ties at the boundaries can make the targets unattainable with these rules.
    if low >= high or (cases <= low).sum() > a or (controls >= high).sum() > b:
        return None
    return float(low), float(high)


def score_expanded(development, rows=None):
    """Fit expanded M5 once on development data and retain its centering for new rows."""
    import cox_core
    import landmark

    time, event, matrix = development
    columns = landmark.MODELS["M5"]
    train = matrix[:, list(columns)]
    beta = cox_core.fit_cox(train, time, event)[0]
    risk, z = cox_core._forecast(train, time, event, beta, train)
    score = expit(z)  # _forecast has already subtracted the development means.
    cuts = development_cuts(score, event)
    if rows is not None:
        x = check_predictors(rows, EXPANDED_FIELDS)
        design = np.column_stack((x, x[:, -1] - x[:, -2]))[:, list(columns)]
        risk, z = cox_core._forecast(train, time, event, beta, design)
        score = expit(z)
    if not np.isfinite(score).all() or not np.isfinite(risk).all():
        raise ValueError("Expanded model prediction failed.")
    return score, risk, cuts


def read_predictors(path, fields):
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.reader(source, strict=True)
        if tuple(next(reader, [])) != fields:
            raise ValueError("Expected CSV header " + ",".join(fields))
        values = []
        for i, row in enumerate(reader, start=2):
            if len(row) != len(fields):
                raise ValueError(f"Unexpected field count at row {i}.")
            try:
                values.append([float(v) for v in row])
            except ValueError:
                raise ValueError(f"Missing or nonnumeric measurement at row {i}.") from None
    return values


def band(value, cuts):
    if cuts is None:
        return ""
    low, high = cuts
    if value <= low:
        return "lower"
    if value >= high:
        return "upper"
    return "intermediate"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("e4", "expanded"))
    parser.add_argument("--data", type=Path, help="Predictors only, in the model-specific order.")
    parser.add_argument("--development", type=Path, help="Private development CSV for expanded M5.")
    parser.add_argument("--output", type=Path, help="Optional new local CSV for row-level results.")
    args = parser.parse_args()
    if args.model == "e4" and (args.development or not args.data):
        parser.error("E4 uses --data only and has a fixed reference.")
    if args.model == "expanded" and not args.development:
        parser.error("Expanded M5 requires --development.")
    if args.output and args.output.resolve().is_relative_to(Path(__file__).resolve().parent):
        parser.error("Save private results outside the code folder.")
    try:
        if args.model == "e4":
            score, risk = score_e4(read_predictors(args.data, E4_FIELDS))
            cuts = E4_CUTS
        else:
            from landmark import read_cohort

            with args.development.open(encoding="utf-8-sig", newline="") as source:
                development = read_cohort(source)
            rows = read_predictors(args.data, EXPANDED_FIELDS) if args.data else None
            score, risk, cuts = score_expanded(development, rows)
        groups = [band(v, cuts) for v in score]
        if args.output:
            with args.output.open("x", encoding="utf-8", newline="") as out:
                writer = csv.writer(out)
                writer.writerow(("model", "pd_score", "absolute_risk_12m", "exploratory_band"))
                writer.writerows((args.model, s, r, g) for s, r, g in zip(score, risk, groups))
        counts = {g: groups.count(g) for g in ("lower", "intermediate", "upper")} if cuts else None
        print(json.dumps({"model": args.model, "n": len(score), "score_cutoffs": cuts,
                          "counts": counts}, allow_nan=False))
    except FileExistsError:
        sys.exit("The output already exists. Choose a new file.")
    except (OSError, UnicodeError, csv.Error):
        sys.exit("Check the input CSV, encoding and output location.")
    except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as error:
        sys.exit(f"Scoring stopped: {error}")


if __name__ == "__main__":
    main()
