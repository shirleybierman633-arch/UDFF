"""Apply fixed M5 or refit M5 locally at the six-month landmark.

Use --parameters and --data for fixed scoring, or --development for a local refit.
The score bands are exploratory. For research use only.
"""

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.special import expit

import cox_core
import landmark


EXPANDED_FIELDS = landmark.COLUMNS[2:]
M5_TERMS = tuple(landmark.TERMS[i] for i in landmark.MODELS["M5"])
SCORE_DIGITS = 12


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


def design_m5(rows):
    """Read the six measurements and derive the sixth model term."""
    x = check_predictors(rows, EXPANDED_FIELDS)
    matrix = np.column_stack((x, x[:, -1] - x[:, -2]))
    return matrix[:, list(landmark.MODELS["M5"])]


def read_parameters(path):
    """Load a private JSON file with named model terms and fixed score cutoffs."""
    def unique_keys(items):
        obj = dict(items)
        if len(obj) != len(items):
            raise ValueError("Repeated JSON key.")
        return obj

    try:
        with path.open(encoding="utf-8-sig") as source:
            obj = json.load(source, object_pairs_hook=unique_keys)
        if not isinstance(obj, dict) or set(obj) != {
            "model", "coefficients", "center", "hazard_at_center_365", "cutoffs"
        } or obj["model"] != "M5":
            raise ValueError
        coef, cuts = obj["coefficients"], obj["cutoffs"]
        if not isinstance(coef, dict) or set(coef) != set(M5_TERMS):
            raise ValueError
        if not isinstance(cuts, dict) or set(cuts) != {"lower", "upper"}:
            raise ValueError
        beta = tuple(coef[key] for key in M5_TERMS)
        center, hazard = obj["center"], obj["hazard_at_center_365"]
        lower, upper = cuts["lower"], cuts["upper"]
        if not all(type(v) in (int, float) and math.isfinite(v)
                   for v in (*beta, center, hazard, lower, upper)):
            raise ValueError
        if hazard <= 0 or not 0 < lower < upper < 1:
            raise ValueError
        return beta, center, hazard, (lower, upper)
    except (ValueError, TypeError, OverflowError, RecursionError):
        raise ValueError("Check the private M5 parameter file.") from None


def score_fixed(rows, parameters):
    """Apply the reference model without estimating anything from the new cohort."""
    beta, center, hazard, cuts = parameters
    terms = design_m5(rows) * beta
    # Sum the products and offset together to limit cancellation near cutoffs.
    z = np.array([math.fsum((*row, -center)) for row in terms])
    if not np.isfinite(z).all():
        raise ValueError("Non-finite linear predictor.")
    score = np.round(expit(z), SCORE_DIGITS)
    with np.errstate(over="ignore"):
        risk = -np.expm1(-hazard * np.exp(z))
    return score, risk, cuts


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
    time, event, matrix = development
    columns = landmark.MODELS["M5"]
    train = matrix[:, list(columns)]
    beta = cox_core.fit_cox(train, time, event)[0]
    risk, z = cox_core._forecast(train, time, event, beta, train)
    # Match the analysis precision at the inclusive score boundaries.
    score = np.round(expit(z), SCORE_DIGITS)
    cuts = development_cuts(score, event)
    if rows is not None:
        design = design_m5(rows)
        risk, z = cox_core._forecast(train, time, event, beta, design)
        score = np.round(expit(z), SCORE_DIGITS)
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
    parser = landmark.PrivateParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--parameters", type=Path, help="Private M5 parameter JSON for e4.")
    parser.add_argument("--development", type=Path,
                        help="Local CSV for refitting with " + ",".join(landmark.COLUMNS))
    parser.add_argument("--data", type=Path,
                        help="Predictor CSV with " + ",".join(EXPANDED_FIELDS))
    parser.add_argument("--model", choices=("e4", "expanded"),
                        help="Use e4 for fixed six-variable M5, expanded for local refitting.")
    parser.add_argument("--output", type=Path, help="Optional new local CSV for row-level results.")
    args = parser.parse_args()
    mode = args.model or ("expanded" if args.development else "e4")
    if mode == "e4" and (args.development or not args.data or not args.parameters):
        parser.error("Fixed M5 requires --parameters and --data only.")
    if mode == "expanded" and (not args.development or args.parameters):
        parser.error("Refitting M5 requires --development.")
    try:
        if args.output and args.output.resolve().is_relative_to(Path(__file__).resolve().parent):
            parser.error("Save private results outside the code folder.")
        for path in (args.parameters, args.data, args.development):
            if path and path.resolve().is_relative_to(Path(__file__).resolve().parent):
                parser.error("Keep private inputs outside the code folder.")
        rows = read_predictors(args.data, EXPANDED_FIELDS) if args.data else None
        if mode == "e4":
            score, risk, cuts = score_fixed(rows, read_parameters(args.parameters))
        else:
            with args.development.open(encoding="utf-8-sig", newline="") as source:
                development = landmark.read_cohort(source)
            score, risk, cuts = score_expanded(development, rows)
        groups = [band(v, cuts) for v in score]
        if args.output:
            with args.output.open("x", encoding="utf-8", newline="") as out:
                writer = csv.writer(out)
                writer.writerow(("model", "pd_score", "absolute_risk_12m", "exploratory_band"))
                writer.writerows((mode, format(s, ".12f"), r, g)
                                 for s, r, g in zip(score, risk, groups))
        print("Scoring complete." if args.output else "Scoring complete. No file saved.")
    except FileExistsError:
        sys.exit("The output already exists. Choose a new file.")
    except (OSError, UnicodeError, csv.Error):
        sys.exit("Check the input CSV, encoding and output location.")
    except OverflowError:
        sys.exit("Check predictor units and numerical ranges.")
    except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError):
        sys.exit("Scoring stopped. Check input fields, parameter format and model fit.")


if __name__ == "__main__":
    main()
