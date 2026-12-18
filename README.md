# UDFF landmark Cox models, bootstrap validation and PD scoring

This research repository contains code and an empty input template. It contains no participant data, individual predictions or credentials. The two analyses have different predictor sets.

| Analysis | Implementation | Reference |
| --- | --- | --- |
| Four-predictor panvascular disease (PD) score | `pd_score.py --model e4` | Fixed equation in Supplementary Methods E4, originally Model 3 and later designated Model 5 |
| Expanded six-predictor Model 5 | `pd_score.py --model expanded` | Cox model fitted on a private development cohort with BMI and HbA1c |
| Expanded model comparisons and validation | `landmark.py` | M1–M5 and six-month UDFF alone |

The four-predictor implementation uses the displayed three-decimal coefficients. It can approximate the original scores. The full-precision fit and original linked records were unavailable for verification. The expanded implementation was checked against a simulated test cohort. That check establishes numerical agreement with the test analysis only.

## Run locally

The tested Python version is 3.12.6. Install the pinned dependencies in an isolated environment. Save the private input and any output outside the source directory.

```sh
python -m pip install -r requirements.txt
python -B landmark.py --data "PRIVATE_INPUT.csv" > "LOCAL_SUMMARY.json"
```

Replace `PRIVATE_INPUT.csv` with the path to a local file. Alternatively, set the `DATA_PATH` environment variable locally and omit `--data` and its argument. Do not commit the environment variable, input, output or command history. The analysis reads the file locally and writes aggregate JSON to standard output. Review any generated summaries before sharing them, particularly for small cohorts.

## Expanded model input

Use the header in `schema.csv`. Supply one numeric row per eligible participant. Keep the original row order to reproduce the same bootstrap samples. Eligibility, record linkage and duplicate checks must be completed locally before export. No identifier or calendar date is needed.

Include only participants who completed the six-month visit and were free of PD through day 183. Follow-up starts at this landmark. For participants without PD, complete ascertainment through the following 365 days is required. This implementation does not handle earlier censoring or impute missing values.

| Field | Definition |
| --- | --- |
| `days` | Whole days from the landmark to first confirmed PD, or 365 for a non-event |
| `pd` | First PD in the subsequent 365 days, coded 1 for yes and 0 for no |
| `homa_ir_0` | Baseline HOMA-IR |
| `lsm_0` | Baseline liver stiffness in kPa |
| `bmi_0` | Baseline body mass index in kg/m² |
| `hba1c_0` | Baseline HbA1c in percent |
| `udff_0` | Baseline ultrasound-derived fat fraction in percent |
| `udff_6` | Six-month ultrasound-derived fat fraction in percent |

Use percentage values on the 0–100 scale. The script calculates the change in percentage points as `udff_6 - udff_0`. A header-only file documents the schema and cannot run the analysis by itself.

## Offline PD scoring

Use `python -B -m unittest -v test_pd_score` to check the equations without any study data. These scripts are for methodological review and research. There is no hosted calculator in this repository.

### Fixed four-predictor equation

Create a private CSV with exactly this header, in this order. Outcomes and patient identifiers are unnecessary.

```csv
homa_ir_0,lsm_0,udff_0,udff_6
```

Use baseline HOMA-IR, baseline LSM in kPa, and UDFF at baseline and month 6 in percentage units. Enter 8 for 8%. The change is measured in percentage points.

```sh
python -B pd_score.py --model e4 --data "../private/predictors.csv" --output "../private/e4_scores.csv"
```

The calculation follows Supplementary Methods E4.

```text
delta_udff = udff_6 - udff_0
LP = 0.773 * delta_udff + 0.490 * udff_0 + 0.054 * lsm_0 + 0.591 * homa_ir_0
Z = LP - 9.239363498685115
pd_score = 1 / (1 + exp(-Z))
absolute_risk_12m = 1 - exp(-2.60391640566121e-6 * exp(LP))
```

The unitless score equals 0.5 at the development cohort's mean linear predictor. Keep that center fixed in every new dataset. The separate absolute probability for the 12 months following the landmark uses the **uncentered** LP. The exploratory E5 bands use scores at or below 0.673, between the cutoffs, and at or above 0.829. Rounding of the equation can affect assignments near either boundary. These cutoffs have no established clinical use.

### Expanded Model 5

Supply the eight-column development CSV defined above. Omitting `--data` scores the development rows. To score a separate set of observations, supply a second CSV with the header `homa_ir_0,lsm_0,bmi_0,hba1c_0,udff_0,udff_6`.

```sh
python -B pd_score.py --model expanded --development "../private/development.csv"
python -B pd_score.py --model expanded --development "../private/development.csv" --data "../private/new.csv" --output "../private/expanded_scores.csv"
```

This mode estimates the six coefficients and Breslow baseline hazard from the development cohort. The scoring step uses `expit((X - mean_development) @ beta)`. The same development means, coefficients, baseline hazard and exploratory cutoffs apply to new rows. No E4 constants enter this calculation.

The score cutoffs target 90% sensitivity and 90% specificity separately. For 30 events and 420 controls, the lower cutoff is the third-lowest event score and the upper cutoff is the 42nd-highest control score. The script leaves the bands empty if the groups are too small or the order statistics overlap or include excess ties. These are apparent development-sample cutoffs.

### Output and privacy

Both modes print only the model, row count, cutoffs and band counts. With `--output`, the script creates a new private CSV outside the code folder with `model,pd_score,absolute_risk_12m,exploratory_band` in input order. Keep individual scores, input files and small-group counts private. Never commit them.

## Expanded models and interpretation

| Model | Covariates |
| --- | --- |
| M1 | Baseline HOMA-IR, liver stiffness, BMI and HbA1c |
| M2 | M1 plus baseline UDFF |
| M3 | M1 plus six-month UDFF |
| M4 | M1 plus change in UDFF |
| M5 | M1 plus baseline UDFF and change in UDFF |
| UDFF6_only | Six-month UDFF alone |

The models use linear covariates and Breslow handling of tied event times. M5 spans the same linear predictor space as M1 plus baseline and six-month UDFF. Comparisons with M3 evaluate the contribution of the paired measurements beyond the six-month value.

The program uses 1,000 shared participant-level bootstrap resamples with seed 274156. It refits each model and subtracts the mean difference between bootstrap-sample and original-sample performance from the apparent estimates. Metrics include the 365-day AUC, Harrell's C, Brier score, calibration intercept and calibration slope. Net benefit is evaluated at thresholds from 2% to 20%.

`refitted_training_percentiles` summarizes the resampled training estimates. `fixed_prediction_ci95` and the paired difference intervals condition on the fitted predictions. Neither provides a confidence interval for optimism-corrected performance. The paired tail probability also conditions on fixed predictions. Likelihood-ratio tests apply only to nested contrasts. Holm adjustment is applied separately to the seven nested comparisons among M1–M5 and the two comparisons with UDFF6_only.

The package excludes preprocessing of linked clinical workbooks and the original web application. Exact study results require authorized access to the corresponding input data and analysis version.
