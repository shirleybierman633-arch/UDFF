# Six-month landmark Cox models and bootstrap validation

This package contains analysis code only. It does not include participant records, fitted models, individual predictions or credentials. The implementation was checked against the project's simulated test cohort. That check establishes numerical agreement with the existing test run. It does not verify the estimates in the submitted paper.

## Run locally

The tested Python version is 3.12.6. Install the pinned dependencies in an isolated environment. Save the private input and any output outside the source directory.

```sh
python -m pip install -r requirements.txt
python -B landmark.py --data "PRIVATE_INPUT.csv" > "LOCAL_SUMMARY.json"
```

Replace `PRIVATE_INPUT.csv` with the path to a local file. Alternatively, set the `DATA_PATH` environment variable locally and omit `--data` and its argument. Do not commit the environment variable, input, output or command history. The analysis reads the file locally and writes aggregate JSON to standard output. Review any generated summaries before sharing them, particularly for small cohorts.

## Input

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

## Models and interpretation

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

This package covers the landmark model analysis. It omits the separate score interface, preprocessing of linked clinical workbooks and online calculator. Exact study results require authorized access to the corresponding input data and analysis version.
