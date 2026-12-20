# Six-month UDFF and subsequent panvascular disease

This package fits Cox models for first panvascular disease (PD) during the 365 days after a six-month visit. It compares the information from two ultrasound-derived fat fraction (UDFF) measurements with that from either measurement alone, conditional on the same baseline clinical variables.

The package includes source code, algorithms for the six-variable M5 score, mathematical tests and two header-only CSV templates. No fitted values, study-specific parameters, cutoffs, predictions, or participant records are included. All commands run locally. This model and its exploratory bands are for research use only.

## Set up

Use Python 3.12 in an isolated environment. Run these commands from the source directory. Replace the example paths with paths to an existing private directory outside the source tree.

```sh
python -m pip install -r requirements.txt
python -B -m unittest -v
```

The tests use constructed inputs. Keep private inputs and outputs outside this directory. Do not share row-level results, small cell counts, logs, or local configuration files.

## Calculate the PD score

### Apply the fixed equation from Supplementary Methods E4 and E5

Use the exact six-column header in [predictors.csv](predictors.csv). Supply only numeric measurements in UTF-8 CSV format. Each row represents one six-month visit with its associated baseline measurements. Do not include identifiers, event status, visit dates, or extra columns.

```csv
homa_ir_0,lsm_0,bmi_0,hba1c_0,udff_0,udff_6
```

```sh
python -B pd_score.py --model e4 --parameters "../private/m5.json" --data "../private/predictors.csv" --output "../private/scores.csv"
```

The `e4` option now requires a **private parameter file** and six measurement columns. Earlier four-column inputs are rejected. Supply `--parameters` and `--data` without `--development`. Never add the parameter file to the source directory.

The local UTF-8 JSON must contain the following five keys. Use the original precision and a single, consistent fitted model.

| Key | Required value |
| --- | --- |
| `model` | The string `M5` |
| `coefficients` | An object with numeric values named `homa_ir_0`, `lsm_0`, `bmi_0`, `hba1c_0`, `udff_0` and `delta_udff` |
| `center` | Development mean of the linear predictor |
| `hazard_at_center_365` | Positive Breslow cumulative hazard at the development mean for the specified horizon |
| `cutoffs` | An object containing numeric `lower` and `upper` thresholds in increasing order between zero and one |

Use HOMA-IR, liver stiffness in kPa, BMI in kg/m², HbA1c in percent and both UDFF readings in percent. The first five measurements are taken at baseline. The last is the six-month UDFF reading. The sixth term in the model is the change in UDFF in percentage points.

```text
delta_udff = udff_6 - udff_0
x = (homa_ir_0, lsm_0, bmi_0, hba1c_0, udff_0, delta_udff)
z = dot(x, coefficients) - center
pd_score = 1 / (1 + exp(-z))
absolute_risk_12m = 1 - exp(-hazard_at_center_365 * exp(z))
```

The score ranks relative risk. Absolute risk uses the unrounded centered predictor and the Breslow cumulative hazard at the development mean. For exploratory bands the code rounds the score to 12 decimal places, then compares it with the full parameter-file cutoffs. Scores at or below the lower cutoff enter the lower band. Scores at or above the upper cutoff enter the upper band. Other scores enter the intermediate band. Rounding coefficients or applying abbreviated figure labels can change classification near either cutoff.

### Refit M5 on a local development cohort

Supply the eight-column file described below. Omit `--data` to score the development rows, or supply a separate six-column file for scoring.

```sh
python -B pd_score.py --model expanded --development "../private/development.csv" --output "../private/development_scores.csv"
python -B pd_score.py --model expanded --development "../private/development.csv" --data "../private/predictors.csv" --output "../private/refitted_scores.csv"
```

The `expanded` option estimates new coefficients, centering, Breslow cumulative hazard and cutoffs from the supplied development file only. The same mode is selected whenever `--development` is supplied without a model name. The cutoffs target 90% sensitivity and 90% specificity separately. Ties, small groups or overlapping cutoffs can leave the bands undefined. Use the fixed `e4` mode to evaluate the reference equation in a new cohort.

### Output and privacy

Both scoring modes print only a status message. The optional `--output` flag creates a new CSV outside the code directory in input order with the fields `model,pd_score,absolute_risk_12m,exploratory_band`. Existing files are never overwritten by this flag. Individual scores and even aggregate counts can be sensitive. Keep output private.

## Run the model comparisons and bootstrap analysis

```sh
python -B landmark.py --data "../private/development.csv" --output "../private/summary.json"
```

You can also set the local `DATA_PATH` environment variable and omit `--data`. The program requires an explicit new JSON output path outside the source directory. It prints only a status message. The JSON contains private estimates. Check the exit status before using the file.

## Prepare the cohort

Include one row per participant who remained free of PD through the six-month visit. Follow-up begins at that landmark. Check eligibility, record linkage, duplicate rows, units and event dates before export. The analysis requires complete follow-up through day 365 after the landmark for every participant without an event. The implementation assumes complete follow-up, no competing events and fully observed measurements.

Use the exact header and column order in [schema.csv](schema.csv). Save the CSV in UTF-8, with numeric values and no identifiers or calendar dates.

| Column | Required value |
| --- | --- |
| `days` | Whole days from the landmark to first PD, 1–365 inclusive. Enter 365 for a participant without PD. |
| `pd` | 1 for first PD within the 365-day horizon, 0 otherwise. Both outcomes must occur in the development data. |
| `homa_ir_0` | Baseline HOMA-IR, positive |
| `lsm_0` | Baseline liver stiffness, kPa, positive |
| `bmi_0` | Baseline body mass index, kg/m², positive |
| `hba1c_0` | Baseline HbA1c, percent, greater than 0 and at most 100 |
| `udff_0` | Baseline UDFF, percent, 0–100 |
| `udff_6` | Six-month UDFF, percent, 0–100 |

The code computes ΔUDFF as `udff_6 - udff_0` in percentage points. A positive value indicates an increase. Preserve the row order, software versions and random seed to reproduce the same resamples.

## Models and two comparisons

The models use linear terms and the Breslow method for tied event times.

| Model | Predictors |
| --- | --- |
| M1 | Baseline HOMA-IR, liver stiffness, BMI and HbA1c |
| M2 | M1 plus baseline UDFF |
| M3 | M1 plus six-month UDFF |
| M4 | M1 plus ΔUDFF |
| M5 | M1 plus baseline UDFF and ΔUDFF |
| `UDFF6_only` | Six-month UDFF alone |

Only two model pairs undergo formal comparison. The remaining models provide descriptive performance estimates.

- **M5 minus M2** asks how much the repeat measurement adds when baseline UDFF is already known.
- **M5 minus M3** asks how much the earlier measurement adds when the six-month UDFF is already known.

Baseline UDFF plus ΔUDFF spans the same linear predictor space as baseline plus six-month UDFF. Both comparisons therefore involve nested models with one additional degree of freedom. The second comparison cannot establish that a change term has a unique biological effect independent of both measured values.

## Read the results

The JSON includes software versions, sample and event counts, model coefficients, hazard ratios, Wald intervals, log partial likelihood and AIC. Each model has apparent and optimism-corrected performance estimates.

- The 365-day ROC AUC compares participants with and without PD by the horizon. Harrell's C also uses the order of event times. Tied scores receive half credit.
- The Brier score is the mean squared error of the 365-day risk. Lower values indicate smaller prediction errors.
- Logistic recalibration estimates the calibration intercept with the logit of predicted risk as an offset. A separate fit estimates the slope with a free intercept. The respective targets are 0 and 1.
- Decision curves report net benefit at risk thresholds from 2% through 20% in one-percentage-point steps. The treat-all reference uses the observed event proportion. The treat-none reference is zero.

For both comparisons, subtract the comparator estimate from M5. A positive ΔAUC or a negative ΔBrier favors M5 on that metric. A likelihood-ratio test assesses the change in Cox model fit. It cannot by itself establish an improvement in AUC.

### Internal validation and uncertainty

**Refitting.** All six models share 1,000 participant-level bootstrap samples drawn with replacement using NumPy’s `default_rng(274156)`. Each model is refitted in each sample and evaluated both on that sample and on the original cohort. The corrected estimate subtracts the mean training-minus-original difference from the apparent estimate. The same correction applies to net benefit. Corrected differences use the two corrected point estimates.

**Stability.** Out-of-bag AUC uses participants omitted from each bootstrap sample, provided both outcome classes are present. The fraction of evaluable samples in which M5 has the higher out-of-bag AUC describes the stability of the direction of the difference.

**Fixed predictions.** Single-model AUC and Brier intervals use the 2.5th and 97.5th percentiles of 1,000 resamples of the original fitted predictions and outcomes. For the two paired differences, 100,000 resamples apply the same participant indices to both models. The two-sided ΔAUC tail probability doubles the smaller of the two tail proportions at zero, with a finite-sample correction. Holm adjustment applies separately to the two ΔAUC tail probabilities and to the two likelihood-ratio tests.

**Coefficient tests.** Holm adjustment covers seven univariable Wald tests and 25 coefficient tests across M1–M5 as separate families. A sensitivity analysis applies Holm adjustment to all 32 tests together.

These paired intervals and tail probabilities condition on the fitted predictions. They omit the uncertainty from estimating the models on the same data. Neither those intervals nor `refitted_training_percentiles` quantify uncertainty in optimism-corrected performance. With few events, estimates can be unstable and some resamples may lack an outcome class or fail to converge.

## Scope

This analysis estimates risk from the six-month visit onward. It cannot estimate risk before the repeat measurement, determine when to change treatment or establish a causal effect of a rise in UDFF. Internal validation measures optimism in the supplied cohort. Assess calibration and performance in independent data before considering any use beyond research.
