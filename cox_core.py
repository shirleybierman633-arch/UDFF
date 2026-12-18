"""Cox fitting, Breslow prediction and performance functions for the landmark analysis."""

import numpy as np
from scipy.special import expit, logit
from scipy.stats import rankdata

HORIZON = 365


def fit_cox(x, time, event, penalty=0, entry=None):
    """Return coefficients, their covariance, and unpenalized Breslow log likelihood.

    A nonzero L2 penalty applies to standardized coefficients. For delayed entry or
    start-stop data the at-risk interval is (entry, time]. Model-based covariance
    uses curvature of the optimized objective.
    """
    x = np.asarray(x, dtype=float)
    time = np.asarray(time, dtype=float)
    event = np.asarray(event)
    if x.ndim != 2 or time.shape != (x.shape[0],) or event.shape != time.shape:
        raise ValueError("Invalid dimensions for Cox model inputs")
    if not np.isfinite(x).all() or not np.isfinite(time).all():
        raise ValueError("Cox inputs must be finite")
    if not np.isin(event, (0, 1)).all() or not np.any(event):
        raise ValueError("Cox model requires binary event indicators and events")
    if not np.isfinite(penalty) or penalty < 0:
        raise ValueError("Cox penalty must be nonnegative and finite")
    event = event.astype(bool)
    event_times, event_counts = np.unique(time[event], return_counts=True)
    center = x.mean(axis=0)
    scale = x.std(axis=0)
    if np.any(scale <= 1e-12):
        if penalty == 0:
            raise ValueError("Cox model contains a constant predictor")
        scale = np.where(scale <= 1e-12, 1.0, scale)

    order = np.argsort(time, kind="stable")
    design = (x[order] - center) / scale
    p = design.shape[1]
    event_sum = design[event[order]].sum(axis=0)
    product = (design[:, :, None] * design[:, None, :]).reshape(len(time), p * p)
    moment_predictors = np.column_stack((np.ones(len(time)), design, product))
    if entry is None:
        risk_start = np.searchsorted(time[order], event_times)

        def risk_moments(weights):
            return np.cumsum((weights[:, None] * moment_predictors)[::-1], axis=0)[::-1][risk_start]
    else:
        entry = np.asarray(entry, dtype=float)
        if entry.shape != time.shape or not np.isfinite(entry).all() or np.any(entry >= time):
            raise ValueError("Each start-stop time interval must have a finite start < stop")
        risk_matrix = (
            (entry[order][None, :] < event_times[:, None])
            & (time[order][None, :] >= event_times[:, None])
        ).astype(float)

        def risk_moments(weights):
            return risk_matrix @ (weights[:, None] * moment_predictors)

    def likelihood(beta):
        lp = design @ beta
        center_lp = np.max(lp)
        moments = risk_moments(np.exp(lp - center_lp))
        s0 = moments[:, 0]
        if np.any(s0 <= 0):
            raise FloatingPointError("A Cox risk set has zero total fitted hazard")
        s1 = moments[:, 1 : 1 + p] / s0[:, None]
        s2 = moments[:, 1 + p :].reshape(-1, p, p) / s0[:, None, None]
        ll = beta @ event_sum - event_counts @ (np.log(s0) + center_lp)
        gradient = event_sum - event_counts @ s1 - penalty * beta
        curvature = np.einsum(
            "i,ijk->jk", event_counts, s2 - s1[:, :, None] * s1[:, None, :]
        ) + penalty * np.eye(p)
        objective = ll - 0.5 * penalty * (beta @ beta)
        return ll, objective, gradient, curvature

    beta = np.zeros(p)
    for _ in range(60):
        ll, objective, gradient, curvature = likelihood(beta)
        if np.max(np.abs(gradient), initial=0.0) <= 1e-7:
            covariance = np.linalg.inv(curvature) / scale[:, None] / scale[None, :]
            return beta / scale, covariance, float(ll)
        step = np.linalg.solve(curvature, gradient)
        for _ in range(25):
            candidate = beta + step
            try:
                _, candidate_objective, _, _ = likelihood(candidate)
            except FloatingPointError:
                candidate_objective = -np.inf
            if candidate_objective >= objective - 1e-10:
                beta = candidate
                break
            step = step / 2
        else:
            raise RuntimeError("Cox likelihood line search could not improve the fit")
    raise RuntimeError("Cox likelihood did not converge")


def _forecast(x_train, time, event, beta, x_test, horizon=365):
    """Predict horizon risk with a Breslow cumulative baseline hazard."""
    center = x_train.mean(axis=0)
    train_lp = (x_train - center) @ beta
    test_lp = (x_test - center) @ beta
    order = np.argsort(time, kind="stable")
    event_times, counts = np.unique(time[event & (time <= horizon)], return_counts=True)
    weights = np.exp(train_lp[order] - train_lp.max())
    risk_denominator = np.cumsum(weights[::-1])[::-1][np.searchsorted(time[order], event_times)]
    baseline = np.sum(counts / risk_denominator)
    return -np.expm1(-baseline * np.exp(test_lp - train_lp.max())), test_lp


def _logistic_recalibration(y, score, with_slope):
    """Estimate the calibration intercept with offset or free intercept and slope."""
    if not y.any() or y.all():
        return None, None
    design = np.column_stack((np.ones(len(score)), score)) if with_slope else np.ones((len(score), 1))
    offset = np.zeros(len(score)) if with_slope else score
    beta = np.array([0.0, 1.0]) if with_slope else np.array([0.0])
    for _ in range(50):
        lp = offset + design @ beta
        probability = expit(lp)
        score_gradient = design.T @ (y - probability)
        weights = probability * (1 - probability)
        information = design.T @ (weights[:, None] * design)
        if np.max(np.abs(beta)) > 100:
            break
        try:
            if np.max(np.abs(score_gradient)) <= 1e-7:
                return beta, np.linalg.inv(information)
            step = np.linalg.solve(information, score_gradient)
        except np.linalg.LinAlgError:
            break
        old_ll = y @ lp - np.logaddexp(0, lp).sum()
        for _ in range(15):
            trial_lp = lp + design @ step
            new_ll = y @ trial_lp - np.logaddexp(0, trial_lp).sum()
            if new_ll >= old_ll - 1e-10:
                beta += step
                break
            step /= 2
        else:
            break
    return None, None


def _concordance_pairs(time, event):
    case_rows = np.flatnonzero(event)
    case_time = time[case_rows, None]
    eligible = (case_time < time[None, :]) | (
        (case_time == time[None, :]) & ~event[None, :]
    )
    row, column = np.where(eligible)
    return case_rows[row], column


def _performance(y, risk, score, pairs, calibration_coefficients=None):
    # Equivalent parameterizations may differ in the 14th decimal place.
    score = np.round(score, 12)
    n_positive = np.sum(y)
    n_negative = len(y) - n_positive
    auc = (
        (rankdata(score)[y].sum() - n_positive * (n_positive + 1) / 2)
        / (n_positive * n_negative)
    )
    early_scores = score[pairs[0]]
    late_scores = score[pairs[1]]
    c_index = ((early_scores > late_scores) + 0.5 * (early_scores == late_scores)).mean()
    brier = np.mean((risk - y) ** 2)
    logit_risk = logit(np.clip(risk, 1e-12, 1 - 1e-12))
    intercept, _ = _logistic_recalibration(y, logit_risk, False)
    slope, _ = _logistic_recalibration(y, logit_risk, True)
    if calibration_coefficients is not None and slope is not None:
        calibration_coefficients[:] = slope
    return np.array([
        auc, c_index, brier,
        intercept[0] if intercept is not None else np.nan,
        slope[1] if slope is not None else np.nan,
    ])


def _paired_fixed_p(differences):
    """Two-sided equal-tail bootstrap sign probability, with finite-B correction.

    This conditional calculation holds both sets of predictions fixed. It does
    not incorporate model fitting, nor does it test optimism-corrected ΔAUC.
    """
    values = differences[np.isfinite(differences)]
    if not len(values):
        return None
    smaller_tail = min(np.sum(values <= 0), np.sum(values >= 0))
    return float(min(1, 2 * (1 + smaller_tail) / (1 + len(values))))
