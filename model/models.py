"""Predictors: package features -> expected advisory counts per severity (floats).

- zero:      always 0 (reference point).
- naive:     advisories of that severity in the last 12 months x 90/365 (the HW4 baseline).
- poisson:   a small Poisson regression per severity on log-scaled features. Fitted with
             scikit-learn, stored as plain coefficients, predicted with the standard library.
- lightgbm:  gradient-boosted trees with a Poisson loss, one model per severity, on all
             numeric features. The model used for predictions (see backtest.py).
- hurdle:    a classifier for "any advisory in the window" x one Poisson count model per
             severity, fitted on the packages with an advisory.
- blend:     a rate rule from the package's own recent advisories + a share of the hurdle.
A model can instead hand in the probability of no advisory per severity, computed from its
counts (see prob_no_advisory).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from .features import GITHUB_PREFIX, SEVERITIES

HORIZON = 90 / 365


def predict_zero(features: dict) -> dict[str, float]:
    return {sev: 0.0 for sev in SEVERITIES}


def predict_naive(features: dict) -> dict[str, float]:
    return {sev: features[f"ghsa_{sev}_12m"] * HORIZON for sev in SEVERITIES}


# --- Poisson regression -----------------------------------------------------------------

FEATURE_NAMES = [
    "has_history",        # any advisory before the prediction date
    "log_sev_12m",        # this severity, last 12 months
    "log_sev_3m",         # this severity, last 3 months
    "log_other_12m",      # other severities, last 12 months
    "log_older",          # all severities, before the 12-month window
    "log_downloads_1m",   # downloads in M0 (0 when missing)
    "downloads_missing",
    "log_releases_12m",
]


def feature_vector(features: dict, sev: str) -> list[float]:
    sev_12m = features[f"ghsa_{sev}_12m"]
    downloads = features.get("downloads_1m")
    return [
        1.0 if features["ghsa_total"] > 0 else 0.0,
        math.log1p(sev_12m),
        math.log1p(features[f"ghsa_{sev}_3m"]),
        math.log1p(features["ghsa_12m"] - sev_12m),
        math.log1p(features["ghsa_total"] - features["ghsa_12m"]),
        math.log10(1 + downloads) if downloads is not None else 0.0,
        1.0 if downloads is None else 0.0,
        math.log1p(features.get("releases_12m") or 0.0),
    ]


def fit_poisson(packages: list[dict], weights: list[float], alpha: float = 1e-3,
                other_period: list[float] | None = None) -> dict:
    """One model per severity. Returns {"features": [...], "coef": {sev: [intercept, w...]}}.

    other_period marks rows (1.0) from a snapshot with a different target window. They get
    their own level, which is dropped afterwards: such rows teach the model how features
    relate to advisories, but not how many advisories the predicted window has overall.
    """
    import numpy as np
    from sklearn.linear_model import PoissonRegressor

    model = {"kind": "poisson", "features": FEATURE_NAMES, "coef": {}}
    w = np.array(weights)
    for sev in SEVERITIES:
        x = np.array([feature_vector(p["features"], sev) for p in packages])
        if other_period is not None:
            x = np.column_stack([x, other_period])
        y = np.array([p["targets"][sev] for p in packages])
        reg = PoissonRegressor(alpha=alpha, max_iter=5000).fit(x, y, sample_weight=w)
        coef = [float(c) for c in reg.coef_][:len(FEATURE_NAMES)]
        model["coef"][sev] = [float(reg.intercept_)] + coef
    return model


def predict_poisson(model: dict, features: dict) -> dict[str, float]:
    if model["features"] != FEATURE_NAMES:
        raise ValueError("model was fitted with a different feature list")
    out = {}
    for sev in SEVERITIES:
        coef = model["coef"][sev]
        z = coef[0] + sum(c * x for c, x in zip(coef[1:], feature_vector(features, sev)))
        out[sev] = math.exp(min(z, 6.0))  # cap at about 400 advisories per severity
    return out


# --- LightGBM ---------------------------------------------------------------------------

# downloads_12m is left out: snapshots with borrowed downloads only cover part of the 12 months.
# latest_major is a missing value for records without a purl.
LIGHTGBM_EXCLUDE = {"downloads_12m", "ghsa_monthly"}
LIGHTGBM_PARAMS = dict(n_estimators=300, learning_rate=0.03, num_leaves=8, min_child_samples=20,
                       subsample=0.8, subsample_freq=1, colsample_bytree=0.8)


def _matrix(model_features: list[str], feature_dicts: list[dict], period: list[float]):
    import numpy as np

    rows = [[np.nan if f.get(k) is None else f[k] for k in model_features] for f in feature_dicts]
    return np.column_stack([np.array(rows, dtype=float), period])


def fit_lightgbm(packages: list[dict], weights: list[float],
                 other_period: list[float] | None = None, github: bool = True,
                 params: dict | None = None, exclude: tuple[str, ...] = ()) -> dict:
    """One Poisson model per severity. other_period: see fit_poisson (0 when predicting).

    github=False leaves out the issue / PR features (the model for records without them).
    params overrides single LightGBM settings; exclude drops features by name prefix.
    """
    import lightgbm as lgb

    names = sorted(k for k in packages[0]["features"] if k not in LIGHTGBM_EXCLUDE
                   and (github or not k.startswith(GITHUB_PREFIX))
                   and not k.startswith(tuple(exclude) or ("\0",)))
    period = other_period if other_period is not None else [0.0] * len(packages)
    x = _matrix(names, [p["features"] for p in packages], period)
    settings = {**LIGHTGBM_PARAMS, **(params or {})}
    model = {"kind": "lightgbm", "features": names, "params": settings, "boosters": {}}
    for sev in SEVERITIES:
        reg = lgb.LGBMRegressor(
            objective="poisson", random_state=42, verbose=-1, **settings,
        ).fit(x, [p["targets"][sev] for p in packages], sample_weight=weights)
        model["boosters"][sev] = reg.booster_.model_to_string()
    return model


def predict_lightgbm(model: dict, feature_dicts: list[dict]) -> list[dict[str, float]]:
    import lightgbm as lgb

    x = _matrix(model["features"], feature_dicts, [0.0] * len(feature_dicts))
    cols = {sev: lgb.Booster(model_str=model["boosters"][sev]).predict(x) for sev in SEVERITIES}
    return [{sev: float(cols[sev][i]) for sev in SEVERITIES} for i in range(len(feature_dicts))]


# --- Hurdle model -----------------------------------------------------------------------
# Two stages: a classifier gives the chance of any advisory in the window, and one Poisson
# model per severity gives the expected count if there is one (fitted only on packages with
# an advisory). Prediction = chance x expected count.

HURDLE_CLASSIFIER_PARAMS = dict(n_estimators=300, learning_rate=0.03, num_leaves=15,
                                min_child_samples=30, subsample=0.8, subsample_freq=1,
                                colsample_bytree=0.8, reg_lambda=1.0)
HURDLE_COUNT_PARAMS = dict(HURDLE_CLASSIFIER_PARAMS, n_estimators=200, min_child_samples=20)
HURDLE_MIN_POSITIVE = 15  # fewer packages with this severity: use their mean count instead


def fit_hurdle(packages: list[dict], weights: list[float],
               count_weights: list[float] | None = None,
               exclude: tuple[str, ...] = (),
               classifier_params: dict | None = None) -> dict:
    """weights go to the classifier, count_weights (default: weights) to the count models.
    classifier_params override settings of the classifier (HURDLE_CLASSIFIER_PARAMS)."""
    import lightgbm as lgb
    import numpy as np

    names = sorted(k for k in packages[0]["features"] if k not in LIGHTGBM_EXCLUDE
                   and not k.startswith(tuple(exclude) or ("\0",)))
    x = _matrix(names, [p["features"] for p in packages], [0.0] * len(packages))
    hit = np.array([sum(p["targets"].values()) > 0 for p in packages])
    clf_params = {**HURDLE_CLASSIFIER_PARAMS, **(classifier_params or {})}
    clf = lgb.LGBMClassifier(random_state=42, verbose=-1, **clf_params)
    clf.fit(x, hit.astype(int), sample_weight=weights)
    model = {"kind": "hurdle", "features": names,
             "params": {"classifier": clf_params, "count": HURDLE_COUNT_PARAMS},
             "classifier": clf.booster_.model_to_string(), "counts": {}}
    cw = np.array(count_weights if count_weights is not None else weights, dtype=float)[hit]
    for sev in SEVERITIES:
        y = np.array([p["targets"][sev] for p in packages], dtype=float)[hit]
        if (y > 0).sum() < HURDLE_MIN_POSITIVE:
            model["counts"][sev] = float(np.average(y, weights=cw))
        else:
            reg = lgb.LGBMRegressor(objective="poisson", random_state=42, verbose=-1,
                                    **HURDLE_COUNT_PARAMS).fit(x[hit], y, sample_weight=cw)
            model["counts"][sev] = reg.booster_.model_to_string()
    return model


def predict_hurdle(model: dict, feature_dicts: list[dict]) -> list[dict[str, float]]:
    import lightgbm as lgb

    x = _matrix(model["features"], feature_dicts, [0.0] * len(feature_dicts))
    chance = lgb.Booster(model_str=model["classifier"]).predict(x)
    cols = {}
    for sev in SEVERITIES:
        count = model["counts"][sev]
        cols[sev] = ([count] * len(feature_dicts) if isinstance(count, float)
                     else lgb.Booster(model_str=count).predict(x))
    return [{sev: float(chance[i] * cols[sev][i]) for sev in SEVERITIES}
            for i in range(len(feature_dicts))]


# --- Rate rule + hurdle blend -----------------------------------------------------------
# The rule continues the package's own recent rate: the mean of its 6-month and 12-month
# advisory rates, scaled to 90 days. The rate is computed over all severities and split by the
# package's severity mix, shrunk towards the mix of all packages. The hurdle model uses the
# other features too, such as release activity and downloads.
# With a decay time tau the rate instead weights each of the last 12 months by e^(-age / tau),
# so recent months count more than older ones.

RULE_SHRINK = 2.0  # pseudo-advisories of the overall severity mix added to each package's mix


def decay_rate(monthly: list[float], tau: float) -> float:
    """Advisories per 90 days from monthly counts (M0 first), weighted by e^(-age / tau).

    Month i has a mean age of 30.4 i + 15 days; the weights are normalised over 365 days.
    """
    norm = tau * (1 - math.exp(-365 / tau))
    return sum(c * math.exp(-(30.4 * i + 15) / tau) for i, c in enumerate(monthly)) / norm * 90


def predict_rate_rule(features: dict, prior: dict[str, float] | None = None,
                      shrink: float = RULE_SHRINK, tau: float | None = None) -> dict[str, float]:
    rate = {sev: (features[f"ghsa_{sev}_6m"] * 90 / 182 + features[f"ghsa_{sev}_12m"] * 90 / 365) / 2
            for sev in SEVERITIES}
    if prior is None:
        return rate
    total = (sum(rate.values()) if tau is None
             else decay_rate(features["ghsa_monthly"], tau))
    hist = {sev: features[f"ghsa_{sev}_total"] for sev in SEVERITIES}
    n = sum(hist.values())
    return {sev: total * (hist[sev] + shrink * prior[sev]) / (n + shrink) for sev in SEVERITIES}


def severity_prior(packages: list[dict]) -> dict[str, float]:
    """Share of each severity among all advisories in the packages' history."""
    tot = {sev: sum(p["features"][f"ghsa_{sev}_total"] for p in packages) for sev in SEVERITIES}
    n = sum(tot.values()) or 1.0
    return {sev: tot[sev] / n for sev in SEVERITIES}


def fit_blend(packages: list[dict], weights: list[float], rule_weight: float = 0.8,
              count_weights: list[float] | None = None, exclude: tuple[str, ...] = (),
              decay_tau: float | None = None, classifier_params: dict | None = None) -> dict:
    hurdle = fit_hurdle(packages, weights, count_weights, exclude=exclude,
                        classifier_params=classifier_params)
    model = {"kind": "blend", "rule": "mean of 6m and 12m rates, pooled over severities",
             "rule_weight": rule_weight, "prior": severity_prior(packages),
             "shrink": RULE_SHRINK, "hurdle": hurdle}
    if decay_tau is not None:
        model["rule"] = "12 monthly counts weighted by e^(-age / tau), pooled over severities"
        model["decay_tau"] = decay_tau
    return model


def predict_blend(model: dict, feature_dicts: list[dict]) -> list[dict[str, float]]:
    w = model["rule_weight"]
    learned = predict_hurdle(model["hurdle"], feature_dicts)
    rules = (predict_rate_rule(f, model.get("prior"), model.get("shrink", RULE_SHRINK),
                               model.get("decay_tau"))
             for f in feature_dicts)
    return [{sev: w * rule[sev] + (1 - w) * h[sev] for sev in SEVERITIES}
            for rule, h in zip(rules, learned)]


# --- Probability of no advisory -----------------------------------------------------------
# From the expected counts lam: P(no advisory of severity s) = e^(-lam_s), severities
# independent. The packages to predict are picked by hand and are likely to get an advisory,
# so a package with a chance p of any advisory is counted as one with chance
# kappa p / (kappa p + 1 - p) (kappa = 1: no such selection). Given at least one advisory,
# P(no s) = (e^(-lam_s) - e^(-L)) / (1 - e^(-L)) with L the summed counts.
# Unknown severity is not modelled; its probability of no advisory is 1.

def prob_no_advisory(counts: dict[str, float], kappa: float = 1.0) -> dict[str, float]:
    if not all(math.isfinite(counts[sev]) and counts[sev] >= 0 for sev in SEVERITIES):
        raise ValueError(f"unusable counts: {counts}")
    total = sum(counts[sev] for sev in SEVERITIES)
    if total < 1e-12:
        return {sev: 1.0 for sev in SEVERITIES + ["unknown"]}
    none = math.exp(-total)
    p_any = 1 - none
    picked = kappa * p_any / (kappa * p_any + 1 - p_any)
    out = {sev: (1 - picked) + picked * (math.exp(-counts[sev]) - none) / p_any
           for sev in SEVERITIES}
    out = {sev: min(1.0, max(0.0, v)) for sev, v in out.items()}
    out["unknown"] = 1.0
    return out


PROB_OUTPUT = "prob_no_advisory"  # model["output"]: predict probabilities of no advisory


def output_values(model: dict, counts: dict[str, float] | None) -> dict[str, float]:
    """The five values to hand in (low, moderate, high, critical, unknown) from the predicted
    counts: the counts themselves (unknown 0), or the probabilities of no advisory if
    model["output"] says so. counts None (prediction failed): all 0, or all 1 for
    probabilities (no advisory)."""
    if model.get("output") == PROB_OUTPUT:
        if counts is None:
            return {sev: 1.0 for sev in SEVERITIES + ["unknown"]}
        return prob_no_advisory(counts, model.get("selection_kappa", 1.0))
    if counts is None:
        return {sev: 0.0 for sev in SEVERITIES + ["unknown"]}
    return {**{sev: counts[sev] for sev in SEVERITIES}, "unknown": 0.0}


def save_model(model: dict, path: Path) -> None:
    Path(path).write_text(json.dumps(model, indent=2) + "\n", encoding="utf-8")


def load_model(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))
