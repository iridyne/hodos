"""Standalone statistical primitives adapter: delegates to `Kanon` (`shared.*`) if installed, else built-in pure numpy/scipy/sklearn.

Ensures `Hodos` runs 100% standalone for public GitHub / DeepSeek Harness users with zero private dependencies
while preserving seamless interoperability with companion `Kanon` primitives when installed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Iterator, Mapping, Sequence

import numpy as np
from scipy.stats import norm
from sklearn.metrics import average_precision_score, roc_auc_score


@dataclass(frozen=True)
class _LeakageReport:
    ok: bool
    message: str = "OK"

    def summary(self) -> str:
        return self.message


@dataclass(frozen=True)
class _ScaleVerdict:
    verdict: str
    epv: float | None = None


@dataclass(frozen=True)
class _BootstrapResult:
    metric: str
    point: float
    ci_low: float
    ci_high: float
    ci_level: float
    method: str
    n_boot: int
    n_valid: int
    n_obs: int
    n_clusters: int
    resampling_unit: str
    seed: int
    warnings: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "metric": self.metric,
            "value": self.point,
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
            "ci_level": self.ci_level,
            "ci_method": self.method,
            "n_boot": self.n_boot,
            "n_boot_valid": self.n_valid,
            "n_obs": self.n_obs,
            "n_clusters": self.n_clusters,
            "resampling_unit": self.resampling_unit,
            "seed": self.seed,
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class _PairedResult:
    metric: str
    point_a: float
    point_b: float
    diff: float
    ci_low: float
    ci_high: float
    ci_level: float
    p_value: float
    n_boot: int
    n_valid: int
    n_obs: int
    n_clusters: int
    resampling_unit: str
    seed: int
    warnings: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "metric": self.metric,
            "value_a": self.point_a,
            "value_b": self.point_b,
            "difference": self.diff,
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
            "ci_level": self.ci_level,
            "p_value": self.p_value,
            "n_boot": self.n_boot,
            "n_boot_valid": self.n_valid,
            "n_obs": self.n_obs,
            "n_clusters": self.n_clusters,
            "resampling_unit": self.resampling_unit,
            "seed": self.seed,
            "warnings": list(self.warnings),
        }


def assert_group_disjoint_folds(units: Any, groups: Any, folds: Any) -> Any:
    try:
        from shared.contract.leakage import assert_group_disjoint_folds as _k_fn

        return _k_fn(units, groups, folds)
    except ImportError:
        pass
    g_arr = np.asarray(groups)
    f_arr = np.asarray(folds)
    u_arr = np.asarray(units)
    if not (len(u_arr) == len(g_arr) == len(f_arr)):
        return _LeakageReport(ok=False, message="units/groups/folds length mismatch")
    seen: dict[Any, Any] = {}
    bad_groups: list[Any] = []
    for g, f in zip(g_arr.tolist(), f_arr.tolist()):
        if g in seen and seen[g] != f:
            bad_groups.append(g)
        else:
            seen[g] = f
    if bad_groups:
        return _LeakageReport(ok=False, message=f"{len(set(bad_groups))} subject groups span multiple folds")
    return _LeakageReport(ok=True, message="group_disjoint_folds OK")


def min_scale_check(
    minimum_scale: Mapping[str, Any],
    *,
    family: str,
    n: int | None = None,
    events: int | None = None,
    n_params: int | None = None,
) -> Any:
    try:
        from shared.evidence.sample_size import min_scale_check as _k_fn

        return _k_fn(minimum_scale, family=family, n=n, events=events, n_params=n_params)
    except ImportError:
        pass
    _ = family, n
    if events is None or n_params is None or n_params <= 0:
        return _ScaleVerdict(verdict="undetermined", epv=None)
    epv = float(events) / float(n_params)
    adeq = minimum_scale.get("adequate", {})
    marg = minimum_scale.get("marginal", {})
    if epv >= float(adeq.get("epv_min", 10.0)) and events >= int(adeq.get("events_min", 100)):
        return _ScaleVerdict(verdict="adequate", epv=epv)
    if epv >= float(marg.get("epv_min", 5.0)) and events >= int(marg.get("events_min", 40)):
        return _ScaleVerdict(verdict="marginal", epv=epv)
    return _ScaleVerdict(verdict="inadequate", epv=epv)


def auroc(y: Any, y_hat: Any) -> float:
    try:
        from shared.evidence.metrics import auroc as _k_fn

        return float(_k_fn(y, y_hat))
    except ImportError:
        pass
    y_a = np.asarray(y, dtype=np.int64)
    p_a = np.asarray(y_hat, dtype=np.float64)
    if len(np.unique(y_a)) < 2:
        return float("nan")
    return float(roc_auc_score(y_a, p_a))


def auprc(y: Any, y_hat: Any) -> float:
    try:
        from shared.evidence.metrics import auprc as _k_fn

        return float(_k_fn(y, y_hat))
    except ImportError:
        pass
    y_a = np.asarray(y, dtype=np.int64)
    p_a = np.asarray(y_hat, dtype=np.float64)
    if len(np.unique(y_a)) < 2:
        return float("nan")
    return float(average_precision_score(y_a, p_a))


def brier_score(y: Any, y_hat: Any) -> float:
    try:
        from shared.evidence.metrics import brier_score as _k_fn

        return float(_k_fn(y, y_hat))
    except ImportError:
        pass
    y_a = np.asarray(y, dtype=np.float64)
    p_a = np.asarray(y_hat, dtype=np.float64)
    return float(np.mean((y_a - p_a) ** 2))


def _fit_logistic_cal(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    y_f = np.asarray(y, dtype=np.float64)
    p_c = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    lo = np.log(p_c / (1.0 - p_c))
    if len(np.unique(y_f)) < 2 or float(np.std(lo)) <= 1e-8:
        return float("nan"), float("nan")
    X = np.column_stack([np.ones(len(y_f)), lo])
    beta = np.array([0.0, 1.0], dtype=np.float64)
    for _ in range(25):
        eta = np.clip(X @ beta, -20.0, 20.0)
        mu = 1.0 / (1.0 + np.exp(-eta))
        w = np.maximum(mu * (1.0 - mu), 1e-10)
        grad = X.T @ (y_f - mu)
        hess = X.T @ (X * w[:, None]) + 1e-8 * np.eye(2)
        try:
            step = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            break
        beta = beta + step
        if float(np.max(np.abs(step))) < 1e-7:
            break
    return float(beta[0]), float(beta[1])


def calibration_slope(y: Any, y_hat: Any) -> float:
    try:
        from shared.evidence.metrics import calibration_slope as _k_fn

        return float(_k_fn(y, y_hat))
    except ImportError:
        pass
    _, slope = _fit_logistic_cal(np.asarray(y), np.asarray(y_hat))
    return slope


def calibration_intercept(y: Any, y_hat: Any) -> float:
    try:
        from shared.evidence.metrics import calibration_intercept as _k_fn

        return float(_k_fn(y, y_hat))
    except ImportError:
        pass
    y_f = np.asarray(y, dtype=np.float64)
    p_c = np.clip(np.asarray(y_hat, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    lo = np.log(p_c / (1.0 - p_c))
    if len(np.unique(y_f)) < 2:
        return float("nan")
    alpha = 0.0
    for _ in range(25):
        eta = np.clip(alpha + lo, -20.0, 20.0)
        mu = 1.0 / (1.0 + np.exp(-eta))
        w = np.maximum(mu * (1.0 - mu), 1e-10)
        step = float(np.sum(y_f - mu) / (np.sum(w) + 1e-8))
        alpha += step
        if abs(step) < 1e-7:
            break
    return float(alpha)


def decision_curve(y: Any, y_hat: Any, thresholds: Sequence[float] | np.ndarray) -> dict[str, np.ndarray]:
    try:
        from shared.evidence.metrics import decision_curve as _k_fn

        return _k_fn(y, y_hat, thresholds)
    except ImportError:
        pass
    y_a = np.asarray(y, dtype=np.int64)
    p_a = np.asarray(y_hat, dtype=np.float64)
    thrs = np.asarray(thresholds, dtype=np.float64)
    n = float(len(y_a))
    prev = float(np.mean(y_a)) if n > 0 else 0.0
    nb_m = np.full(len(thrs), np.nan, dtype=np.float64)
    nb_all = np.full(len(thrs), np.nan, dtype=np.float64)
    nb_none = np.zeros(len(thrs), dtype=np.float64)
    for i, pt in enumerate(thrs):
        if pt < 0.0 or pt >= 1.0 or n <= 0:
            continue
        pred = p_a >= pt
        tp = float(np.sum(pred & (y_a == 1)))
        fp = float(np.sum(pred & (y_a == 0)))
        odds = pt / (1.0 - pt) if pt > 0.0 else 0.0
        nb_m[i] = (tp / n) - (fp / n) * odds
        nb_all[i] = prev - (1.0 - prev) * odds
    return {"thresholds": thrs, "model": nb_m, "treat_all": nb_all, "treat_none": nb_none}


def _midrank(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    n = len(x)
    r = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and xs[j + 1] == xs[i]:
            j += 1
        r[i : j + 1] = 0.5 * (i + j) + 1.0
        i = j + 1
    out = np.empty(n, dtype=np.float64)
    out[order] = r
    return out


def delong_paired_auc_p_value(y: Any, p_a: Any, p_b: Any) -> float:
    try:
        from shared.evidence.stats import delong_paired_auc_p_value as _k_fn

        return float(_k_fn(y, p_a, p_b))
    except ImportError:
        pass
    y_i = np.asarray(y, dtype=np.int64)
    a = np.asarray(p_a, dtype=np.float64)
    b = np.asarray(p_b, dtype=np.float64)
    pos = y_i == 1
    neg = y_i == 0
    m, n = int(np.sum(pos)), int(np.sum(neg))
    if m < 2 or n < 2:
        return float("nan")

    def _placements(scores: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        s_pos = scores[pos]
        s_neg = scores[neg]
        all_r = _midrank(np.concatenate([s_pos, s_neg]))
        r_pos = _midrank(s_pos)
        r_neg = _midrank(s_neg)
        v10 = (all_r[:m] - r_pos) / float(n)
        v01 = 1.0 - (all_r[m:] - r_neg) / float(m)
        return float(np.mean(v10)), v10, v01

    auc_a, v10_a, v01_a = _placements(a)
    auc_b, v10_b, v01_b = _placements(b)
    d10 = v10_a - v10_b
    d01 = v01_a - v01_b
    var_diff = float(np.var(d10, ddof=1) / m + np.var(d01, ddof=1) / n)
    if var_diff <= 1e-15:
        return 1.0
    z = (auc_a - auc_b) / math.sqrt(var_diff)
    return float(2.0 * norm.sf(abs(z)))


def cluster_bootstrap_indices(
    resampling_unit: Sequence | np.ndarray | None,
    *,
    n_obs: int,
    n_boot: int,
    seed: int,
) -> Iterator[np.ndarray]:
    try:
        from shared.evidence.resample import cluster_bootstrap_indices as _k_fn

        yield from _k_fn(resampling_unit, n_obs=n_obs, n_boot=n_boot, seed=seed)
        return
    except ImportError:
        pass
    units = np.asarray(resampling_unit) if resampling_unit is not None else np.arange(n_obs)
    uniq, inv = np.unique(units, return_inverse=True)
    members = [np.flatnonzero(inv == k) for k in range(len(uniq))]
    n_clusters = len(members)
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        picked = rng.integers(0, n_clusters, size=n_clusters)
        yield np.concatenate([members[k] for k in picked])


def _metric_fn_by_name(name: str):
    if name == "auroc":
        return auroc
    if name == "auprc":
        return auprc
    if name == "brier_score":
        return brier_score
    raise ValueError(f"Unsupported metric `{name}`")


def bootstrap_metric(
    y: Any,
    y_hat: Any,
    metric: str = "auroc",
    *,
    resampling_unit: Any = None,
    resampling_unit_name: str = "subject_id",
    n_boot: int = 2000,
    seed: int = 42,
    ci_level: float = 0.95,
) -> Any:
    try:
        from shared.evidence.stats import bootstrap_metric as _k_fn

        return _k_fn(
            y,
            y_hat,
            metric,
            resampling_unit=resampling_unit,
            resampling_unit_name=resampling_unit_name,
            n_boot=n_boot,
            seed=seed,
            ci_level=ci_level,
        )
    except ImportError:
        pass
    y_a = np.asarray(y)
    p_a = np.asarray(y_hat, dtype=np.float64)
    fn = _metric_fn_by_name(metric)
    pt = float(fn(y_a, p_a))
    units = np.asarray(resampling_unit) if resampling_unit is not None else np.arange(len(y_a))
    n_clusters = int(len(np.unique(units)))
    draws = []
    for idx in cluster_bootstrap_indices(units, n_obs=len(y_a), n_boot=n_boot, seed=seed):
        v = float(fn(y_a[idx], p_a[idx]))
        if math.isfinite(v):
            draws.append(v)
    alpha = (1.0 - ci_level) / 2.0
    lo = float(np.quantile(draws, alpha)) if len(draws) >= 2 else float("nan")
    hi = float(np.quantile(draws, 1.0 - alpha)) if len(draws) >= 2 else float("nan")
    return _BootstrapResult(
        metric=metric,
        point=pt,
        ci_low=lo,
        ci_high=hi,
        ci_level=ci_level,
        method="bootstrap_percentile",
        n_boot=n_boot,
        n_valid=len(draws),
        n_obs=len(y_a),
        n_clusters=n_clusters,
        resampling_unit=resampling_unit_name,
        seed=seed,
    )


def paired_bootstrap(
    y: Any,
    y_hat_a: Any,
    y_hat_b: Any,
    metric: str = "auroc",
    *,
    resampling_unit: Any = None,
    resampling_unit_name: str = "subject_id",
    n_boot: int = 2000,
    seed: int = 42,
    ci_level: float = 0.95,
) -> Any:
    try:
        from shared.evidence.stats import paired_bootstrap as _k_fn

        return _k_fn(
            y,
            y_hat_a,
            y_hat_b,
            metric,
            resampling_unit=resampling_unit,
            resampling_unit_name=resampling_unit_name,
            n_boot=n_boot,
            seed=seed,
            ci_level=ci_level,
        )
    except ImportError:
        pass
    y_a = np.asarray(y)
    pa = np.asarray(y_hat_a, dtype=np.float64)
    pb = np.asarray(y_hat_b, dtype=np.float64)
    fn = _metric_fn_by_name(metric)
    pt_a, pt_b = float(fn(y_a, pa)), float(fn(y_a, pb))
    diff = pt_a - pt_b
    units = np.asarray(resampling_unit) if resampling_unit is not None else np.arange(len(y_a))
    n_clusters = int(len(np.unique(units)))
    draws = []
    for idx in cluster_bootstrap_indices(units, n_obs=len(y_a), n_boot=n_boot, seed=seed):
        va, vb = float(fn(y_a[idx], pa[idx])), float(fn(y_a[idx], pb[idx]))
        if math.isfinite(va) and math.isfinite(vb):
            draws.append(va - vb)
    arr_d = np.asarray(draws, dtype=np.float64)
    alpha = (1.0 - ci_level) / 2.0
    lo = float(np.quantile(arr_d, alpha)) if len(arr_d) >= 2 else float("nan")
    hi = float(np.quantile(arr_d, 1.0 - alpha)) if len(arr_d) >= 2 else float("nan")
    if len(arr_d) >= 2:
        p_lt = float(np.mean(arr_d < 0))
        p_gt = float(np.mean(arr_d > 0))
        p_eq = float(np.mean(arr_d == 0))
        p_val = min(1.0, 2.0 * min(p_lt + 0.5 * p_eq, p_gt + 0.5 * p_eq))
    else:
        p_val = float("nan")
    return _PairedResult(
        metric=metric,
        point_a=pt_a,
        point_b=pt_b,
        diff=diff,
        ci_low=lo,
        ci_high=hi,
        ci_level=ci_level,
        p_value=p_val,
        n_boot=n_boot,
        n_valid=len(arr_d),
        n_obs=len(y_a),
        n_clusters=n_clusters,
        resampling_unit=resampling_unit_name,
        seed=seed,
    )


def c_index(time: Any, event: Any, risk_score: Any) -> float:
    try:
        from shared.evidence.survival import c_index as _k_fn

        return float(_k_fn(time, event, risk_score))
    except ImportError:
        pass
    t = np.asarray(time, dtype=np.float64)
    e = np.asarray(event, dtype=np.int64)
    r = np.asarray(risk_score, dtype=np.float64)
    ev_idx = np.flatnonzero(e == 1)
    conc, disc, tied = 0.0, 0.0, 0.0
    for i in ev_idx:
        comp = (t > t[i]) | ((t == t[i]) & (e == 0))
        comp[i] = False
        if not np.any(comp):
            continue
        ri = r[i]
        rj = r[comp]
        conc += float(np.sum(ri > rj))
        disc += float(np.sum(ri < rj))
        tied += float(np.sum(ri == rj))
    tot = conc + disc + tied
    return float((conc + 0.5 * tied) / tot) if tot > 0 else float("nan")


def check_risk_direction(time: Any, event: Any, risk_score: Any, *, declared_direction: str) -> dict[str, Any]:
    try:
        from shared.evidence.survival import check_risk_direction as _k_fn

        return _k_fn(time, event, risk_score, declared_direction=declared_direction)
    except ImportError:
        pass
    r = np.asarray(risk_score, dtype=np.float64)
    oriented = r if declared_direction == "higher_is_higher_risk" else -r
    c = c_index(time, event, oriented)
    return {
        "declared_direction": declared_direction,
        "c_index_as_declared": c,
        "c_index_if_flipped": (1.0 - c) if math.isfinite(c) else float("nan"),
        "flipped_suspected": bool(math.isfinite(c) and c < 0.45),
    }


def _km_surv_at(time_arr: np.ndarray, event_arr: np.ndarray, horizon: float) -> float:
    order = np.argsort(time_arr, kind="mergesort")
    t_s = time_arr[order]
    e_s = event_arr[order]
    surv = 1.0
    n = len(t_s)
    i = 0
    while i < n and t_s[i] <= horizon:
        j = i
        while j + 1 < n and t_s[j + 1] == t_s[i]:
            j += 1
        d = int(np.sum(e_s[i : j + 1]))
        if d > 0:
            at_risk = n - i
            if at_risk > 0:
                surv *= 1.0 - d / float(at_risk)
        i = j + 1
    return float(surv)


def calibration_at_horizon(
    time: Any, event: Any, surv_prob: Any, *, horizon: float, n_groups: int = 4
) -> dict[str, Any]:
    try:
        from shared.evidence.survival import calibration_at_horizon as _k_fn

        return _k_fn(time, event, surv_prob, horizon=horizon, n_groups=n_groups)
    except ImportError:
        pass
    t = np.asarray(time, dtype=np.float64)
    e = np.asarray(event, dtype=np.int64)
    p = np.asarray(surv_prob, dtype=np.float64)
    n_at_risk = int(np.sum(t >= horizon))
    qs = np.quantile(p, np.linspace(0.0, 1.0, n_groups + 1))
    diffs = []
    for k in range(n_groups):
        mask = (p >= qs[k]) & (p <= qs[k + 1] if k == n_groups - 1 else p < qs[k + 1])
        if int(np.sum(mask)) >= 5:
            obs = _km_surv_at(t[mask], e[mask], horizon)
            diffs.append(abs(float(np.mean(p[mask])) - obs))
    return {
        "horizon": float(horizon),
        "at_risk_at_horizon": n_at_risk,
        "max_abs_difference": max(diffs) if diffs else float("nan"),
        "usable": bool(n_at_risk >= 20),
    }


def followup_hard_rules(
    time: Any, event: Any, *, horizons: Sequence[float], min_at_risk: int = 20, max_censoring_rate: float = 0.8
) -> dict[str, Any]:
    try:
        from shared.evidence.survival import followup_hard_rules as _k_fn

        return _k_fn(time, event, horizons=horizons, min_at_risk=min_at_risk, max_censoring_rate=max_censoring_rate)
    except ImportError:
        pass
    t = np.asarray(time, dtype=np.float64)
    e = np.asarray(event, dtype=np.int64)
    cens_rate = float(np.mean(e == 0))
    # Reverse-KM median follow-up
    c_ind = (e == 0).astype(np.int64)
    order = np.argsort(t, kind="mergesort")
    t_s, c_s = t[order], c_ind[order]
    surv, med_fu = 1.0, float(np.median(t))
    n = len(t_s)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and t_s[j + 1] == t_s[i]:
            j += 1
        d = int(np.sum(c_s[i : j + 1]))
        if d > 0:
            surv *= 1.0 - d / float(max(1, n - i))
            if surv <= 0.5:
                med_fu = float(t_s[i])
                break
        i = j + 1

    checks = [{"rule": "censoring_rate", "passed": bool(cens_rate <= max_censoring_rate)}]
    for h in horizons:
        n_ar = int(np.sum(t >= float(h)))
        checks.append({"rule": f"at_risk_at_{float(h):g}", "passed": bool(n_ar >= min_at_risk)})
    return {
        "median_followup": {"median_followup": round(med_fu, 2)},
        "horizons": [float(h) for h in horizons],
        "checks": checks,
        "all_passed": all(c["passed"] for c in checks),
        "failed": [c["rule"] for c in checks if not c["passed"]],
    }
