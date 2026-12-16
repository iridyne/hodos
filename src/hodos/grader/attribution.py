"""Discovery-only Mixed-Effects Confounder Error Attribution & Subgroup Diagnostics.

Absorbs DeSURVAE (Sadeghzadeh et al., MedIA 2026/2027, 10.1016/j.media.2026.104408) and
mABN Site-ICC decomposition (Delucchi et al., CBM 2025) strictly inside `Discovery Pool`:
  - Decomposes per-unit OOF Brier/residual error across Sites (`folds`) to quantify `residual_site_icc`.
  - Fits site-demeaned (fixed-effects / within-site) linear error attribution with subject-cluster-robust
    standard errors (`groups`) on missingness burden and optional `C_<name>` audit covariates,
    properly deducting absorbed site intercepts `k_eff` and dropping singleton sites (`n_s <= 1`).
  - Evaluates pre-declared `S_<name>` clinical subgroups (e.g. `S_early_stage` or site strata).
  - Emits ONLY aggregate statistical diagnostics and steering tags — zero patient-level values ever leave Grader.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def _one_way_random_effects_icc(values: np.ndarray, site_ids: np.ndarray) -> float:
    """ANOVA / moment estimator of intra-class correlation (ICC) of OOF errors across clinical sites/folds."""
    v = np.asarray(values, dtype=np.float64)
    g = np.asarray(site_ids)
    uniq = np.unique(g)
    k = len(uniq)
    n = len(v)
    if k < 2 or n <= k:
        return 0.0
    grand_mean = float(np.mean(v))
    ss_between = 0.0
    ss_within = 0.0
    sum_n2 = 0.0
    for s in uniq:
        sub = v[g == s]
        ns = len(sub)
        if ns == 0:
            continue
        m_s = float(np.mean(sub))
        ss_between += ns * ((m_s - grand_mean) ** 2)
        ss_within += float(np.sum((sub - m_s) ** 2))
        sum_n2 += float(ns * ns)

    ms_between = ss_between / max(k - 1, 1)
    ms_within = ss_within / max(n - k, 1)
    n0 = (n - (sum_n2 / n)) / max(k - 1, 1)
    if n0 <= 1e-9:
        return 0.0
    sigma2_site = max(0.0, (ms_between - ms_within) / n0)
    denom = sigma2_site + max(ms_within, 0.0)
    if denom <= 1e-12:
        return 0.0
    return float(np.clip(sigma2_site / denom, 0.0, 1.0))


def _within_site_cluster_ols_tstats(
    errors: np.ndarray,
    X_cov: np.ndarray,
    cov_names: list[str],
    sites: np.ndarray,
    clusters: np.ndarray,
) -> dict[str, dict[str, float]]:
    """Within-site (site-intercept absorbed) regression of OOF error on covariates with Liang-Zeger cluster SE."""
    # Filter out degenerate singleton sites (n_s <= 1) where within-site demeaning collapses identically to 0
    site_vals, site_counts = np.unique(sites, return_counts=True)
    valid_sites = set(site_vals[site_counts >= 2].tolist())
    if not valid_sites:
        return {}
    keep_rows = np.isin(sites, list(valid_sites))
    y_raw = np.asarray(errors, dtype=np.float64)[keep_rows].copy()
    X_raw = np.asarray(X_cov, dtype=np.float64)[keep_rows].copy()
    s_eff = np.asarray(sites)[keep_rows]
    c_eff = np.asarray(clusters)[keep_rows]

    n_eff, p = X_raw.shape
    k_eff = len(valid_sites)
    if n_eff < max(20, k_eff + p + 5) or p == 0:
        return {}

    keep_cols: list[int] = []
    clean_names: list[str] = []
    for j in range(p):
        col = X_raw[:, j]
        med = float(np.nanmedian(col)) if np.isfinite(col).any() else 0.0
        col_i = np.where(np.isfinite(col), col, med)
        sd = float(np.std(col_i))
        if sd > 1e-8:
            X_raw[:, j] = (col_i - float(np.mean(col_i))) / sd
            keep_cols.append(j)
            clean_names.append(cov_names[j])

    if not keep_cols:
        return {}
    X_use = X_raw[:, keep_cols]
    y_dm = y_raw

    # Absorb k_eff site intercepts
    for s in valid_sites:
        mask = s_eff == s
        y_dm[mask] -= float(np.mean(y_dm[mask]))
        X_use[mask] -= np.mean(X_use[mask], axis=0, keepdims=True)

    m = X_use.shape[1]
    resid_dof = n_eff - k_eff - m
    uniq_clusters, inv_idx = np.unique(c_eff, return_inverse=True)
    g_eff = len(uniq_clusters)
    if resid_dof < 5 or g_eff <= m + 1:
        return {}

    xtx = X_use.T @ X_use + 1e-6 * np.eye(m)
    try:
        xtx_inv = np.linalg.inv(xtx)
    except np.linalg.LinAlgError:
        return {}

    beta = xtx_inv @ (X_use.T @ y_dm)
    resid = y_dm - X_use @ beta

    xe = X_use * resid[:, None]
    cluster_scores = np.zeros((g_eff, m), dtype=np.float64)
    np.add.at(cluster_scores, inv_idx, xe)
    meat = cluster_scores.T @ cluster_scores
    dof_scale = (g_eff / max(g_eff - 1, 1)) * ((n_eff - 1) / max(resid_dof, 1))
    cov_beta = dof_scale * (xtx_inv @ meat @ xtx_inv)
    se = np.sqrt(np.maximum(np.diag(cov_beta), 1e-14))
    t_vals = beta / se

    out: dict[str, dict[str, float]] = {}
    for idx, name in enumerate(clean_names):
        out[name] = {
            "std_coef": round(float(beta[idx]), 6),
            "cluster_se": round(float(se[idx]), 6),
            "t_stat": round(float(t_vals[idx]), 3),
        }
    return out


def compute_discovery_confounder_attribution(
    *,
    unit_errors: np.ndarray,
    primary_y: np.ndarray,
    primary_scores: np.ndarray,
    bank: dict[str, np.ndarray],
    declared_modalities: list[str],
    folds: np.ndarray,
    groups: np.ndarray,
    cross_modality_cka: dict[str, float] | None = None,
    discrimination_fn: Any | None = None,
) -> dict[str, Any]:
    """Produce aggregate-only confounder attribution & subgroup envelope diagnostics on Discovery OOF."""
    errs = np.asarray(unit_errors, dtype=np.float64)
    finite_mask = np.isfinite(errs)
    if int(np.sum(finite_mask)) < 20:
        return {"residual_site_icc": 0.0, "covariate_effects": {}, "subgroups": {}, "steering_tags": []}

    errs_f = errs[finite_mask]
    folds_f = np.asarray(folds)[finite_mask]
    groups_f = np.asarray(groups)[finite_mask]

    site_icc = _one_way_random_effects_icc(errs_f, folds_f)

    miss_fracs = []
    for m in declared_modalities:
        raw_m = np.asarray(bank[f"X_{m}"])[finite_mask]
        if raw_m.ndim == 1 and raw_m.dtype.kind in {"U", "S"}:
            miss_fracs.append(np.asarray([0.0 if bool(x) else 1.0 for x in raw_m.tolist()], dtype=np.float64))
        else:
            arr = np.asarray(raw_m, dtype=np.float64)
            flat = arr.reshape(arr.shape[0], -1)
            miss_fracs.append(np.mean(np.isnan(flat), axis=1))
    miss_burden = np.mean(np.vstack(miss_fracs), axis=0) if miss_fracs else np.zeros(len(errs_f))

    cov_cols = [miss_burden]
    cov_names = ["missingness_burden"]
    for k in sorted(bank.keys()):
        if k.startswith("C_"):
            c_arr = np.asarray(bank[k], dtype=np.float64)[finite_mask].reshape(-1)
            if len(c_arr) == len(errs_f):
                cov_cols.append(c_arr)
                cov_names.append(k[2:])

    X_cov = np.column_stack(cov_cols)
    cov_effects = _within_site_cluster_ols_tstats(errs_f, X_cov, cov_names, folds_f, groups_f)

    subgroups_report: dict[str, dict[str, Any]] = {}
    steering_tags: list[str] = []
    overall_err = float(np.mean(errs_f))
    overall_disc = None
    if discrimination_fn is not None:
        try:
            overall_disc = float(discrimination_fn(finite_mask))
        except Exception:
            overall_disc = None

    for k in sorted(bank.keys()):
        if not k.startswith("S_"):
            continue
        s_name = k[2:]
        s_mask_full = (np.asarray(bank[k]).reshape(-1) == 1) & finite_mask
        n_sub = int(np.sum(s_mask_full))
        if n_sub < 15:
            continue
        sub_err = float(np.mean(errs[s_mask_full]))
        sub_disc = None
        if discrimination_fn is not None:
            try:
                val = float(discrimination_fn(s_mask_full))
                if np.isfinite(val):
                    sub_disc = round(val, 4)
            except Exception:
                sub_disc = None
        err_ratio = sub_err / max(overall_err, 1e-8)
        subgroups_report[s_name] = {
            "n_units": n_sub,
            "mean_error": round(sub_err, 5),
            "error_ratio_vs_cohort": round(err_ratio, 3),
            "discrimination": sub_disc,
        }
        if err_ratio >= 1.25 or (
            sub_disc is not None and overall_disc is not None and np.isfinite(overall_disc) and (overall_disc - sub_disc) >= 0.04
        ):
            steering_tags.append(f"SUBGROUP_UNDERFIT:{s_name}")

    miss_t = float(cov_effects.get("missingness_burden", {}).get("t_stat", 0.0))
    if miss_t >= 2.3:
        steering_tags.append("HIGH_MISSINGNESS_ERROR_DRIFT")
    if site_icc >= 0.03:
        steering_tags.append("SITE_RESIDUAL_CLUSTERING")
    if cross_modality_cka:
        max_cka = max((float(v) for v in cross_modality_cka.values()), default=0.0)
        if max_cka >= 0.35:
            steering_tags.append("HIGH_MODALITY_REDUNDANCY")

    return {
        "residual_site_icc": round(site_icc, 5),
        "covariate_effects": cov_effects,
        "subgroups": subgroups_report,
        "steering_tags": sorted(set(steering_tags)),
    }
