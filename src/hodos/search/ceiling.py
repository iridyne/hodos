"""First-Principles Data Ceiling Monitor (`CeilingMonitor`) & Safe Anytime-Valid Futility Stopping Meter.

Grounded in:
  - Hanley & McNeil (1982) + Nadeau & Bengio (MLJ 2003) paired ROC-AUC power & fold-overlap correction (Δ_MDE).
  - Cross-family OOF Spearman convergence & average-rank ensemble residual gain (Δ_ens, binary & survival/competing_risk).
  - Renggli et al. (NeurIPS 2021 FeeBee) subject-grouped kNN local label-overlap proxy in OOF logit space.
  - Ramdas et al. (Stat. Sci. 2023) & Grünwald et al. (JRSS-B 2024) safe anytime-valid sequential futility e-process.

Operates strictly on Discovery OOF receipts (NEVER touches Locked Confirmation data).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr

from hodos.spec import SearchSpec
from hodos.store import FrontierStore


def compute_paired_auc_mde(
    *,
    n_subjects: int,
    n_events: int,
    best_auc: float,
    mean_cross_corr: float = 0.85,
    n_folds: int = 5,
    power_z: float = 0.8416,
    alpha_z: float = 1.96,
) -> float:
    """80%-power Minimum Detectable ΔAUC with Hanley-McNeil SE, paired correlation, and Nadeau-Bengio fold inflation."""
    a = float(np.clip(best_auc, 0.52, 0.985))
    n1 = max(5, int(n_events))
    n0 = max(5, int(n_subjects) - n1)
    q1 = a / (2.0 - a)
    q2 = (2.0 * a * a) / (1.0 + a)
    var_a = (a * (1.0 - a) + (n1 - 1) * (q1 - a * a) + (n0 - 1) * (q2 - a * a)) / float(n1 * n0)
    var_a = max(var_a, 1e-7)
    rho = float(np.clip(mean_cross_corr, 0.30, 0.96))
    nb_inflate = math.sqrt(1.0 + 0.35 / max(1.0, float(n_folds) - 1.0))
    se_diff = math.sqrt(max(2.0 * var_a * (1.0 - rho), 1e-8)) * nb_inflate
    return float((alpha_z + power_z) * se_diff)


def _avg_fractional_ranks(values: np.ndarray) -> np.ndarray:
    """Tie-safe average fractional ranks in (0, 1) (never breaks ties arbitrarily)."""
    v = np.asarray(values, dtype=np.float64)
    n = len(v)
    if n == 0:
        return v
    order = np.argsort(v, kind="mergesort")
    sv = v[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sv[j + 1] == sv[i]:
            j += 1
        ranks[i : j + 1] = ((i + j) / 2.0 + 0.5) / n
        i = j + 1
    out = np.empty(n, dtype=np.float64)
    out[order] = ranks
    return out


def _safe_binary_auroc(y: np.ndarray, scores: np.ndarray) -> float:
    y_i = np.asarray(y, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    pos = s[y_i == 1]
    neg = s[y_i == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    ranks = _avg_fractional_ranks(s) * len(s)
    r_pos = float(np.sum(ranks[y_i == 1]))
    u = r_pos - len(pos) * (len(pos) + 1) / 2.0
    return float(u / (len(pos) * len(neg)))


def _safe_survival_c_index(time_arr: np.ndarray, event_arr: np.ndarray, scores: np.ndarray) -> float:
    t = np.asarray(time_arr, dtype=np.float64)
    e = np.asarray(event_arr, dtype=np.int64)
    r = np.asarray(scores, dtype=np.float64)
    ev_idx = np.flatnonzero(e == 1)
    num, den = 0.0, 0.0
    for i in ev_idx:
        comp = t > t[i]
        if not np.any(comp):
            continue
        ri = r[i]
        rj = r[comp]
        num += float(np.sum(ri > rj) + 0.5 * np.sum(ri == rj))
        den += float(len(rj))
    return float(num / den) if den > 0 else float("nan")


def _canonical_family_key(row: dict[str, Any]) -> str:
    """Group evaluations by genuinely distinct modeling family (prevents identical-seed L3 lanes inflating family count)."""
    tier = str(row.get("execution_tier") or "l1").lower()
    bb = str(row.get("backbone_family") or "unknown").lower()
    if tier == "l3" and bb.startswith("l3_lane_"):
        return "l3:worktree_neural"
    return f"{tier}:{bb}"


def _compute_subject_grouped_knn_overlap(
    *,
    y_bin: np.ndarray,
    groups: np.ndarray,
    oof_vectors: list[np.ndarray],
    k_neighbors: int = 7,
) -> dict[str, Any]:
    """Subject-grouped kNN local label-overlap proxy in low-dimensional OOF logit space (FeeBee-inspired)."""
    if not oof_vectors or len(y_bin) < 20:
        return {
            "knn_ber_lower_bound": None,
            "knn_oof_local_overlap_proxy": None,
            "knn_opposite_outcome_rate": None,
            "k_neighbors": k_neighbors,
        }

    cols = []
    for vec in oof_vectors[:4]:
        v = np.asarray(vec, dtype=np.float64)
        if np.min(v) >= 0.0 and np.max(v) <= 1.0:
            vc = np.clip(v, 1e-4, 1.0 - 1e-4)
            z = np.log(vc / (1.0 - vc))
        else:
            z = v
        sd = float(np.std(z))
        cols.append((z - float(np.mean(z))) / (sd if sd > 1e-8 else 1.0))

    Z = np.column_stack(cols)
    g_arr = np.asarray(groups)
    y_arr = np.asarray(y_bin, dtype=np.float64)
    n = len(y_arr)
    k_eff = max(3, min(k_neighbors, n // 5))

    local_min_err = []
    local_disagree = []
    for i in range(n):
        other = np.flatnonzero(g_arr != g_arr[i])
        if len(other) < k_eff:
            continue
        dists = np.sum((Z[other] - Z[i]) ** 2, axis=1)
        nn_idx = other[np.argpartition(dists, k_eff - 1)[:k_eff]]
        p_nn = float(np.mean(y_arr[nn_idx]))
        local_min_err.append(min(p_nn, 1.0 - p_nn))
        local_disagree.append(abs(y_arr[i] - p_nn))

    if not local_min_err:
        return {
            "knn_ber_lower_bound": None,
            "knn_oof_local_overlap_proxy": None,
            "knn_opposite_outcome_rate": None,
            "k_neighbors": k_eff,
        }

    overlap_proxy = float(np.mean(local_min_err))
    opp_rate = float(np.mean(local_disagree))
    return {
        "knn_ber_lower_bound": round(overlap_proxy, 4),
        "knn_oof_local_overlap_proxy": round(overlap_proxy, 4),
        "knn_opposite_outcome_rate": round(opp_rate, 4),
        "k_neighbors": int(k_eff),
    }


def _anytime_valid_futility_e_process(
    *,
    nonneg_frontier_gains: list[float],
    delta_mde: float,
    alpha_fut: float = 0.10,
) -> dict[str, Any]:
    """Safe anytime-valid futility e-process E_t^fut testing H1 (true gain >= 0.5*Δ_MDE) against futility (g <= 0).

    For each non-pruned frontier-attempt increment g_i >= 0, uses the reverse Gaussian likelihood ratio:
        E_t^fut = prod_{i=1..t} exp( (0.5 * mu_alt^2 - mu_alt * g_i) / sigma^2 )
    Under H1: E[g_i] >= mu_alt (sub-Gaussian(sigma)), E[E_t^fut] <= 1 at EVERY stopping time (Ville's inequality).
    Thus E_t^fut >= 1 / alpha_fut (default 10.0) provides anytime-valid evidence that remaining gain < 0.5*Δ_MDE.
    """
    if not nonneg_frontier_gains:
        return {
            "futility_e_value": 1.0,
            "e_value_remaining_gain": 1.0,
            "futility_threshold": round(1.0 / alpha_fut, 2),
            "futility_triggered": False,
            "n_steps_audited": 0,
        }
    mu_alt = max(0.005, 0.5 * float(delta_mde))
    sigma = max(0.008, 0.65 * float(delta_mde))
    log_e_fut = 0.0
    for g in nonneg_frontier_gains:
        g_clipped = max(0.0, float(g))
        log_e_fut += (0.5 * mu_alt * mu_alt - mu_alt * g_clipped) / (sigma * sigma)
    log_e_fut = float(np.clip(log_e_fut, -20.0, 20.0))
    e_fut = float(math.exp(log_e_fut))
    thresh = 1.0 / max(alpha_fut, 1e-4)
    return {
        "futility_e_value": round(e_fut, 4),
        "e_value_remaining_gain": round(1.0 / max(e_fut, 1e-6), 4),
        "futility_threshold": round(thresh, 2),
        "futility_triggered": bool(len(nonneg_frontier_gains) >= 4 and e_fut >= thresh),
        "n_steps_audited": len(nonneg_frontier_gains),
        "tested_alt_gain_threshold": round(mu_alt, 4),
    }


def compute_ceiling_status(
    *,
    spec: SearchSpec,
    store: FrontierStore,
    private_receipts_dir: Path,
    bank: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Compute full First-Principles Data Ceiling & Stopping Audit strictly on Discovery pool artifacts."""
    rows = store.list_nodes_with_evals()
    interlock = store.get_meta("interlock", {})
    n_subjects = int(interlock.get("n_groups") or interlock.get("n_samples") or 100)
    n_events = int(interlock.get("n_events_minority") or max(20, n_subjects // 3))
    n_folds = int(interlock.get("n_folds_or_sites") or 5)
    max_cap = int(interlock.get("max_evals_cap") or spec.max_evals)
    total_evals = store.count_real_evaluations()

    full_passed = [
        r
        for r in rows
        if r.get("hard_gates_passed") == 1
        and str(r.get("eval_scope") or "full") == "full"
        and r.get("auroc") is not None
    ]

    if not full_passed:
        mde_init = compute_paired_auc_mde(
            n_subjects=n_subjects, n_events=n_events, best_auc=0.70, mean_cross_corr=0.85, n_folds=n_folds
        )
        return {
            "status": "GREEN_CONTINUE_GRIND",
            "reason": "No passing full-K evaluations recorded yet; proceed with baseline discovery.",
            "n_passing_full_models": 0,
            "total_real_evals": total_evals,
            "max_evals_cap": max_cap,
            "delta_mde_80pct_power": round(mde_init, 4),
            "cross_family_convergence": {
                "n_distinct_families": 0,
                "min_spearman_corr": None,
                "mean_spearman_corr": None,
                "ensemble_residual_gain": None,
                "correlation_matrix": {},
            },
            "knn_ber_audit": {"knn_ber_lower_bound": None, "knn_oof_local_overlap_proxy": None, "knn_opposite_outcome_rate": None},
            "anytime_valid_meter": {"futility_e_value": 1.0, "e_value_remaining_gain": 1.0, "futility_triggered": False, "n_steps_audited": 0},
        }

    # Chronological running-best trajectory over non-pruned full-K frontier attempts
    non_pruned = [r for r in full_passed if r.get("status") != "PRUNED_NO_INCREMENTAL_GAIN"] or full_passed
    running_best: list[float] = []
    nonneg_gains: list[float] = []
    cur_best = -1.0
    for r in non_pruned:
        val = float(r["auroc"])
        if cur_best < 0.0:
            cur_best = val
        else:
            gain = max(0.0, val - cur_best)
            nonneg_gains.append(gain)
            if val > cur_best:
                cur_best = val
        running_best.append(cur_best)

    best_auc = float(max(float(r["auroc"]) for r in full_passed))
    tiers_seen = {str(r.get("execution_tier") or "l1").lower() for r in full_passed}
    highest_tier = "l3" if "l3" in tiers_seen else ("l2" if "l2" in tiers_seen else "l1")

    # Best representative per genuinely distinct heterogeneous model family
    fam_best: dict[str, dict[str, Any]] = {}
    for r in full_passed:
        fkey = _canonical_family_key(r)
        if fkey not in fam_best or float(r["auroc"]) > float(fam_best[fkey]["auroc"]):
            fam_best[fkey] = r

    # Load Discovery OOF arrays strictly from private_receipts_dir
    fam_oofs: dict[str, np.ndarray] = {}
    for fkey, r in fam_best.items():
        oof_f = private_receipts_dir / f"{r['node_id']}_oof.npz"
        if oof_f.is_file():
            with np.load(oof_f, allow_pickle=False) as z:
                key_use = "risk" if (spec.endpoint_type != "binary" and "risk" in z.files) else "probs"
                if key_use in z.files:
                    arr = np.asarray(z[key_use], dtype=np.float64)
                    if np.isfinite(arr).all():
                        fam_oofs[fkey] = arr

    fam_keys = sorted(fam_oofs.keys())
    corr_matrix: dict[str, float] = {}
    corr_vals: list[float] = []
    for i in range(len(fam_keys)):
        for j in range(i + 1, len(fam_keys)):
            k1, k2 = fam_keys[i], fam_keys[j]
            if len(fam_oofs[k1]) == len(fam_oofs[k2]) and len(fam_oofs[k1]) >= 10:
                rho, _ = spearmanr(fam_oofs[k1], fam_oofs[k2])
                if math.isfinite(float(rho)):
                    corr_matrix[f"{k1}__vs__{k2}"] = round(float(rho), 4)
                    corr_vals.append(float(rho))

    min_corr = float(min(corr_vals)) if corr_vals else None
    mean_corr = float(np.mean(corr_vals)) if corr_vals else 0.85

    if bank is None and spec.discovery_bank_path.is_file():
        with np.load(spec.discovery_bank_path, allow_pickle=False) as dl:
            bank = {k: np.asarray(dl[k]) for k in dl.files}

    ensemble_gain: float | None = None
    ensemble_disc: float | None = None
    knn_audit: dict[str, Any] = {"knn_ber_lower_bound": None, "knn_oof_local_overlap_proxy": None, "knn_opposite_outcome_rate": None}

    if bank is not None and fam_oofs:
        groups = np.asarray(bank["groups"])
        ordered_oofs = [fam_oofs[k] for k in sorted(fam_keys, key=lambda fk: -float(fam_best[fk]["auroc"]))]
        if spec.endpoint_type == "binary" and "y" in bank and len(ordered_oofs[0]) == len(bank["y"]):
            y_bin = np.asarray(bank["y"], dtype=np.int64)
            knn_audit = _compute_subject_grouped_knn_overlap(y_bin=y_bin, groups=groups, oof_vectors=ordered_oofs)
            if len(ordered_oofs) >= 2:
                rank_cols = [_avg_fractional_ranks(vec) for vec in ordered_oofs]
                ens_score = np.mean(np.column_stack(rank_cols), axis=1)
                ens_val = _safe_binary_auroc(y_bin, ens_score)
                indiv_vals = [_safe_binary_auroc(y_bin, v) for v in ordered_oofs]
                if math.isfinite(ens_val) and indiv_vals:
                    ensemble_disc = round(float(ens_val), 4)
                    ensemble_gain = round(float(ens_val - max(indiv_vals)), 4)
        elif spec.endpoint_type != "binary" and "time" in bank and "event" in bank and len(ordered_oofs[0]) == len(bank["time"]):
            t_arr = np.asarray(bank["time"], dtype=np.float64)
            e_arr = np.asarray(bank["event"], dtype=np.int64)
            # Only compute kNN local overlap on uncensored / known-status subjects if binary horizon status unavailable
            if len(ordered_oofs) >= 2:
                rank_cols = [_avg_fractional_ranks(vec) for vec in ordered_oofs]
                ens_score = np.mean(np.column_stack(rank_cols), axis=1)
                ens_val = _safe_survival_c_index(t_arr, e_arr, ens_score)
                indiv_vals = [_safe_survival_c_index(t_arr, e_arr, v) for v in ordered_oofs]
                if math.isfinite(ens_val) and indiv_vals:
                    ensemble_disc = round(float(ens_val), 4)
                    ensemble_gain = round(float(ens_val - max(indiv_vals)), 4)

    delta_mde = compute_paired_auc_mde(
        n_subjects=n_subjects,
        n_events=n_events,
        best_auc=best_auc,
        mean_cross_corr=mean_corr,
        n_folds=n_folds,
    )

    win = min(3, max(1, len(running_best) - 1))
    recent_gain = float(running_best[-1] - running_best[-1 - win]) if len(running_best) >= 2 else float("inf")
    recent_gaps = [float(r["train_oof_gap"]) for r in rows[-6:] if r.get("train_oof_gap") is not None]
    mean_recent_gap = float(np.mean(recent_gaps)) if recent_gaps else None
    overfit_rejections = sum(
        1 for r in rows[-6:] if "OVERFIT" in str(r.get("fail_reason") or "") or r.get("ladder_tier") == "OVERFIT_REJECTED"
    )
    overfit_pressure_high = (overfit_rejections >= 2) or (
        mean_recent_gap is not None and mean_recent_gap > 0.75 * float(spec.l2_max_train_oof_auroc_gap)
    )

    av_meter = _anytime_valid_futility_e_process(nonneg_frontier_gains=nonneg_gains, delta_mde=delta_mde)
    n_fams = len(fam_keys) if fam_keys else len(fam_best)
    converged_cross_family = (
        n_fams >= 3
        and (min_corr is not None and min_corr >= 0.92)
        and (ensemble_gain is not None and ensemble_gain <= 0.0025)
    )
    complementary_signal = (
        (min_corr is not None and min_corr < 0.85)
        and (ensemble_gain is not None and ensemble_gain > 0.004)
    )
    budget_util = float(total_evals / max(1, max_cap))

    # 3-State First-Principles Decision Rule (complementary_signal stays GREEN; valid futility e-process triggers RED)
    if converged_cross_family and recent_gain < 0.25 * delta_mde:
        status = "RED_CEILING_REACHED_STOP"
        reason = (
            f"{n_fams} heterogeneous model families have converged (min Spearman rho={min_corr:.3f}, "
            f"ensemble gain={ensemble_gain}) and recent gain ({recent_gain:+.4f}) < 0.25 * Δ_MDE ({delta_mde:.4f}). "
            "Further Discovery grinding risks validation erosion; freeze Two-Track champions for single-reveal confirmation."
        )
    elif (
        highest_tier == "l3"
        and len(full_passed) >= 4
        and recent_gain < 0.20 * delta_mde
        and (overfit_pressure_high or av_meter["futility_triggered"])
    ):
        status = "RED_CEILING_REACHED_STOP"
        reason = (
            f"L3 deep grinding plateaued below Δ_MDE ({recent_gain:+.4f} vs Δ_MDE={delta_mde:.4f}; "
            f"overfit_pressure={overfit_pressure_high}, E_fut={av_meter['futility_e_value']} >= {av_meter['futility_threshold']}). Stop and freeze."
        )
    elif budget_util >= 0.90 and recent_gain < 0.20 * delta_mde:
        status = "RED_CEILING_REACHED_STOP"
        reason = f"Discovery budget {total_evals}/{max_cap} nearly exhausted with negligible recent gain ({recent_gain:+.4f})."
    elif complementary_signal:
        status = "GREEN_CONTINUE_GRIND"
        reason = (
            f"Active cross-family complementarity detected (min rho={min_corr:.3f}, ensemble gain={ensemble_gain:+.4f}); "
            "representation/fusion headroom remains."
        )
    elif (
        highest_tier in {"l1", "l2"}
        and len(full_passed) >= 3
        and recent_gain < 0.25 * delta_mde
        and not overfit_pressure_high
        and not converged_cross_family
    ):
        next_tier = "L2 (PyTorch GPU / volume_ref)" if highest_tier == "l1" else "L3 (`hodos grind` multi-file worktree)"
        status = "AMBER_ESCALATE_TIER"
        reason = (
            f"Current tier `{highest_tier}` plateaued ({recent_gain:+.4f} < 0.25 * Δ_MDE={delta_mde:.4f}) "
            f"with low overfit pressure and unexhausted representation headroom -> recommend escalating to {next_tier}."
        )
    else:
        status = "GREEN_CONTINUE_GRIND"
        reason = (
            f"Discovery still active ({total_evals}/{max_cap} evals, best={best_auc:.4f}, Δ_MDE={delta_mde:.4f}); "
            "continue structured exploration."
        )

    return {
        "status": status,
        "reason": reason,
        "highest_tier_explored": highest_tier,
        "n_passing_full_models": len(full_passed),
        "total_real_evals": total_evals,
        "max_evals_cap": max_cap,
        "best_discovery_disc": round(best_auc, 4),
        "recent_disc_gain": round(recent_gain, 4) if math.isfinite(recent_gain) else None,
        "delta_mde_80pct_power": round(delta_mde, 4),
        "overfit_pressure": {
            "high": bool(overfit_pressure_high),
            "mean_recent_train_oof_gap": round(mean_recent_gap, 4) if mean_recent_gap is not None else None,
            "recent_overfit_rejections": int(overfit_rejections),
        },
        "cross_family_convergence": {
            "n_distinct_families": int(n_fams),
            "families": fam_keys or sorted(fam_best.keys()),
            "min_spearman_corr": round(min_corr, 4) if min_corr is not None else None,
            "mean_spearman_corr": round(mean_corr, 4) if corr_vals else None,
            "ensemble_disc": ensemble_disc,
            "ensemble_residual_gain": ensemble_gain,
            "converged": bool(converged_cross_family),
            "complementary_signal": bool(complementary_signal),
            "correlation_matrix": corr_matrix,
        },
        "knn_ber_audit": knn_audit,
        "anytime_valid_meter": av_meter,
    }
