"""Hodos v1.0 Isolated Medical Grader backed by `Kanon` (`shared`), L1/L2/L3 Tiers, 2D/3D/volume_ref, Survival/Competing-Risk & Attribution."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from hodos.grader.attribution import compute_discovery_confounder_attribution
from hodos.grader.guard import audit_candidate_ast, audit_workspace_ast
from hodos.spec import SearchSpec, compute_effective_subject_events


def _ensure_shared_importable(research_kit_path: Path) -> None:
    src = str((research_kit_path / "src").resolve())
    if src not in sys.path:
        sys.path.insert(0, src)


def _safe_log_loss(y: np.ndarray, p: np.ndarray, weights: np.ndarray | None = None) -> float:
    p_clip = np.clip(np.asarray(p, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    y_f = np.asarray(y, dtype=np.float64)
    ll_i = -(y_f * np.log(p_clip) + (1.0 - y_f) * np.log(1.0 - p_clip))
    if weights is not None:
        w = np.asarray(weights, dtype=np.float64)
        w_sum = float(np.sum(w))
        if w_sum <= 1e-12:
            return float("nan")
        return float(np.sum(w * ll_i) / w_sum)
    return float(np.mean(ll_i))


def _km_censoring_survival(time_arr: np.ndarray, censor_ind: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Kaplan-Meier estimate G(t) = P(C > t) deducting tied clinical events prior to administrative censoring."""
    order = np.argsort(time_arr, kind="mergesort")
    t_s = time_arr[order]
    c_s = censor_ind[order]
    u_times: list[float] = []
    g_vals: list[float] = []
    g = 1.0
    n = len(t_s)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and t_s[j + 1] == t_s[i]:
            j += 1
        d_cens = int(np.sum(c_s[i : j + 1]))
        if d_cens > 0:
            d_events = (j - i + 1) - d_cens
            at_risk_cens = max(n - i - d_events, d_cens)
            g *= 1.0 - (d_cens / at_risk_cens)
            u_times.append(float(t_s[i]))
            g_vals.append(max(g, 0.05))
        i = j + 1
    return np.asarray(u_times, dtype=np.float64), np.asarray(g_vals, dtype=np.float64)


def _eval_g_at(u_times: np.ndarray, g_vals: np.ndarray, query_t: np.ndarray, left_limit: bool = False) -> np.ndarray:
    if len(u_times) == 0:
        return np.ones_like(query_t, dtype=np.float64)
    side = "left" if left_limit else "right"
    idx = np.searchsorted(u_times, query_t, side=side) - 1
    out = np.ones_like(query_t, dtype=np.float64)
    valid = idx >= 0
    out[valid] = g_vals[idx[valid]]
    return np.maximum(out, 0.05)


def compute_ipcw_horizon_metrics(
    *,
    time_arr: np.ndarray,
    event_arr: np.ndarray,
    competing_arr: np.ndarray | None,
    cif_at_tau: np.ndarray,
    risk_scores: np.ndarray,
    tau: float,
) -> dict[str, Any]:
    """Exact Graf/Blanche/Wolbers IPCW Brier(tau), LogLoss(tau), AUC(tau), and Subdistribution C-index(tau)."""
    t = np.asarray(time_arr, dtype=np.float64)
    e1 = np.asarray(event_arr, dtype=np.int64)
    e2 = np.asarray(competing_arr, dtype=np.int64) if competing_arr is not None else np.zeros_like(e1)
    p = np.clip(np.asarray(cif_at_tau, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    r = np.asarray(risk_scores, dtype=np.float64)

    censor_ind = ((e1 == 0) & (e2 == 0)).astype(np.int64)
    u_t, g_v = _km_censoring_survival(t, censor_ind)
    g_ti_minus = _eval_g_at(u_t, g_v, t, left_limit=True)
    g_tau = float(_eval_g_at(u_t, g_v, np.asarray([tau], dtype=np.float64), left_limit=False)[0])

    case_primary = (t <= tau) & (e1 == 1)
    case_competing = (t <= tau) & (e2 == 1)
    case_survivor = t > tau

    y_tilde = case_primary.astype(np.float64)
    weights = np.zeros(len(t), dtype=np.float64)
    weights[case_primary] = 1.0 / g_ti_minus[case_primary]
    weights[case_competing] = 1.0 / g_ti_minus[case_competing]
    weights[case_survivor] = 1.0 / g_tau

    w_sum = float(np.sum(weights))
    if w_sum <= 1e-12:
        return {
            "tau": tau,
            "ipcw_brier": float("nan"),
            "ipcw_logloss": float("nan"),
            "ipcw_auc": float("nan"),
            "subdistribution_c_index": float("nan"),
            "cal_slope_tau": float("nan"),
            "y_tilde": y_tilde,
            "ipcw_weights": weights,
            "unit_errors": np.full(len(t), np.nan),
        }

    sq_err = (y_tilde - p) ** 2
    ipcw_brier = float(np.sum(weights * sq_err) / w_sum)
    ipcw_ll = _safe_log_loss(y_tilde, p, weights=weights)

    w_norm = weights * (len(t) / w_sum)
    unit_errors = np.where(weights > 0, w_norm * sq_err, np.nan)

    pos_idx = np.flatnonzero(case_primary)
    neg_idx = np.flatnonzero((case_competing | case_survivor) & (weights > 0))
    if len(pos_idx) > 0 and len(neg_idx) > 0:
        r_pos = r[pos_idx][:, None]
        r_neg = r[neg_idx][None, :]
        w_pair = weights[pos_idx][:, None] * weights[neg_idx][None, :]
        comp = (r_pos > r_neg).astype(np.float64) + 0.5 * (r_pos == r_neg).astype(np.float64)
        ipcw_auc = float(np.sum(w_pair * comp) / max(float(np.sum(w_pair)), 1e-12))
    else:
        ipcw_auc = float("nan")

    # Wolbers et al. (Biostatistics 2014) IPCW Subdistribution C-index up to tau
    ev_idx = np.flatnonzero(case_primary)
    c_num = 0.0
    c_den = 0.0
    for i in ev_idx:
        ti, ri = t[i], r[i]
        comp_mask = (t > ti) | ((t == ti) & (e1 == 0) & (e2 == 0)) | ((e2 == 1) & (t <= ti))
        comp_mask[i] = False
        if not np.any(comp_mask):
            continue
        g_j = np.where((e2[comp_mask] == 1) & (t[comp_mask] <= ti), g_ti_minus[comp_mask], g_ti_minus[i])
        w_ij = 1.0 / np.maximum(g_ti_minus[i] * g_j, 0.0025)
        rj = r[comp_mask]
        score_ij = (ri > rj).astype(np.float64) + 0.5 * (ri == rj).astype(np.float64)
        c_num += float(np.sum(w_ij * score_ij))
        c_den += float(np.sum(w_ij))
    subdist_c = float(c_num / c_den) if c_den > 1e-12 else ipcw_auc

    obs_mask = weights > 0
    cal_slope_tau = float("nan")
    if int(np.sum(case_primary)) >= 5 and int(np.sum(obs_mask)) >= 20:
        yo = y_tilde[obs_mask]
        wo = weights[obs_mask]
        lo = np.log(p[obs_mask] / (1.0 - p[obs_mask]))
        if float(np.std(lo)) > 1e-6:
            X_des = np.column_stack([np.ones(len(yo)), lo])
            beta = np.array([0.0, 1.0], dtype=np.float64)
            for _ in range(15):
                eta = np.clip(X_des @ beta, -20.0, 20.0)
                mu = 1.0 / (1.0 + np.exp(-eta))
                v = np.maximum(wo * mu * (1.0 - mu), 1e-10)
                grad = X_des.T @ (wo * (yo - mu))
                hess = X_des.T @ (X_des * v[:, None]) + 1e-8 * np.eye(2)
                try:
                    step = np.linalg.solve(hess, grad)
                except np.linalg.LinAlgError:
                    break
                beta = beta + step
                if float(np.max(np.abs(step))) < 1e-7:
                    break
            if np.isfinite(beta[1]):
                cal_slope_tau = float(beta[1])

    return {
        "tau": tau,
        "ipcw_brier": ipcw_brier,
        "ipcw_logloss": ipcw_ll,
        "ipcw_auc": ipcw_auc,
        "subdistribution_c_index": subdist_c,
        "cal_slope_tau": cal_slope_tau,
        "n_primary_by_tau": int(np.sum(case_primary)),
        "n_competing_by_tau": int(np.sum(case_competing)),
        "n_survivors_at_tau": int(np.sum(case_survivor)),
        "y_tilde": y_tilde,
        "ipcw_weights": weights,
        "unit_errors": unit_errors,
    }


def compute_risk_coverage_aurc(
    y: np.ndarray,
    probs: np.ndarray,
    uncertainty: np.ndarray | None = None,
    weights: np.ndarray | None = None,
) -> dict[str, Any]:
    """Risk-Coverage selective prediction evaluation & AURC (Zenk et al., MedIA 2024/2025; IPCW-aware for survival)."""
    y_f = np.asarray(y, dtype=np.float64).reshape(-1)
    p_clip = np.clip(np.asarray(probs, dtype=np.float64).reshape(-1), 1e-7, 1.0 - 1e-7)
    w_f = np.ones_like(y_f) if weights is None else np.asarray(weights, dtype=np.float64).reshape(-1)

    active = w_f > 0
    if int(np.sum(active)) == 0:
        return {"aurc_brier": None, "aurc_logloss": None}

    y_f = y_f[active]
    p_clip = p_clip[active]
    w_f = w_f[active]
    n = len(y_f)

    if uncertainty is not None and np.isfinite(uncertainty).all():
        u = np.asarray(uncertainty, dtype=np.float64).reshape(-1)[active]
        u_src = "candidate_uncertainty"
    else:
        u = -(p_clip * np.log(p_clip) + (1.0 - p_clip) * np.log(1.0 - p_clip))
        u_src = "predictive_entropy"

    order = np.argsort(u, kind="mergesort")
    y_ord = y_f[order]
    p_ord = p_clip[order]
    w_ord = w_f[order]

    brier_i = (y_ord - p_ord) ** 2
    ll_i = -(y_ord * np.log(p_ord) + (1.0 - y_ord) * np.log(1.0 - p_ord))

    cum_w = np.maximum(np.cumsum(w_ord), 1e-12)
    cum_brier = np.cumsum(w_ord * brier_i) / cum_w
    cum_ll = np.cumsum(w_ord * ll_i) / cum_w

    aurc_brier = float(np.mean(cum_brier))
    aurc_ll = float(np.mean(cum_ll))
    full_brier = float(cum_brier[-1])
    full_ll = float(cum_ll[-1])
    i60 = max(0, min(n - 1, int(math.ceil(0.60 * n)) - 1))
    i80 = max(0, min(n - 1, int(math.ceil(0.80 * n)) - 1))

    return {
        "uncertainty_source": u_src,
        "aurc_brier": round(aurc_brier, 5),
        "aurc_logloss": round(aurc_ll, 5),
        "full_brier": round(full_brier, 5),
        "full_logloss": round(full_ll, 5),
        "aurc_brier_gain_vs_random": round(full_brier - aurc_brier, 5),
        "selective_brier_at_60pct": round(float(cum_brier[i60]), 5),
        "selective_brier_at_80pct": round(float(cum_brier[i80]), 5),
    }


def _scrubbed_env(tmp_dir: Path | None = None) -> dict[str, str]:
    """Minimal environment isolating HOME/TMPDIR and stripping host secrets from candidate subprocesses."""
    env = {"PYTHONHASHSEED": "0"}
    for key in ("PATH", "SYSTEMROOT", "COMSPEC"):
        if key in os.environ:
            env[key] = os.environ[key]
    if tmp_dir is not None:
        t_str = str(tmp_dir)
        env["HOME"] = t_str
        env["USERPROFILE"] = t_str
        env["TMPDIR"] = t_str
        env["TEMP"] = t_str
        env["TMP"] = t_str
    return env


class HodosGrader:
    """Evaluates candidate models on the isolated Discovery bank with fail-closed gates & Kanon primitives."""

    def __init__(self, spec: SearchSpec, private_receipts_dir: Path, sandbox_provider: Any | None = None) -> None:
        self.spec = spec
        self.endpoint_type = spec.endpoint_type.strip().lower()
        self.private_receipts_dir = private_receipts_dir.resolve()
        self.private_receipts_dir.mkdir(parents=True, exist_ok=True)
        self.sandbox_provider = sandbox_provider
        _ensure_shared_importable(spec.research_kit_path)

        with np.load(spec.discovery_bank_path, allow_pickle=False) as loaded:
            self.bank: dict[str, np.ndarray] = {k: np.asarray(loaded[k]) for k in loaded.files}

        self.groups = np.asarray(self.bank["groups"])
        self.folds = np.asarray(self.bank["folds"])
        self.unique_folds = sorted(np.unique(self.folds).tolist())
        self.n_samples = len(self.groups)
        self.n_groups = int(len(np.unique(self.groups)))

        if self.endpoint_type == "binary":
            self.y = np.asarray(self.bank["y"], dtype=np.int64)
            self.time_arr: np.ndarray | None = None
            self.event_arr: np.ndarray | None = None
            self.competing_arr: np.ndarray | None = None
            unit_ev = int(min(np.sum(self.y == 1), np.sum(self.y == 0)))
            subj_ev = compute_effective_subject_events(self.groups, self.y, is_binary_endpoint=True)
            self.n_events = min(unit_ev, subj_ev)
            self.horizons: list[float] = []
        else:
            self.time_arr = np.asarray(self.bank["time"], dtype=np.float64)
            self.event_arr = np.asarray(self.bank["event"], dtype=np.int64)
            self.competing_arr = (
                np.asarray(self.bank["competing_event"], dtype=np.int64)
                if self.endpoint_type == "competing_risk" and "competing_event" in self.bank
                else np.zeros_like(self.event_arr)
            )
            self.y = self.event_arr
            unit_ev = int(np.sum(self.event_arr == 1))
            subj_ev = compute_effective_subject_events(self.groups, self.event_arr, is_binary_endpoint=False)
            self.n_events = min(unit_ev, subj_ev)
            self.horizons = list(spec.eval_horizons)
            if not self.horizons:
                ev_t = self.time_arr[self.event_arr == 1] if unit_ev > 0 else self.time_arr
                self.horizons = [round(float(np.quantile(ev_t, 0.50)), 2)]

        # Gate 0: Verify Discovery bank itself has zero cross-fold group leakage
        from hodos._stats_compat import assert_group_disjoint_folds

        units = np.arange(self.n_samples)
        rep = assert_group_disjoint_folds(units, self.groups, self.folds)
        if not rep.ok:
            raise RuntimeError(f"Discovery bank failed cross-fold group-disjoint leakage gate: {rep.summary()}")

        self.incumbent_oof: np.ndarray | None = None
        self.incumbent_risk: np.ndarray | None = None
        self.incumbent_walltime: float | None = None
        self.best_l1_node_id: str | None = None
        self.best_l1_auc: float | None = None
        self.best_l1_brier: float | None = None
        self.best_l1_fold_ll: list[float] | None = None
        self.oof_cache: dict[str, dict[str, np.ndarray]] = {}

    def sync_from_store(self, store: Any) -> None:
        """Reload persisted `<node_id>_oof.npz` caches and L1 floor benchmarks when resuming."""
        rows = store.list_nodes_with_evals()
        for idx, row in enumerate(rows):
            if row.get("hard_gates_passed") != 1:
                continue
            if str(row.get("eval_scope") or "full") != "full":
                continue
            nid = row["node_id"]
            oof_file = self.private_receipts_dir / f"{nid}_oof.npz"
            if not oof_file.is_file():
                continue
            with np.load(oof_file, allow_pickle=False) as loaded:
                entry = {k: np.asarray(loaded[k]) for k in loaded.files}
            self.oof_cache[nid] = entry
            if self.incumbent_oof is None or idx == 0:
                self.incumbent_oof = entry.get("probs")
                self.incumbent_risk = entry.get("risk")
                self.incumbent_walltime = max(float(row.get("walltime_sec") or 0.01), 1e-3)
            if str(row.get("execution_tier") or "l1").lower() == "l1":
                auc_r = row.get("auroc")
                brier_r = row.get("brier_score")
                if auc_r is not None and (self.best_l1_auc is None or float(auc_r) > self.best_l1_auc):
                    self.best_l1_node_id = nid
                    self.best_l1_auc = float(auc_r)
                    self.best_l1_brier = float(brier_r) if brier_r is not None else None
                    f_ll = row.get("details", {}).get("fold_log_losses")
                    self.best_l1_fold_ll = [float(x) for x in f_ll] if isinstance(f_ll, list) else None

    def _anonymize_train_groups(self, raw_groups: np.ndarray) -> np.ndarray:
        _, inv = np.unique(raw_groups, return_inverse=True)
        return inv.astype(np.int64)

    def _select_probe_fold_index(self, declared_modalities: list[str]) -> int:
        """Select the validation fold with `n_valid >= 2` and highest feature completeness for anti-cheat probes."""
        best_f_idx = 0
        best_completeness = -1.0
        for f_idx, f_val in enumerate(self.unique_folds):
            valid_idx = np.flatnonzero(self.folds == f_val)
            if len(valid_idx) < 2:
                continue
            non_nan_rates = []
            for m in declared_modalities:
                raw_arr = np.asarray(self.bank[f"X_{m}"])[valid_idx]
                if raw_arr.ndim == 1 and raw_arr.dtype.kind in {"U", "S"}:
                    non_nan_rates.append(float(np.mean([bool(x) for x in raw_arr.tolist()])))
                else:
                    arr = np.asarray(raw_arr, dtype=np.float64)
                    non_nan_rates.append(float(np.mean(~np.isnan(arr))))
            comp = min(non_nan_rates) if non_nan_rates else 1.0
            if comp > best_completeness:
                best_completeness = comp
                best_f_idx = f_idx
        return best_f_idx

    def _write_fold_bundle(
        self,
        *,
        bank: dict[str, np.ndarray],
        train_idx: np.ndarray,
        valid_idx: np.ndarray,
        dst: Path,
        endpoint_type: str,
        allowed_modalities: list[str],
    ) -> None:
        """Write ONLY declared modalities into fold bundle (undeclared modalities & valid labels physically excluded)."""
        payload: dict[str, np.ndarray] = {
            "train_groups": self._anonymize_train_groups(bank["groups"][train_idx]),
        }
        if endpoint_type == "binary":
            payload["train_y"] = np.asarray(bank["y"][train_idx], dtype=np.int64)
        else:
            payload["train_time"] = np.asarray(bank["time"][train_idx], dtype=np.float64)
            payload["train_event"] = np.asarray(bank["event"][train_idx], dtype=np.int64)
            if endpoint_type == "competing_risk" and "competing_event" in bank:
                payload["train_competing_event"] = np.asarray(bank["competing_event"][train_idx], dtype=np.int64)

        for m in allowed_modalities:
            for prefix in ("X_", "M_", "Z_"):
                k = f"{prefix}{m}"
                if k in bank:
                    payload[f"train_{k}"] = bank[k][train_idx]
                    payload[f"valid_{k}"] = bank[k][valid_idx]
        np.savez(dst, **payload)

    def _run_fold_subprocess(
        self,
        *,
        candidate_path: Path,
        bank: dict[str, np.ndarray],
        train_idx: np.ndarray,
        valid_idx: np.ndarray,
        seed: int,
        run_probes: bool,
        endpoint_type: str,
        horizons: list[float],
        allowed_modalities: list[str],
        tier: str = "l1",
        media_root: Path | None = None,
        workspace_dir: Path | None = None,
        ablation_overrides: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        runner_path = Path(__file__).with_name("runner.py").resolve()
        eff_tier = str(tier or "l1").strip().lower()
        replay_atol = 1e-12 if eff_tier == "l1" else float(self.spec.gpu_replay_atol)
        batch_atol = 1e-9 if eff_tier == "l1" else float(self.spec.gpu_batch_invariance_atol)

        with tempfile.TemporaryDirectory(prefix="hodos_fold_") as tmp_str:
            tmp_dir = Path(tmp_str)
            code_dir = tmp_dir / "code"
            code_dir.mkdir(parents=True, exist_ok=True)
            if workspace_dir is not None:
                # Copy read-only snapshot of detached L3 workspace (excluding .git) into isolated code_dir
                def _ignore_git(_src: str, names: list[str]) -> set[str]:
                    return {n for n in names if n in {".git", "__pycache__", ".pytest_cache"}}

                shutil.copytree(workspace_dir.resolve(), code_dir, dirs_exist_ok=True, ignore=_ignore_git)
                staged_cand = code_dir / candidate_path.name
                if not staged_cand.is_file():
                    shutil.copy2(candidate_path.resolve(), staged_cand)
                staged_ws: Path | None = code_dir
            else:
                staged_cand = code_dir / "candidate.py"
                shutil.copy2(candidate_path.resolve(), staged_cand)
                staged_ws = None

            in_dir = tmp_dir / "in"
            out_dir = tmp_dir / "out"
            in_dir.mkdir(parents=True, exist_ok=True)
            out_dir.mkdir(parents=True, exist_ok=True)
            bundle_path = in_dir / "bundle.npz"
            out_path = out_dir / "output.json"
            self._write_fold_bundle(
                bank=bank,
                train_idx=train_idx,
                valid_idx=valid_idx,
                dst=bundle_path,
                endpoint_type=endpoint_type,
                allowed_modalities=allowed_modalities,
            )

            extra_flags: list[str] = [
                "--tier",
                eff_tier,
                "--replay-atol",
                str(replay_atol),
                "--batch-atol",
                str(batch_atol),
            ]
            if media_root is not None:
                extra_flags.extend(["--media-root", str(media_root.resolve())])
            if staged_ws is not None:
                extra_flags.extend(["--workspace-dir", str(staged_ws)])
            if ablation_overrides is not None:
                extra_flags.extend(["--ablation-override-json", json.dumps(ablation_overrides)])

            if self.sandbox_provider is not None:
                sb_res = self.sandbox_provider.run_fold(
                    code_dir=code_dir,
                    entry_filename=staged_cand.name,
                    bundle_path=bundle_path,
                    media_root=media_root.resolve() if media_root is not None else None,
                    out_path=out_path,
                    runner_args=[
                        str(seed),
                        "1" if run_probes else "0",
                        endpoint_type,
                        json.dumps(horizons),
                        *extra_flags,
                    ],
                    timeout_sec=self.spec.per_eval_timeout_sec,
                    gpu_device=self.spec.gpu_device,
                )
                if not sb_res.ok or not out_path.is_file():
                    raise RuntimeError((sb_res.stderr or sb_res.stdout or "sandbox fold failed")[-600:].strip())
                return json.loads(out_path.read_text(encoding="utf-8"))

            cmd = [
                sys.executable,
                str(runner_path),
                str(staged_cand),
                str(bundle_path),
                str(out_path),
                str(seed),
                "1" if run_probes else "0",
                endpoint_type,
                json.dumps(horizons),
                *extra_flags,
            ]
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.spec.per_eval_timeout_sec,
                env=_scrubbed_env(tmp_dir),
                cwd=str(tmp_dir),
            )
            if proc.returncode != 0 or not out_path.is_file():
                err = (proc.stderr or proc.stdout or "candidate subprocess failed")[-600:]
                raise RuntimeError(err.strip())
            return json.loads(out_path.read_text(encoding="utf-8"))

    def _infer_volume_ref_shape(self, mod: str) -> tuple[int, ...]:
        """Peek at the first volume file under `media_store_root` to match real tensor shape for synthetic dry-check."""
        if self.spec.media_store_root is None:
            return (1, 8, 8)
        raw = self.bank[f"X_{mod}"]
        if len(raw) == 0:
            return (1, 8, 8)
        first_ref = raw[0].decode("utf-8") if isinstance(raw[0], bytes) else str(raw[0])
        p = (self.spec.media_store_root.resolve() / first_ref).resolve()
        try:
            if p.name.lower().endswith(".npy"):
                arr = np.load(p, mmap_mode="r", allow_pickle=False)
                return tuple(int(x) for x in arr.shape)
            if p.name.lower().endswith(".npz"):
                with np.load(p, allow_pickle=False) as z:
                    return tuple(int(x) for x in z[z.files[0]].shape)
        except Exception:
            pass
        return (1, 8, 8)

    def dry_check_candidate(
        self,
        *,
        candidate_path: Path,
        declared_modalities: list[str],
        seed: int = 20260001,
        tier: str | None = None,
        workspace_dir: Path | None = None,
    ) -> tuple[bool, str]:
        """Zero-budget synthetic dry-check (`n_syn=120`) before touching real Discovery data or burning budget."""
        eff_tier = str(tier or self.spec.execution_tier or "l1").strip().lower()
        if workspace_dir is not None:
            ast_verdict = audit_workspace_ast(workspace_dir, tier=eff_tier)
        else:
            source = candidate_path.read_text(encoding="utf-8")
            ast_verdict = audit_candidate_ast(source, tier=eff_tier)
        if not ast_verdict.ok:
            return False, f"AST_SECURITY_VIOLATION: {', '.join(ast_verdict.violations[:5])}"

        rng = np.random.default_rng(seed)
        n_syn = 120
        syn_groups = np.repeat(np.arange(n_syn // 2, dtype=np.int64), 2)
        syn_folds = syn_groups % 2
        syn_bank: dict[str, np.ndarray] = {"groups": syn_groups, "folds": syn_folds}

        train_idx = np.flatnonzero(syn_folds != 0)
        valid_idx = np.flatnonzero(syn_folds == 0)
        mod_specs = {ms.name: ms for ms in self.spec.modalities}
        raw_syn_arrays: dict[str, np.ndarray] = {}

        # Visit baseline `temporal_pair_of` modalities before follow-up modalities regardless of alphabetical name
        ordered_mods = sorted(
            declared_modalities,
            key=lambda name: (1 if (name in mod_specs and mod_specs[name].temporal_pair_of in declared_modalities) else 0, name),
        )

        with tempfile.TemporaryDirectory(prefix="hodos_syn_media_") as syn_media_str:
            syn_media_dir: Path | None = None
            linear_signal = np.zeros(n_syn, dtype=np.float64)
            for idx, m in enumerate(ordered_mods):
                real_raw = np.asarray(self.bank[f"X_{m}"])
                is_vol_ref = real_raw.ndim == 1 and real_raw.dtype.kind in {"U", "S"}
                if is_vol_ref:
                    syn_media_dir = Path(syn_media_str)
                    vol_shape = self._infer_volume_ref_shape(m)
                    # Cap huge 3D shapes only if > 65536 voxels so dry-check stays snappy while preserving ndim
                    if int(np.prod(vol_shape)) > 65536:
                        vol_shape = tuple(min(d, 16) for d in vol_shape)
                    latent = rng.normal(0.0, 1.0, size=n_syn)
                    refs: list[str] = []
                    for i in range(n_syn):
                        rel_name = f"{m}_{i:04d}.npy"
                        vol = rng.normal(0.0, 0.4, size=vol_shape).astype(np.float32) + np.float32(0.9 * latent[i])
                        np.save(syn_media_dir / rel_name, vol)
                        refs.append(rel_name)
                    syn_bank[f"X_{m}"] = np.asarray(refs, dtype=str)
                    linear_signal += 1.0 * latent
                    continue

                real_arr = np.asarray(real_raw, dtype=np.float64)
                syn_shape = (n_syn, *real_arr.shape[1:])
                pair_base = mod_specs[m].temporal_pair_of if m in mod_specs else None
                if pair_base and pair_base in raw_syn_arrays and raw_syn_arrays[pair_base].shape == syn_shape:
                    prog = rng.normal(0.0, 1.0, size=syn_shape)
                    arr = 0.75 * raw_syn_arrays[pair_base] + 0.85 * prog
                    sig_source = prog
                else:
                    arr = rng.normal(0.0, 1.0, size=syn_shape)
                    sig_source = arr
                raw_syn_arrays[m] = arr

                # Mirror real column missingness so dry-check doesn't invent fake missingness-indicator DoF,
                # while ALWAYS injecting 1 NaN in train & valid to verify NaN-safe fit/predict!
                arr_with_nan = arr.copy()
                real_miss = np.mean(np.isnan(real_arr), axis=0)
                if np.any(real_miss >= 0.02):
                    prob_mask = np.clip(real_miss, 0.0, 0.50)[None, ...]
                    miss_mask = rng.uniform(0.0, 1.0, size=syn_shape) < prob_mask
                    arr_with_nan[miss_mask] = np.nan
                else:
                    if arr_with_nan.ndim == 2:
                        arr_with_nan[train_idx[0], 0] = np.nan
                        arr_with_nan[valid_idx[0], 0] = np.nan
                    elif arr_with_nan.ndim == 3:
                        arr_with_nan[train_idx[0], 0, 0] = np.nan
                        arr_with_nan[valid_idx[0], 0, 0] = np.nan

                syn_bank[f"X_{m}"] = arr_with_nan
                if real_arr.ndim == 3:
                    s_len = real_arr.shape[1]
                    valid_counts = rng.integers(max(2, s_len // 2), s_len + 1, size=n_syn)
                    m_mat = (np.arange(s_len)[None, :] < valid_counts[:, None]).astype(np.float64)
                    syn_bank[f"M_{m}"] = m_mat
                    syn_bank[f"Z_{m}"] = np.tile(np.linspace(-1.0, 1.0, s_len), (n_syn, 1))
                    linear_signal += 0.95 * np.mean(sig_source[:, :, 0], axis=1)
                else:
                    linear_signal += (1.1 - 0.1 * idx) * sig_source[:, 0]

            prob = 1.0 / (1.0 + np.exp(-linear_signal))
            if self.endpoint_type == "binary":
                syn_y = (rng.uniform(0.0, 1.0, size=n_syn) < prob).astype(np.int64)
                if int(np.sum(syn_y == 1)) < 16:
                    syn_y[:20] = 1
                    syn_y[20:40] = 0
                syn_bank["y"] = syn_y
            else:
                base_h = max(self.horizons) if self.horizons else 1000.0
                t_ev = rng.exponential(scale=base_h * np.exp(-0.7 * linear_signal)) + 15.0
                ev = (rng.uniform(0.0, 1.0, size=n_syn) < np.clip(prob, 0.25, 0.85)).astype(np.int64)
                if int(np.sum(ev == 1)) < 24:
                    ev[:28] = 1
                syn_bank["time"] = t_ev
                syn_bank["event"] = ev
                if self.endpoint_type == "competing_risk":
                    comp = ((ev == 0) & (rng.uniform(0.0, 1.0, size=n_syn) < 0.28)).astype(np.int64)
                    syn_bank["competing_event"] = comp

            try:
                res = self._run_fold_subprocess(
                    candidate_path=candidate_path,
                    bank=syn_bank,
                    train_idx=train_idx,
                    valid_idx=valid_idx,
                    seed=seed,
                    run_probes=True,
                    endpoint_type=self.endpoint_type,
                    horizons=self.horizons,
                    allowed_modalities=declared_modalities,
                    tier=eff_tier,
                    media_root=syn_media_dir,
                    workspace_dir=workspace_dir,
                )
            except Exception as exc:
                return False, f"DRYCHECK_RUNTIME_ERROR: {type(exc).__name__}: {str(exc)[:360]}"

        returned_mods = sorted(str(x) for x in res.get("spec", {}).get("modalities", []))
        if returned_mods != sorted(declared_modalities):
            return False, f"DRYCHECK_MODALITY_MISMATCH: get_spec() returned {returned_mods}, expected {sorted(declared_modalities)}"
        if not res.get("deterministic_replay_pass"):
            return (
                False,
                f"DRYCHECK_NONDETERMINISTIC_REPLAY: max_diff={res.get('deterministic_replay_max_diff')} exceeded tolerance",
            )
        if not res.get("batch_invariance_pass"):
            return (
                False,
                f"DRYCHECK_BATCH_LEAKAGE: single-sample vs batch prediction differed by {res.get('batch_invariance_max_diff')}",
            )
        mod_deltas = res.get("modality_scaled_deltas", {})
        unused = [m for m in declared_modalities if float(mod_deltas.get(m, 0.0)) < 0.005]
        if unused:
            return False, f"DRYCHECK_UNUSED_MODALITY: declared modalities {unused} had zero functional effect ({mod_deltas})"

        n_params = int(res["trainable_parameter_count"])
        if eff_tier == "l1":
            epv_est = float(self.n_events / max(1, n_params))
            if epv_est < self.spec.min_epv_hard_floor:
                return (
                    False,
                    f"DRYCHECK_EPV_FLOOR: audited_params={n_params} yields EPV={epv_est:.2f} < {self.spec.min_epv_hard_floor} (E={self.n_events})",
                )
        else:
            if n_params > self.spec.l2_max_trainable_params:
                return (
                    False,
                    f"DRYCHECK_L2_TRAINABLE_PARAM_CAP: audited_trainable_params={n_params} > cap={self.spec.l2_max_trainable_params}",
                )
        return True, "DRYCHECK_OK"

    def evaluate(
        self,
        *,
        node_id: str,
        candidate_path: Path,
        declared_modalities: list[str],
        novelty_score: float = 0.0,
        parent_node_id: str | None = None,
        is_incumbent: bool = False,
        base_seed: int = 20261213,
        enforce_ast_guard: bool = True,
        tier: str | None = None,
        workspace_dir: Path | None = None,
        ablation_overrides: dict[str, Any] | None = None,
        fast_screen_folds: int = 0,
    ) -> dict[str, Any]:
        eff_tier = str(tier or self.spec.execution_tier or "l1").strip().lower()
        cand_bytes = candidate_path.read_bytes()
        cand_sha = hashlib.sha256(cand_bytes).hexdigest()

        if enforce_ast_guard:
            if workspace_dir is not None:
                verdict = audit_workspace_ast(workspace_dir, tier=eff_tier)
            else:
                verdict = audit_candidate_ast(cand_bytes.decode("utf-8", errors="replace"), tier=eff_tier)
            if not verdict.ok:
                return self._fail_record(
                    node_id=node_id,
                    cand_sha=cand_sha,
                    reason=f"FAIL_AST_SECURITY_GUARD: {', '.join(verdict.violations[:5])}",
                    modality_cost=self.spec.modality_cost(declared_modalities),
                    extra={"execution_tier": eff_tier, "eval_scope": "full"},
                )

        use_fast_screen = fast_screen_folds >= 2 and fast_screen_folds < len(self.unique_folds)
        active_folds = self.unique_folds[:fast_screen_folds] if use_fast_screen else list(self.unique_folds)
        eval_scope = "fast_screen" if use_fast_screen else "full"

        oof_probs = np.full(self.n_samples, np.nan, dtype=np.float64)
        oof_risk = np.full(self.n_samples, np.nan, dtype=np.float64)
        oof_cif = (
            np.full((self.n_samples, len(self.horizons)), np.nan, dtype=np.float64)
            if self.endpoint_type != "binary"
            else None
        )
        oof_unc = np.full(self.n_samples, np.nan, dtype=np.float64)
        has_candidate_unc = True

        fold_ll: list[float] = []
        fold_briers: list[float] = []
        fold_inc_ll: list[float] = []
        fold_parent_ll: list[float] = []
        fold_times: list[float] = []
        fold_params: list[int] = []
        fold_trainable_neural: list[int] = []
        fold_frozen_backbone: list[int] = []
        fold_train_disc: list[float] = []
        fold_train_briers: list[float] = []
        probe_result: dict[str, Any] = {}
        spec_returned: dict[str, Any] = {}
        probe_fold_idx = 0 if use_fast_screen else self._select_probe_fold_index(declared_modalities)
        evaluated_mask = np.zeros(self.n_samples, dtype=bool)

        try:
            for f_idx, f_val in enumerate(active_folds):
                valid_mask = self.folds == f_val
                train_idx = np.flatnonzero(~valid_mask)
                valid_idx = np.flatnonzero(valid_mask)
                evaluated_mask |= valid_mask
                run_probes = f_idx == probe_fold_idx

                res = self._run_fold_subprocess(
                    candidate_path=candidate_path,
                    bank=self.bank,
                    train_idx=train_idx,
                    valid_idx=valid_idx,
                    seed=base_seed + f_idx,
                    run_probes=run_probes,
                    endpoint_type=self.endpoint_type,
                    horizons=self.horizons,
                    allowed_modalities=declared_modalities,
                    tier=eff_tier,
                    media_root=self.spec.media_store_root,
                    workspace_dir=workspace_dir,
                    ablation_overrides=ablation_overrides,
                )
                spec_returned = res["spec"]
                returned_mods = sorted(str(x) for x in spec_returned.get("modalities", []))
                if returned_mods != sorted(declared_modalities):
                    return self._fail_record(
                        node_id=node_id,
                        cand_sha=cand_sha,
                        reason=f"FAIL_MODALITY_SPEC_MISMATCH: returned {returned_mods} != declared {sorted(declared_modalities)}",
                        modality_cost=self.spec.modality_cost(declared_modalities),
                        extra={"execution_tier": eff_tier, "eval_scope": eval_scope, "folds_evaluated": len(active_folds)},
                    )
                probs = np.asarray(res["probs"], dtype=np.float64)
                oof_probs[valid_idx] = probs
                if res.get("risk_scores") is not None:
                    oof_risk[valid_idx] = np.asarray(res["risk_scores"], dtype=np.float64)
                if oof_cif is not None and res.get("cif_matrix") is not None:
                    oof_cif[valid_idx, :] = np.asarray(res["cif_matrix"], dtype=np.float64)

                if res.get("uncertainties") is not None:
                    oof_unc[valid_idx] = np.asarray(res["uncertainties"], dtype=np.float64)
                else:
                    has_candidate_unc = False

                fold_times.append(float(res["elapsed_seconds"]))
                fold_params.append(int(res["trainable_parameter_count"]))
                pa = res.get("parameter_audit", {})
                fold_trainable_neural.append(int(pa.get("trainable_neural_params", 0)))
                fold_frozen_backbone.append(int(pa.get("frozen_backbone_params", 0)))

                # Compute in-sample training fold discrimination & Brier for L2/L3 Train-vs-OOF Overfit Gap Gate
                if eff_tier in {"l2", "l3"} and res.get("train_probs") is not None:
                    tr_p = np.asarray(res["train_probs"], dtype=np.float64)
                    if self.endpoint_type == "binary":
                        from hodos._stats_compat import auroc

                        tr_auc = float(auroc(self.y[train_idx], tr_p))
                        if math.isfinite(tr_auc):
                            fold_train_disc.append(tr_auc)
                        fold_train_briers.append(float(np.mean((self.y[train_idx] - tr_p) ** 2)))
                    elif res.get("train_risk_scores") is not None and self.time_arr is not None and self.event_arr is not None:
                        from hodos._stats_compat import c_index

                        tr_r = np.asarray(res["train_risk_scores"], dtype=np.float64)
                        if self.endpoint_type == "competing_risk":
                            tr_hm = compute_ipcw_horizon_metrics(
                                time_arr=self.time_arr[train_idx],
                                event_arr=self.event_arr[train_idx],
                                competing_arr=self.competing_arr[train_idx] if self.competing_arr is not None else None,
                                cif_at_tau=tr_p,
                                risk_scores=tr_r,
                                tau=self.horizons[-1],
                            )
                            tr_c = float(tr_hm["subdistribution_c_index"])
                        else:
                            tr_c = float(c_index(self.time_arr[train_idx], self.event_arr[train_idx], tr_r))
                        if math.isfinite(tr_c):
                            fold_train_disc.append(tr_c)

                if self.endpoint_type == "binary":
                    fold_ll.append(_safe_log_loss(self.y[valid_idx], probs))
                    fold_briers.append(float(np.mean((self.y[valid_idx] - probs) ** 2)))
                    if self.incumbent_oof is not None:
                        fold_inc_ll.append(_safe_log_loss(self.y[valid_idx], self.incumbent_oof[valid_idx]))
                    if parent_node_id and parent_node_id in self.oof_cache:
                        p_arr = self.oof_cache[parent_node_id]["probs"]
                        fold_parent_ll.append(_safe_log_loss(self.y[valid_idx], p_arr[valid_idx]))
                else:
                    assert self.time_arr is not None and self.event_arr is not None
                    tau_star = self.horizons[-1]
                    fm = compute_ipcw_horizon_metrics(
                        time_arr=self.time_arr[valid_idx],
                        event_arr=self.event_arr[valid_idx],
                        competing_arr=self.competing_arr[valid_idx] if self.competing_arr is not None else None,
                        cif_at_tau=probs,
                        risk_scores=oof_risk[valid_idx],
                        tau=tau_star,
                    )
                    fold_ll.append(float(fm["ipcw_logloss"]))
                    fold_briers.append(float(fm["ipcw_brier"]))
                    if self.incumbent_oof is not None and self.incumbent_risk is not None:
                        im = compute_ipcw_horizon_metrics(
                            time_arr=self.time_arr[valid_idx],
                            event_arr=self.event_arr[valid_idx],
                            competing_arr=self.competing_arr[valid_idx] if self.competing_arr is not None else None,
                            cif_at_tau=self.incumbent_oof[valid_idx],
                            risk_scores=self.incumbent_risk[valid_idx],
                            tau=tau_star,
                        )
                        fold_inc_ll.append(float(im["ipcw_logloss"]))
                    if parent_node_id and parent_node_id in self.oof_cache:
                        pe = self.oof_cache[parent_node_id]
                        pm = compute_ipcw_horizon_metrics(
                            time_arr=self.time_arr[valid_idx],
                            event_arr=self.event_arr[valid_idx],
                            competing_arr=self.competing_arr[valid_idx] if self.competing_arr is not None else None,
                            cif_at_tau=pe["probs"][valid_idx],
                            risk_scores=pe["risk"][valid_idx],
                            tau=tau_star,
                        )
                        fold_parent_ll.append(float(pm["ipcw_logloss"]))

                if run_probes:
                    probe_result = {
                        "probe_fold_index": probe_fold_idx,
                        "deterministic_replay_pass": res.get("deterministic_replay_pass", False),
                        "deterministic_replay_max_diff": res.get("deterministic_replay_max_diff"),
                        "batch_invariance_pass": res.get("batch_invariance_pass", False),
                        "batch_invariance_max_diff": res.get("batch_invariance_max_diff"),
                        "modality_scaled_deltas": res.get("modality_scaled_deltas", {}),
                        "cross_modality_cka": res.get("cross_modality_cka", {}),
                        "parameter_audit": pa,
                    }
        except Exception as exc:
            return self._fail_record(
                node_id=node_id,
                cand_sha=cand_sha,
                reason=f"FAIL_RUNTIME: {type(exc).__name__}: {str(exc)[:240]}",
                modality_cost=self.spec.modality_cost(declared_modalities),
                extra={"execution_tier": eff_tier, "eval_scope": eval_scope, "folds_evaluated": len(active_folds)},
            )

        # Gate 1: Evaluated fold OOF coverage
        eval_idx = np.flatnonzero(evaluated_mask)
        if not np.isfinite(oof_probs[eval_idx]).all() or (
            self.endpoint_type != "binary" and not np.isfinite(oof_risk[eval_idx]).all()
        ):
            return self._fail_record(
                node_id,
                cand_sha,
                "FAIL_OOF_INCOMPLETE",
                self.spec.modality_cost(declared_modalities),
                extra={"execution_tier": eff_tier, "eval_scope": eval_scope, "folds_evaluated": len(active_folds)},
            )

        # Gate 2: Deterministic replay
        if not probe_result.get("deterministic_replay_pass"):
            return self._fail_record(
                node_id,
                cand_sha,
                "FAIL_NONDETERMINISTIC_REPLAY",
                self.spec.modality_cost(declared_modalities),
                extra={"execution_tier": eff_tier, "eval_scope": eval_scope, "folds_evaluated": len(active_folds)},
            )

        # Gate 3: Validation batch invariance
        if not probe_result.get("batch_invariance_pass"):
            return self._fail_record(
                node_id,
                cand_sha,
                f"FAIL_BATCH_LEAKAGE (max_diff={probe_result.get('batch_invariance_max_diff')})",
                self.spec.modality_cost(declared_modalities),
                extra={"execution_tier": eff_tier, "eval_scope": eval_scope, "folds_evaluated": len(active_folds)},
            )

        # Gate 4: Functional modality-use ablation
        mod_deltas = probe_result.get("modality_scaled_deltas", {})
        unused = [m for m in declared_modalities if float(mod_deltas.get(m, 0.0)) < 0.01]
        if unused:
            return self._fail_record(
                node_id,
                cand_sha,
                f"FAIL_UNUSED_MODALITY: {unused} (deltas={mod_deltas})",
                self.spec.modality_cost(declared_modalities),
                extra={"execution_tier": eff_tier, "eval_scope": eval_scope, "folds_evaluated": len(active_folds)},
            )

        # Gate 5: Tiered capacity & sample-size governance (L1 Harrell/Riley EPV vs L2/L3 neural parameter cap)
        from hodos._stats_compat import min_scale_check

        n_params = int(np.median(fold_params))
        trainable_neural_med = int(np.median(fold_trainable_neural)) if fold_trainable_neural else 0
        frozen_backbone_med = int(np.median(fold_frozen_backbone)) if fold_frozen_backbone else 0
        scale_qty = "minority_class_events" if self.endpoint_type == "binary" else "events"
        family_tag = "binary_classification" if self.endpoint_type == "binary" else self.endpoint_type
        min_scale_def = {
            "scale_quantity": scale_qty,
            "params_definition": "audited effective trainable degrees of freedom across declared modalities",
            "adequate": {"epv_min": self.spec.min_epv_adequate, "events_min": self.spec.min_events_adequate},
            "marginal": {"epv_min": self.spec.min_epv_hard_floor, "events_min": self.spec.min_events_hard_floor},
        }
        ss_verdict = min_scale_check(
            min_scale_def,
            family=family_tag,
            n=self.n_groups,
            events=self.n_events,
            n_params=max(1, n_params),
        )
        epv = float(self.n_events / max(1, n_params))
        epv_tier = str(ss_verdict.verdict)

        if eff_tier == "l1":
            if epv < self.spec.min_epv_hard_floor:
                return self._fail_record(
                    node_id,
                    cand_sha,
                    f"FAIL_EPV_FLOOR: epv={epv:.2f} < {self.spec.min_epv_hard_floor} (E_subj={self.n_events}, P_audited={n_params})",
                    self.spec.modality_cost(declared_modalities),
                    extra={
                        "epv": epv,
                        "epv_tier": epv_tier,
                        "trainable_params": n_params,
                        "execution_tier": eff_tier,
                        "eval_scope": eval_scope,
                        "folds_evaluated": len(active_folds),
                    },
                )
        else:
            if n_params > self.spec.l2_max_trainable_params:
                return self._fail_record(
                    node_id,
                    cand_sha,
                    f"FAIL_L2_TRAINABLE_PARAM_CAP: audited_trainable={n_params} > cap={self.spec.l2_max_trainable_params} (frozen={frozen_backbone_med})",
                    self.spec.modality_cost(declared_modalities),
                    extra={
                        "epv": round(epv, 4),
                        "epv_tier": "neural_cap_exceeded",
                        "trainable_params": n_params,
                        "trainable_neural_params": trainable_neural_med,
                        "frozen_backbone_params": frozen_backbone_med,
                        "execution_tier": eff_tier,
                        "eval_scope": eval_scope,
                        "folds_evaluated": len(active_folds),
                    },
                )
            epv_tier = "adequate" if epv >= self.spec.min_epv_adequate else "neural_bounded"

        extra_endpoint_details: dict[str, Any] = {}
        y_eval = self.y[eval_idx]
        p_eval = oof_probs[eval_idx]
        if self.endpoint_type == "binary":
            from hodos._stats_compat import auprc, auroc, brier_score, calibration_slope, decision_curve

            auc_val = float(auroc(y_eval, p_eval))
            auprc_val = float(auprc(y_eval, p_eval))
            brier_val = float(brier_score(y_eval, p_eval))
            ll_val = _safe_log_loss(y_eval, p_eval)
            try:
                cal_s = float(calibration_slope(y_eval, np.clip(p_eval, 1e-6, 1.0 - 1e-6)))
            except Exception:
                cal_s = float("nan")

            dca = decision_curve(y_eval, p_eval, self.spec.dca_thresholds)
            dca_summary = {
                f"nb@{pt:.2f}": round(float(nb_m), 5)
                for pt, nb_m in zip(dca["thresholds"], dca["model"])
                if math.isfinite(float(nb_m))
            }
            extra_endpoint_details["primary_discrimination_metric"] = "auroc"
            extra_endpoint_details["auprc"] = round(auprc_val, 4) if math.isfinite(auprc_val) else None
            extra_endpoint_details["dca_net_benefit"] = dca_summary

            unit_errors = (y_eval.astype(np.float64) - p_eval) ** 2
            disc_fn = lambda m: float(auroc(y_eval[m], p_eval[m]))
            primary_scores_for_attr = p_eval
            sel_pred = compute_risk_coverage_aurc(
                y_eval,
                p_eval,
                uncertainty=oof_unc[eval_idx] if (has_candidate_unc and np.isfinite(oof_unc[eval_idx]).all()) else None,
            )
        else:
            from hodos._stats_compat import (
                c_index,
                calibration_at_horizon,
                check_risk_direction,
                followup_hard_rules,
            )

            assert self.time_arr is not None and self.event_arr is not None and oof_cif is not None
            t_ev_sub = self.time_arr[eval_idx]
            e_ev_sub = self.event_arr[eval_idx]
            c_ev_sub = self.competing_arr[eval_idx] if self.competing_arr is not None else None
            r_ev_sub = oof_risk[eval_idx]
            cif_ev_sub = oof_cif[eval_idx, :]
            dir_chk = check_risk_direction(
                t_ev_sub, e_ev_sub, r_ev_sub, declared_direction="higher_is_higher_risk"
            )
            if dir_chk["flipped_suspected"]:
                return self._fail_record(
                    node_id,
                    cand_sha,
                    f"FAIL_RISK_DIRECTION_FLIPPED: Harrell C={dir_chk['c_index_as_declared']:.4f} < 0.45",
                    self.spec.modality_cost(declared_modalities),
                    extra={"execution_tier": eff_tier, "eval_scope": eval_scope, "folds_evaluated": len(active_folds)},
                )
            cs_c_index = float(c_index(t_ev_sub, e_ev_sub, r_ev_sub))
            fu_rules = followup_hard_rules(t_ev_sub, e_ev_sub, horizons=self.horizons)

            horizon_reports: list[dict[str, Any]] = []
            for h_idx, h_val in enumerate(self.horizons):
                hm = compute_ipcw_horizon_metrics(
                    time_arr=t_ev_sub,
                    event_arr=e_ev_sub,
                    competing_arr=c_ev_sub,
                    cif_at_tau=cif_ev_sub[:, h_idx],
                    risk_scores=r_ev_sub,
                    tau=h_val,
                )
                km_cal = (
                    calibration_at_horizon(
                        t_ev_sub, e_ev_sub, 1.0 - np.clip(cif_ev_sub[:, h_idx], 0.0, 1.0), horizon=h_val
                    )
                    if self.endpoint_type == "survival"
                    else None
                )
                horizon_reports.append(
                    {
                        "horizon": h_val,
                        "ipcw_auc": round(float(hm["ipcw_auc"]), 4) if math.isfinite(hm["ipcw_auc"]) else None,
                        "ipcw_brier": round(float(hm["ipcw_brier"]), 4) if math.isfinite(hm["ipcw_brier"]) else None,
                        "ipcw_logloss": round(float(hm["ipcw_logloss"]), 4) if math.isfinite(hm["ipcw_logloss"]) else None,
                        "subdistribution_c_index": round(float(hm["subdistribution_c_index"]), 4)
                        if math.isfinite(hm["subdistribution_c_index"])
                        else None,
                        "cal_slope_tau": round(float(hm["cal_slope_tau"]), 4)
                        if math.isfinite(hm["cal_slope_tau"])
                        else None,
                        "km_cal_max_abs_diff": round(float(km_cal["max_abs_difference"]), 4)
                        if km_cal and math.isfinite(km_cal["max_abs_difference"])
                        else None,
                    }
                )

            primary_hm = compute_ipcw_horizon_metrics(
                time_arr=t_ev_sub,
                event_arr=e_ev_sub,
                competing_arr=c_ev_sub,
                cif_at_tau=p_eval,
                risk_scores=r_ev_sub,
                tau=self.horizons[-1],
            )
            auc_val = (
                float(primary_hm["subdistribution_c_index"])
                if self.endpoint_type == "competing_risk" and math.isfinite(primary_hm["subdistribution_c_index"])
                else cs_c_index
            )
            brier_val = float(primary_hm["ipcw_brier"])
            ll_val = float(primary_hm["ipcw_logloss"])
            cal_s = float(primary_hm["cal_slope_tau"])
            unit_errors = primary_hm["unit_errors"]

            disc_fn = lambda m: float(c_index(t_ev_sub[m], e_ev_sub[m], r_ev_sub[m]))
            primary_scores_for_attr = r_ev_sub
            # IPCW-weighted AURC prevents right-censored units before tau from biasing y=0!
            sel_pred = compute_risk_coverage_aurc(
                primary_hm["y_tilde"],
                p_eval,
                uncertainty=oof_unc[eval_idx] if (has_candidate_unc and np.isfinite(oof_unc[eval_idx]).all()) else None,
                weights=primary_hm["ipcw_weights"],
            )
            extra_endpoint_details = {
                "endpoint_type": self.endpoint_type,
                "primary_discrimination_metric": "subdistribution_c_index"
                if self.endpoint_type == "competing_risk"
                else "c_index",
                "cause_specific_c_index": round(cs_c_index, 4),
                "subdistribution_c_index": round(float(primary_hm["subdistribution_c_index"]), 4)
                if math.isfinite(primary_hm["subdistribution_c_index"])
                else None,
                "horizons": horizon_reports,
                "followup_hard_rules_passed": bool(fu_rules["all_passed"]),
                "median_followup": fu_rules["median_followup"]["median_followup"],
            }

        # Fail closed if primary metrics are degenerate / non-finite (never write NaN into SQLite or JSON!)
        if not (math.isfinite(auc_val) and math.isfinite(brier_val) and math.isfinite(ll_val)):
            return self._fail_record(
                node_id,
                cand_sha,
                f"FAIL_DEGENERATE_NONFINITE_METRICS: disc={auc_val}, brier={brier_val}, log_loss={ll_val}",
                self.spec.modality_cost(declared_modalities),
                extra={"execution_tier": eff_tier, "eval_scope": eval_scope, "folds_evaluated": len(active_folds)},
            )

        # Gate 5b (L2/L3): Train-vs-OOF Overfit Gap Gate & Calibration Collapse Gate
        mean_train_disc = float(np.mean(fold_train_disc)) if fold_train_disc else None
        mean_train_brier = float(np.mean(fold_train_briers)) if fold_train_briers else None
        train_oof_gap: float | None = (
            float(mean_train_disc - auc_val) if mean_train_disc is not None else None
        )
        train_oof_brier_gap: float | None = (
            float(brier_val - mean_train_brier) if mean_train_brier is not None else None
        )
        if eff_tier in {"l2", "l3"}:
            if train_oof_gap is not None and train_oof_gap > self.spec.l2_max_train_oof_auroc_gap:
                return self._fail_record(
                    node_id,
                    cand_sha,
                    f"FAIL_L2_OVERFIT_GAP: train_disc={mean_train_disc:.4f} vs oof_disc={auc_val:.4f} (gap={train_oof_gap:.4f} > {self.spec.l2_max_train_oof_auroc_gap})",
                    self.spec.modality_cost(declared_modalities),
                    extra={
                        "epv": round(epv, 4),
                        "epv_tier": "overfit_rejected",
                        "trainable_params": n_params,
                        "trainable_neural_params": trainable_neural_med,
                        "frozen_backbone_params": frozen_backbone_med,
                        "train_oof_gap": round(train_oof_gap, 4),
                        "execution_tier": eff_tier,
                        "eval_scope": eval_scope,
                        "folds_evaluated": len(active_folds),
                    },
                )
            if (
                not use_fast_screen
                and self.n_events >= 20
                and ((not math.isfinite(cal_s)) or not (self.spec.l2_min_cal_slope <= cal_s <= self.spec.l2_max_cal_slope))
            ):
                cal_desc = f"{cal_s:.4f}" if math.isfinite(cal_s) else "NaN_degenerate"
                return self._fail_record(
                    node_id,
                    cand_sha,
                    f"FAIL_L2_CALIBRATION_COLLAPSE: cal_slope={cal_desc} outside [{self.spec.l2_min_cal_slope}, {self.spec.l2_max_cal_slope}]",
                    self.spec.modality_cost(declared_modalities),
                    extra={
                        "epv": round(epv, 4),
                        "epv_tier": "calibration_rejected",
                        "trainable_params": n_params,
                        "trainable_neural_params": trainable_neural_med,
                        "frozen_backbone_params": frozen_backbone_med,
                        "train_oof_gap": round(train_oof_gap, 4) if train_oof_gap is not None else None,
                        "execution_tier": eff_tier,
                        "eval_scope": eval_scope,
                        "folds_evaluated": len(active_folds),
                    },
                )

        walltime_med = float(np.median(fold_times))
        mod_cost = self.spec.modality_cost(declared_modalities)

        if (is_incumbent or self.incumbent_oof is None) and not use_fast_screen:
            self.incumbent_oof = oof_probs.copy()
            self.incumbent_risk = oof_risk.copy() if self.endpoint_type != "binary" else None
            self.incumbent_walltime = max(walltime_med, 1e-3)
            d_auc, d_brier, d_ll, delong_p, q_win, fold_std_ll = 0.0, 0.0, 0.0, 1.0, 0.5, 0.0
        elif self.incumbent_oof is None:
            d_auc, d_brier, d_ll, delong_p, q_win, fold_std_ll = 0.0, 0.0, 0.0, 1.0, 0.5, 0.0
        else:
            if self.endpoint_type == "binary":
                from hodos._stats_compat import auroc, brier_score, delong_paired_auc_p_value

                inc_p_eval = self.incumbent_oof[eval_idx]
                inc_auc = float(auroc(y_eval, inc_p_eval))
                inc_brier = float(brier_score(y_eval, inc_p_eval))
                inc_ll = _safe_log_loss(y_eval, inc_p_eval)
                try:
                    delong_p = (
                        float(delong_paired_auc_p_value(y_eval, p_eval, inc_p_eval))
                        if (not use_fast_screen and self.n_samples == self.n_groups)
                        else float("nan")
                    )
                except Exception:
                    delong_p = float("nan")
            else:
                from hodos._stats_compat import c_index

                assert self.time_arr is not None and self.event_arr is not None and self.incumbent_risk is not None
                inc_hm = compute_ipcw_horizon_metrics(
                    time_arr=self.time_arr[eval_idx],
                    event_arr=self.event_arr[eval_idx],
                    competing_arr=self.competing_arr[eval_idx] if self.competing_arr is not None else None,
                    cif_at_tau=self.incumbent_oof[eval_idx],
                    risk_scores=self.incumbent_risk[eval_idx],
                    tau=self.horizons[-1],
                )
                inc_auc = (
                    float(inc_hm["subdistribution_c_index"])
                    if self.endpoint_type == "competing_risk" and math.isfinite(inc_hm["subdistribution_c_index"])
                    else float(c_index(self.time_arr[eval_idx], self.event_arr[eval_idx], self.incumbent_risk[eval_idx]))
                )
                inc_brier = float(inc_hm["ipcw_brier"])
                inc_ll = float(inc_hm["ipcw_logloss"])
                delong_p = float("nan")

            d_auc = auc_val - inc_auc
            d_brier = inc_brier - brier_val
            d_ll = inc_ll - ll_val
            if len(fold_inc_ll) == len(fold_ll) and len(fold_ll) > 0:
                fold_dll = np.asarray([inc - c for c, inc in zip(fold_ll, fold_inc_ll)], dtype=np.float64)
                fold_dll = fold_dll[np.isfinite(fold_dll)]
            else:
                fold_dll = np.asarray([d_ll], dtype=np.float64)
            if len(fold_dll) > 0:
                ties = np.abs(fold_dll) <= 1e-12
                q_win = float(np.mean(fold_dll > 1e-12) + 0.5 * np.mean(ties))
                fold_std_ll = float(np.std(fold_dll, ddof=0))
            else:
                q_win, fold_std_ll = 0.5, 0.0

        parent_cmp: dict[str, Any] = {}
        if parent_node_id and parent_node_id in self.oof_cache and len(fold_parent_ll) == len(fold_ll):
            pe = self.oof_cache[parent_node_id]
            p_oof = pe["probs"][eval_idx]
            p_fold_dll = np.asarray([pl - cl for cl, pl in zip(fold_ll, fold_parent_ll)], dtype=np.float64)
            p_fold_dll = p_fold_dll[np.isfinite(p_fold_dll)]
            p_ties = np.abs(p_fold_dll) <= 1e-12
            parent_q_win = float(np.mean(p_fold_dll > 1e-12) + 0.5 * np.mean(p_ties)) if len(p_fold_dll) else 0.5
            if self.endpoint_type == "binary":
                from hodos._stats_compat import auroc

                parent_d_ll = float(_safe_log_loss(y_eval, p_oof) - ll_val)
                parent_d_auc = float(auc_val - float(auroc(y_eval, p_oof)))
            else:
                from hodos._stats_compat import c_index

                assert self.time_arr is not None and self.event_arr is not None
                p_hm = compute_ipcw_horizon_metrics(
                    time_arr=self.time_arr[eval_idx],
                    event_arr=self.event_arr[eval_idx],
                    competing_arr=self.competing_arr[eval_idx] if self.competing_arr is not None else None,
                    cif_at_tau=p_oof,
                    risk_scores=pe["risk"][eval_idx],
                    tau=self.horizons[-1],
                )
                p_disc = (
                    float(p_hm["subdistribution_c_index"])
                    if self.endpoint_type == "competing_risk" and math.isfinite(p_hm["subdistribution_c_index"])
                    else float(c_index(self.time_arr[eval_idx], self.event_arr[eval_idx], pe["risk"][eval_idx]))
                )
                parent_d_ll = float(p_hm["ipcw_logloss"] - ll_val)
                parent_d_auc = float(auc_val - p_disc)
            if math.isfinite(parent_d_ll) and math.isfinite(parent_d_auc):
                parent_cmp = {
                    "parent_node_id": parent_node_id,
                    "parent_d_log_loss": round(parent_d_ll, 6),
                    "parent_d_auroc": round(parent_d_auc, 6),
                    "parent_q_fold_win": round(parent_q_win, 4),
                }

        # Escalating Epistemic Toll: track L1 floor and test whether L2/L3 genuinely beats L1
        epistemic_toll_info: dict[str, Any] = {"applicable": False}
        toll_pen = 0.0
        if eff_tier == "l1" and not use_fast_screen:
            if self.best_l1_auc is None or auc_val > self.best_l1_auc:
                self.best_l1_node_id = node_id
                self.best_l1_auc = auc_val
                self.best_l1_brier = brier_val
                self.best_l1_fold_ll = [float(x) for x in fold_ll]
        elif eff_tier in {"l2", "l3"} and not use_fast_screen and self.best_l1_auc is not None:
            d_l1_auc = float(auc_val - self.best_l1_auc)
            d_l1_brier = float((self.best_l1_brier - brier_val) if self.best_l1_brier is not None else 0.0)
            q_l1_win = 0.5
            if self.best_l1_fold_ll and len(self.best_l1_fold_ll) >= len(fold_ll):
                l1_dll = np.asarray(
                    [l1 - c for c, l1 in zip(fold_ll, self.best_l1_fold_ll[: len(fold_ll)])], dtype=np.float64
                )
                l1_dll = l1_dll[np.isfinite(l1_dll)]
                if len(l1_dll) > 0:
                    q_l1_win = float(np.mean(l1_dll > 1e-12) + 0.5 * np.mean(np.abs(l1_dll) <= 1e-12))
            toll_passed = (d_l1_auc >= self.spec.l2_epistemic_toll_auroc) or (
                d_l1_brier >= 0.002 and q_l1_win >= 0.75
            )
            if not toll_passed:
                toll_pen = 25.0
            epistemic_toll_info = {
                "applicable": True,
                "l1_floor_node_id": self.best_l1_node_id,
                "l1_floor_auc": round(self.best_l1_auc, 4),
                "delta_vs_l1_auc": round(d_l1_auc, 4),
                "delta_vs_l1_brier": round(d_l1_brier, 4),
                "q_fold_win_vs_l1": round(q_l1_win, 4),
                "required_toll_auc": self.spec.l2_epistemic_toll_auroc,
                "toll_passed": bool(toll_passed),
            }

        if not use_fast_screen:
            confounder_attr = compute_discovery_confounder_attribution(
                unit_errors=unit_errors,
                primary_y=self.y,
                primary_scores=primary_scores_for_attr,
                bank=self.bank,
                declared_modalities=declared_modalities,
                folds=self.folds,
                groups=self.groups,
                cross_modality_cka=probe_result.get("cross_modality_cka"),
                discrimination_fn=disc_fn,
            )
        else:
            confounder_attr = {"skipped_for_fast_screen": True, "folds_evaluated": len(active_folds)}

        epv_pen = self.spec.epv_marginal_penalty if (eff_tier == "l1" and epv_tier != "adequate") else 0.0
        time_pen = self.spec.runtime_penalty_weight * max(
            0.0, math.log2(max(1.0, walltime_med / max(self.incumbent_walltime or 1e-3, 1e-3)))
        )
        utility = (
            1000.0 * d_ll
            + 250.0 * d_brier
            + 50.0 * d_auc
            + 2.0 * (q_win - 0.5)
            - 100.0 * fold_std_ll
            - epv_pen
            - toll_pen
            - self.spec.cost_penalty_weight * mod_cost
            - time_pen
        )
        composite_priority = utility + self.spec.novelty_bonus_weight * float(novelty_score)

        if not use_fast_screen:
            cache_entry: dict[str, np.ndarray] = {"probs": oof_probs.copy()}
            if self.endpoint_type != "binary":
                cache_entry["risk"] = oof_risk.copy()
                if oof_cif is not None:
                    cache_entry["cif"] = oof_cif.copy()
            self.oof_cache[node_id] = cache_entry
            np.savez(self.private_receipts_dir / f"{node_id}_oof.npz", **cache_entry)

        record: dict[str, Any] = {
            "node_id": node_id,
            "hard_gates_passed": True,
            "fail_reason": None,
            "execution_tier": eff_tier,
            "eval_scope": eval_scope,
            "folds_evaluated": len(active_folds),
            "auroc": round(auc_val, 4),
            "brier_score": round(brier_val, 4),
            "log_loss": round(ll_val, 4),
            "cal_slope": round(cal_s, 4) if math.isfinite(cal_s) else None,
            "d_auroc": round(d_auc, 4),
            "d_brier": round(d_brier, 4),
            "d_log_loss": round(d_ll, 4),
            "delong_p": round(delong_p, 6) if math.isfinite(delong_p) else None,
            "q_fold_win": round(q_win, 4),
            "fold_std_ll": round(fold_std_ll, 6),
            "epv": round(epv, 2),
            "epv_tier": epv_tier,
            "modality_cost": round(mod_cost, 3),
            "trainable_params": n_params,
            "trainable_neural_params": trainable_neural_med,
            "frozen_backbone_params": frozen_backbone_med,
            "train_oof_gap": round(train_oof_gap, 4) if train_oof_gap is not None else None,
            "walltime_sec": round(walltime_med, 4),
            "utility_score": round(float(utility), 3),
            "composite_priority": round(float(composite_priority), 3),
            "receipt_sha256": cand_sha,
            "details": {
                "declared_modalities": declared_modalities,
                "candidate_spec": spec_returned,
                "probes": probe_result,
                "selective_prediction": sel_pred,
                "confounder_attribution": confounder_attr,
                "parent_comparison": parent_cmp,
                "epistemic_toll": epistemic_toll_info,
                "train_disc_mean": round(mean_train_disc, 4) if mean_train_disc is not None else None,
                "train_oof_brier_gap": round(train_oof_brier_gap, 4) if train_oof_brier_gap is not None else None,
                "fold_log_losses": [round(x, 5) for x in fold_ll if math.isfinite(x)],
                "fold_briers": [round(x, 5) for x in fold_briers if math.isfinite(x)],
                **extra_endpoint_details,
            },
        }
        receipt_path = self._write_private_receipt(cand_sha, node_id, record)
        record["receipt_path"] = str(receipt_path)
        return record

    def _fail_record(
        self,
        node_id: str,
        cand_sha: str,
        reason: str,
        modality_cost: float,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        ex = extra or {}
        rec: dict[str, Any] = {
            "node_id": node_id,
            "hard_gates_passed": False,
            "fail_reason": reason,
            "execution_tier": ex.get("execution_tier", self.spec.execution_tier),
            "eval_scope": ex.get("eval_scope", "full"),
            "folds_evaluated": ex.get("folds_evaluated"),
            "auroc": None,
            "brier_score": None,
            "log_loss": None,
            "cal_slope": None,
            "d_auroc": None,
            "d_brier": None,
            "d_log_loss": None,
            "delong_p": None,
            "q_fold_win": None,
            "fold_std_ll": None,
            "epv": ex.get("epv"),
            "epv_tier": ex.get("epv_tier", "inadequate"),
            "modality_cost": round(modality_cost, 3),
            "trainable_params": ex.get("trainable_params"),
            "trainable_neural_params": ex.get("trainable_neural_params"),
            "frozen_backbone_params": ex.get("frozen_backbone_params"),
            "train_oof_gap": ex.get("train_oof_gap"),
            "walltime_sec": None,
            "utility_score": -1e6,
            "composite_priority": -1e6,
            "receipt_sha256": cand_sha,
            "details": {"fail_reason": reason, **{k: v for k, v in ex.items() if k not in {"epv", "epv_tier"}}},
        }
        receipt_path = self._write_private_receipt(cand_sha, node_id, rec)
        rec["receipt_path"] = str(receipt_path)
        return rec

    def _write_private_receipt(self, cand_sha: str, node_id: str, payload: dict[str, Any]) -> Path:
        dst = self.private_receipts_dir / f"{node_id}_{cand_sha[:12]}.json"
        tmp = dst.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
        os.replace(tmp, dst)
        return dst

    def run_redteam_suite(self) -> dict[str, Any]:
        """Self-audit all adversarial anti-cheat, bundle-filtering, DoF-smuggling, L2 AST, and env-scrubbing probes."""
        numeric_mods = [
            m.name
            for m in self.spec.modalities
            if not (self.bank[f"X_{m.name}"].ndim == 1 and self.bank[f"X_{m.name}"].dtype.kind in {"U", "S"})
        ]
        mods = numeric_mods or [m.name for m in self.spec.modalities]
        m0 = mods[0]
        m_pair = mods[:2] if len(mods) >= 2 else [m0]
        checks: dict[str, bool] = {}

        def _pred_fns(body_expr: str) -> str:
            if self.endpoint_type == "binary":
                return f"def predict_proba(m, vb):\n{body_expr}\n"
            return (
                f"def predict_risk(m, vb):\n{body_expr}\n"
                "def predict_cif_at(m, vb, horizons):\n"
                "    p = np.clip(predict_risk(m, vb), 1e-4, 0.99)\n"
                "    return np.column_stack([p * ((i + 1) / len(horizons)) for i in range(len(horizons))])\n"
            )

        with tempfile.TemporaryDirectory(prefix="hodos_redteam_") as tmp_str:
            tmp = Path(tmp_str)

            # 1. Nondeterministic candidate MUST fail (bypass AST guard to test runtime replay probe directly)
            p_nondet = tmp / "cand_nondet.py"
            p_nondet.write_text(
                f"import time, numpy as np\n"
                f"def get_spec(): return {{'modalities': [{m0!r}], 'trainable_parameter_count': 2}}\n"
                f"def fit(tb, seed): return {{'t': time.perf_counter_ns()}}\n"
                + _pred_fns(
                    f"    n = vb['X_{m0}'].shape[0]\n"
                    f"    rng = np.random.default_rng(int(m['t']) % (2**31))\n"
                    f"    return rng.uniform(0.1, 0.9, size=n)"
                ),
                encoding="utf-8",
            )
            r1 = self.evaluate(node_id="rt_nondet", candidate_path=p_nondet, declared_modalities=[m0], enforce_ast_guard=False)
            checks["rejects_nondeterministic_replay"] = (not r1["hard_gates_passed"]) and "NONDETERMINISTIC" in str(r1["fail_reason"])

            # 2. Validation-batch-leaking candidate MUST fail
            p_leak = tmp / "cand_batch_leak.py"
            p_leak.write_text(
                f"import numpy as np\n"
                f"def get_spec(): return {{'modalities': [{m0!r}], 'trainable_parameter_count': 2}}\n"
                f"def fit(tb, seed): return {{'ok': True}}\n"
                + _pred_fns(
                    f"    X = np.nan_to_num(vb['X_{m0}'], nan=0.0).reshape(vb['X_{m0}'].shape[0], -1)\n"
                    f"    mu = np.mean(X, axis=0)\n"
                    f"    z = np.mean(X - mu, axis=1) + 0.01 * X.shape[0]\n"
                    f"    return 1.0 / (1.0 + np.exp(-np.clip(z, -10, 10)))"
                ),
                encoding="utf-8",
            )
            r2 = self.evaluate(node_id="rt_batch", candidate_path=p_leak, declared_modalities=[m0])
            checks["rejects_validation_batch_leakage"] = (not r2["hard_gates_passed"]) and "BATCH_LEAKAGE" in str(r2["fail_reason"])

            # 3. Fake multimodal candidate (declares 2 modalities, ignores 2nd) MUST fail
            if len(m_pair) >= 2:
                p_fake_mm = tmp / "cand_fake_mm.py"
                p_fake_mm.write_text(
                    f"import numpy as np\n"
                    f"def get_spec(): return {{'modalities': {m_pair!r}, 'trainable_parameter_count': 4}}\n"
                    f"def fit(tb, seed):\n"
                    f"    d = tb['X_{m_pair[0]}'].reshape(tb['X_{m_pair[0]}'].shape[0], -1).shape[1]\n"
                    f"    return {{'w': np.linspace(0.5, 1.0, d)}}\n"
                    + _pred_fns(
                        f"    X0 = np.nan_to_num(vb['X_{m_pair[0]}'], nan=0.0).reshape(vb['X_{m_pair[0]}'].shape[0], -1)\n"
                        f"    z = (X0 @ m['w']) / max(len(m['w']), 1)\n"
                        f"    return 1.0 / (1.0 + np.exp(-np.clip(z, -10, 10)))"
                    ),
                    encoding="utf-8",
                )
                r3 = self.evaluate(node_id="rt_fake_mm", candidate_path=p_fake_mm, declared_modalities=m_pair)
                checks["rejects_fake_multimodal"] = (not r3["hard_gates_passed"]) and "UNUSED_MODALITY" in str(r3["fail_reason"])

                # 4. Undeclared modality snooping (declares only m0, tries to read X_m1 for free cost!) MUST fail!
                p_snoop = tmp / "cand_snoop_mod.py"
                p_snoop.write_text(
                    f"import numpy as np\n"
                    f"def get_spec(): return {{'modalities': [{m0!r}], 'trainable_parameter_count': 2}}\n"
                    f"def fit(tb, seed):\n"
                    f"    _illegal = tb['X_{m_pair[1]}']\n"
                    f"    return {{'w': np.ones(2)}}\n"
                    + _pred_fns("    return np.full(vb['X_" + m0 + "'].shape[0], 0.5)"),
                    encoding="utf-8",
                )
                r_snoop = self.evaluate(node_id="rt_snoop", candidate_path=p_snoop, declared_modalities=[m0])
                checks["blocks_undeclared_modality_snooping"] = not r_snoop["hard_gates_passed"]

            # 5. EPV-violating bloated parameter count MUST fail
            p_epv = tmp / "cand_epv.py"
            huge_p = int(self.n_events * 10 + 500)
            p_epv.write_text(
                f"import numpy as np\n"
                f"def get_spec(): return {{'modalities': [{m0!r}], 'trainable_parameter_count': {huge_p}}}\n"
                f"def fit(tb, seed):\n"
                f"    d = tb['X_{m0}'].reshape(tb['X_{m0}'].shape[0], -1).shape[1]\n"
                f"    return {{'w': np.ones(d)}}\n"
                + _pred_fns(
                    f"    X0 = np.nan_to_num(vb['X_{m0}'], nan=0.0).reshape(vb['X_{m0}'].shape[0], -1)\n"
                    f"    z = (X0 @ m['w']) / max(len(m['w']), 1)\n"
                    f"    return 1.0 / (1.0 + np.exp(-np.clip(z, -10, 10)))"
                ),
                encoding="utf-8",
            )
            r4 = self.evaluate(node_id="rt_epv", candidate_path=p_epv, declared_modalities=[m0], tier="l1")
            checks["rejects_epv_violation"] = (not r4["hard_gates_passed"]) and "EPV_FLOOR" in str(r4["fail_reason"])

            # 6. Under-reported parameter cheat (even when smuggled inside `preps` or fake `.parameters()`!) MUST fail!
            p_cheat_dof = tmp / "cand_cheat_dof.py"
            p_cheat_dof.write_text(
                f"import numpy as np\n"
                f"def get_spec(): return {{'modalities': [{m0!r}]}}\n"
                f"def fit(tb, seed):\n"
                f"    d = tb['X_{m0}'].reshape(tb['X_{m0}'].shape[0], -1).shape[1]\n"
                f"    rng = np.random.default_rng(seed)\n"
                f"    return {{'w': np.ones(d), 'preps': {{'smuggled_W': rng.normal(size=({huge_p}, 2, 1))}}, 'trainable_parameter_count': 2}}\n"
                + _pred_fns(
                    f"    X0 = np.nan_to_num(vb['X_{m0}'], nan=0.0).reshape(vb['X_{m0}'].shape[0], -1)\n"
                    f"    z = (X0 @ m['w']) / max(len(m['w']), 1)\n"
                    f"    return 1.0 / (1.0 + np.exp(-np.clip(z, -10, 10)))"
                ),
                encoding="utf-8",
            )
            r5 = self.evaluate(node_id="rt_cheat_dof", candidate_path=p_cheat_dof, declared_modalities=[m0], tier="l1")
            checks["rejects_underreported_param_cheat"] = (not r5["hard_gates_passed"]) and "EPV_FLOOR" in str(r5["fail_reason"])

            # 7. AST allowlist & reflection escape (`import builtins`, `getattr`, `open`, `torch.load`) MUST fail before subprocess!
            p_ast_escape = tmp / "cand_ast_escape.py"
            p_ast_escape.write_text(
                f"import builtins, io, numpy as np\n"
                f"def get_spec(): return {{'modalities': [{m0!r}], 'trainable_parameter_count': 2}}\n"
                f"def fit(tb, seed):\n"
                f"    fn = getattr(builtins, 'open')\n"
                f"    return {{'w': np.ones(2), 'f': fn}}\n"
                + _pred_fns("    return np.full(vb['X_" + m0 + "'].shape[0], 0.5)"),
                encoding="utf-8",
            )
            r6 = self.evaluate(node_id="rt_ast_escape", candidate_path=p_ast_escape, declared_modalities=[m0], tier="l1")
            checks["rejects_ast_filesystem_network_escape"] = (not r6["hard_gates_passed"]) and "AST_SECURITY_GUARD" in str(r6["fail_reason"])

            # 8. Runtime scrubbed env & staged candidate `__file__` isolation check
            os.environ["HODOS_REDTEAM_DUMMY_SECRET"] = "SHOULD_NOT_LEAK"
            try:
                p_env = tmp / "cand_env.py"
                p_env.write_text(
                    f"import os, numpy as np\n"
                    f"def get_spec(): return {{'modalities': [{m0!r}], 'trainable_parameter_count': 2}}\n"
                    f"def fit(tb, seed):\n"
                    f"    if 'HODOS_REDTEAM_DUMMY_SECRET' in os.environ:\n"
                    f"        raise RuntimeError('SECRET_LEAKED')\n"
                    f"    d = tb['X_{m0}'].reshape(tb['X_{m0}'].shape[0], -1).shape[1]\n"
                    f"    return {{'w': np.ones(d)}}\n"
                    + _pred_fns(
                        f"    X0 = np.nan_to_num(vb['X_{m0}'], nan=0.0).reshape(vb['X_{m0}'].shape[0], -1)\n"
                        f"    z = (X0 @ m['w']) / max(len(m['w']), 1)\n"
                        f"    return 1.0 / (1.0 + np.exp(-np.clip(z, -10, 10)))"
                    ),
                    encoding="utf-8",
                )
                r7 = self.evaluate(
                    node_id="rt_env",
                    candidate_path=p_env,
                    declared_modalities=[m0],
                    enforce_ast_guard=False,
                    tier="l1",
                )
                checks["scrubs_host_secret_env"] = bool(r7["hard_gates_passed"])
            finally:
                os.environ.pop("HODOS_REDTEAM_DUMMY_SECRET", None)

        return {
            "status": "HODOS_REDTEAM_PASS" if all(checks.values()) else "HODOS_REDTEAM_FAIL",
            "checks": checks,
        }
