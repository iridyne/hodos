"""Tamper-evident Single-Reveal Locked Confirmation Verifier (`hodos confirm`).

Hardened post-Gemini-Carbon Deep Review:
  1. Complete Pre-Receipt Static Validation: Checks `n_boot >= 100`, non-null SHA-256 hashes (cross-checked
     against `frontier.sqlite`), comparator file hashes, and `audit_candidate_ast` on ALL frozen scripts
     BEFORE writing `CONFIRMATION_CONSUMPTION_RECEIPT.json` — zero risk of burning the single-reveal lock
     on a static config/file error!
  2. Strict Modality & Path Isolation: Each arm's subprocess receives ONLY its declared `modalities`
     and runs on a staged temp copy of `candidate.py` under a uniform training `seed`.
  3. Rank-Invariant Studentized Romano-Wolf Max-T Cluster Permutation: Converts rank-based scores to
     fractional ranks before subject-cluster swaps (preserving strict monotone invariance across calibrated
     vs uncalibrated arms) and Studentizes per-arm gains across BOTH binary and survival/competing-risk endpoints.
  4. Cluster-Valid Significance & Safe Formatting: Uses cluster-bootstrap p-values (with exact tie handling
     `0.5 * P(d == 0)` and `<1/n_valid` Monte-Carlo floor display) as primary significance; suppresses
     unclustered i.i.d. DeLong p-values whenever `n_units > n_subjects`.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from hodos.grader.grader import (
    _ensure_shared_importable,
    _safe_log_loss,
    _scrubbed_env,
    compute_ipcw_horizon_metrics,
    compute_risk_coverage_aurc,
)
from hodos.grader.guard import audit_candidate_ast, audit_workspace_ast
from hodos.spec import SearchSpec, sha256_file
from hodos.store import FrontierStore
from hodos.workspace.worktree import compute_workspace_tree_sha256


def _atomic_write_json(dst: Path, payload: dict[str, Any]) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, dst)


def _fmt_f(val: Any, fmt: str = ".4f") -> str:
    if val is None:
        return "—"
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return "—"
    if not math.isfinite(fv):
        return "—"
    return format(fv, fmt)


def _fmt_p(p_val: float | None, n_valid: int) -> str:
    if p_val is None or not math.isfinite(float(p_val)):
        return "—"
    if float(p_val) <= 0.0 and n_valid > 0:
        return f"<{1.0 / n_valid:.4f}"
    return f"{float(p_val):.5f}"


def _fractional_ranks(values: np.ndarray) -> np.ndarray:
    """1-based average ranks scaled to (0, 1) so rank-based metrics are invariant to monotone calibration shifts."""
    v = np.asarray(values, dtype=np.float64)
    n = len(v)
    if n == 0:
        return v
    order = np.argsort(v, kind="mergesort")
    sv = v[order]
    ranks_sorted = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sv[j + 1] == sv[i]:
            j += 1
        ranks_sorted[i : j + 1] = ((i + j) / 2.0 + 0.5) / n
        i = j + 1
    out = np.empty(n, dtype=np.float64)
    out[order] = ranks_sorted
    return out


def _run_discovery_to_confirm_subprocess(
    *,
    candidate_path: Path,
    allowed_modalities: list[str],
    disc_bank: dict[str, np.ndarray],
    conf_bank: dict[str, np.ndarray],
    endpoint_type: str,
    horizons: list[float],
    timeout_sec: int,
    seed: int,
    tier: str = "l1",
    workspace_dir: Path | None = None,
    media_root: Path | None = None,
    gpu_replay_atol: float = 1e-4,
    gpu_batch_atol: float = 1e-4,
    sandbox_provider: Any | None = None,
    gpu_device: str = "auto",
) -> dict[str, Any]:
    """Fit on 100% Discovery bank and predict on label-blind Locked Confirmation inside isolated subprocess."""
    runner_path = (Path(__file__).resolve().parents[1] / "grader" / "runner.py").resolve()
    eff_tier = str(tier or "l1").strip().lower()
    replay_atol = 1e-12 if eff_tier == "l1" else float(gpu_replay_atol)
    batch_atol = 1e-9 if eff_tier == "l1" else float(gpu_batch_atol)

    with tempfile.TemporaryDirectory(prefix="hodos_confirm_") as tmp_str:
        tmp_dir = Path(tmp_str)
        code_dir = tmp_dir / "code"
        code_dir.mkdir(parents=True, exist_ok=True)
        if workspace_dir is not None:
            shutil.copytree(
                workspace_dir.resolve(),
                code_dir,
                dirs_exist_ok=True,
                ignore=lambda _s, names: {n for n in names if n in {".git", "__pycache__", ".pytest_cache"}},
            )
            staged_cand = code_dir / candidate_path.name
            staged_ws: Path | None = code_dir
        else:
            staged_cand = code_dir / "candidate.py"
            shutil.copy2(candidate_path.resolve(), staged_cand)
            staged_ws = None

        in_dir = tmp_dir / "in"
        out_dir = tmp_dir / "out"
        in_dir.mkdir(parents=True, exist_ok=True)
        out_dir.mkdir(parents=True, exist_ok=True)
        bundle_path = in_dir / "confirm_bundle.npz"
        out_path = out_dir / "confirm_output.json"

        _, inv_g = np.unique(disc_bank["groups"], return_inverse=True)
        payload: dict[str, np.ndarray] = {
            "train_groups": inv_g.astype(np.int64),
        }
        if endpoint_type == "binary":
            payload["train_y"] = np.asarray(disc_bank["y"], dtype=np.int64)
        else:
            payload["train_time"] = np.asarray(disc_bank["time"], dtype=np.float64)
            payload["train_event"] = np.asarray(disc_bank["event"], dtype=np.int64)
            if endpoint_type == "competing_risk" and "competing_event" in disc_bank:
                payload["train_competing_event"] = np.asarray(disc_bank["competing_event"], dtype=np.int64)

        for m in allowed_modalities:
            for pfx in ("X_", "M_", "Z_"):
                k = f"{pfx}{m}"
                if k in disc_bank and k in conf_bank:
                    payload[f"train_{k}"] = np.asarray(disc_bank[k])
                    payload[f"valid_{k}"] = np.asarray(conf_bank[k])
        np.savez(bundle_path, **payload)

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

        if sandbox_provider is not None:
            sb_res = sandbox_provider.run_fold(
                code_dir=code_dir,
                entry_filename=staged_cand.name,
                bundle_path=bundle_path,
                media_root=media_root.resolve() if media_root is not None else None,
                out_path=out_path,
                runner_args=[str(seed), "1", endpoint_type, json.dumps(horizons), *extra_flags],
                timeout_sec=timeout_sec,
                gpu_device=gpu_device,
            )
            if not sb_res.ok or not out_path.is_file():
                raise RuntimeError((sb_res.stderr or sb_res.stdout or "confirmation sandbox failed")[-600:].strip())
            return json.loads(out_path.read_text(encoding="utf-8"))

        cmd = [
            sys.executable,
            str(runner_path),
            str(staged_cand),
            str(bundle_path),
            str(out_path),
            str(seed),
            "1",
            endpoint_type,
            json.dumps(horizons),
            *extra_flags,
        ]
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            env=_scrubbed_env(tmp_dir),
            cwd=str(tmp_dir),
        )
        if proc.returncode != 0 or not out_path.is_file():
            err = (proc.stderr or proc.stdout or "confirmation subprocess failed")[-600:]
            raise RuntimeError(err.strip())
        return json.loads(out_path.read_text(encoding="utf-8"))


def _cluster_max_t_permutation_pvalue(
    *,
    groups: np.ndarray,
    arm_scores: dict[str, np.ndarray],
    selected_arm: str,
    anchor_arm: str,
    eval_disc_fn: Any,
    discovery_trials_m: int,
    n_perm: int = 300,
    seed: int = 20261216,
) -> dict[str, Any]:
    """Rank-invariant Studentized Romano-Wolf Max-T Subject-Cluster Permutation multiplicity test.

    1. Maps every arm's continuous prediction vector to empirical fractional ranks in (0, 1) before
       within-subject paired swaps, preserving monotone rank invariance across different probability/risk scales.
    2. Studentizes each competing arm's gain `T_k = g_k / sigma_k` across the permutation distribution so
       high-variance unimodal arms cannot drown out low-variance anchored multimodal arms.
    """
    rng = np.random.default_rng(seed)
    ranked_scores = {k: _fractional_ranks(v) for k, v in arm_scores.items()}
    anchor_r = ranked_scores[anchor_arm]
    sel_r = ranked_scores[selected_arm]
    obs_sel_disc = float(eval_disc_fn(sel_r))
    obs_anc_disc = float(eval_disc_fn(anchor_r))
    obs_gain = obs_sel_disc - obs_anc_disc

    uniq_g, inv = np.unique(groups, return_inverse=True)
    n_g = len(uniq_g)
    n_units = len(groups)

    # Single-draw random-score 95th percentile AND max-of-M independent random draws floor
    rand_draws = []
    for _ in range(max(120, discovery_trials_m * 4)):
        rs = rng.uniform(0.0, 1.0, size=n_units)
        val = float(eval_disc_fn(rs))
        if math.isfinite(val):
            rand_draws.append(val)
    rand_single_p95 = float(np.quantile(rand_draws, 0.95)) if rand_draws else 0.5
    m_eff = max(1, int(discovery_trials_m))
    if len(rand_draws) >= m_eff:
        # Expected 95th percentile of best-of-M pure noise trials
        max_of_m = [
            max(rng.choice(rand_draws, size=m_eff, replace=True).tolist()) for _ in range(200)
        ]
        rand_max_m_p95 = float(np.quantile(max_of_m, 0.95))
    else:
        rand_max_m_p95 = rand_single_p95

    if selected_arm == anchor_arm or len(arm_scores) < 2:
        return {
            "discovery_trials_M": discovery_trials_m,
            "n_frozen_comparators_controlled": 0,
            "observed_gain_vs_anchor": round(obs_gain, 5),
            "studentized_max_t_adjusted_p_value": 1.0 if obs_gain <= 0 else None,
            "n_permutations": 0,
            "random_single_null_p95": round(rand_single_p95, 4),
            "random_max_of_M_null_p95": round(rand_max_m_p95, 4),
            "beats_random_max_of_M_p95": bool(obs_sel_disc > rand_max_m_p95),
        }

    non_anchor_keys = [k for k in ranked_scores.keys() if k != anchor_arm]
    perm_matrix = np.full((n_perm, len(non_anchor_keys)), np.nan, dtype=np.float64)
    for b_idx in range(n_perm):
        flips = rng.integers(0, 2, size=n_g) == 1
        swap_mask = flips[inv]
        for k_idx, k in enumerate(non_anchor_keys):
            cand_r = ranked_scores[k]
            s_a = np.where(swap_mask, anchor_r, cand_r)
            s_b = np.where(swap_mask, cand_r, anchor_r)
            perm_matrix[b_idx, k_idx] = float(eval_disc_fn(s_a) - eval_disc_fn(s_b))

    valid_rows = np.all(np.isfinite(perm_matrix), axis=1)
    pm_valid = perm_matrix[valid_rows]
    if len(pm_valid) < 10:
        return {
            "discovery_trials_M": discovery_trials_m,
            "n_frozen_comparators_controlled": len(non_anchor_keys),
            "observed_gain_vs_anchor": round(obs_gain, 5),
            "studentized_max_t_adjusted_p_value": None,
            "n_permutations": int(len(pm_valid)),
            "random_single_null_p95": round(rand_single_p95, 4),
            "random_max_of_M_null_p95": round(rand_max_m_p95, 4),
            "beats_random_max_of_M_p95": bool(obs_sel_disc > rand_max_m_p95),
        }

    arm_sds = np.maximum(np.std(pm_valid, axis=0, ddof=1), 1e-5)
    sel_col = non_anchor_keys.index(selected_arm)
    obs_t_sel = obs_gain / float(arm_sds[sel_col])
    max_t_null = np.max(pm_valid / arm_sds[None, :], axis=1)
    exceed = int(np.sum(max_t_null >= obs_t_sel - 1e-12))
    adj_p = float((exceed + 1) / (len(pm_valid) + 1))

    return {
        "discovery_trials_M": discovery_trials_m,
        "n_frozen_comparators_controlled": len(non_anchor_keys),
        "observed_gain_vs_anchor": round(obs_gain, 5),
        "observed_studentized_t": round(float(obs_t_sel), 4),
        "studentized_max_t_adjusted_p_value": round(adj_p, 5),
        "n_permutations": int(len(pm_valid)),
        "random_single_null_p95": round(rand_single_p95, 4),
        "random_max_of_M_null_p95": round(rand_max_m_p95, 4),
        "beats_random_max_of_M_p95": bool(obs_sel_disc > rand_max_m_p95),
    }


def run_single_reveal_confirmation(
    *,
    spec: SearchSpec,
    store: FrontierStore,
    workdir: Path,
    container_dir: Path,
    n_boot: int = 2000,
    seed: int = 20261216,
    sandbox_provider: Any | None = None,
) -> dict[str, Any]:
    """Execute single-use Locked Confirmation evaluation with pre-validated write-receipt-before-read & Kanon CIs."""
    if n_boot < 100:
        raise ValueError(f"`n_boot` must be >= 100 for reliable percentile intervals (got {n_boot})")

    _ensure_shared_importable(spec.research_kit_path)
    container = container_dir.resolve()
    contract_path = container / "evidence" / "CONTRACT.json"
    if not contract_path.is_file():
        raise FileNotFoundError(f"Frozen CONTRACT.json not found at {contract_path}")

    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    interlock = store.get_meta("interlock", {})

    if spec.locked_confirmation_path is None or not spec.locked_confirmation_path.is_file():
        raise FileNotFoundError(
            "No `locked_confirmation_path` configured or file missing; cannot run single-reveal confirmation."
        )
    conf_path = spec.locked_confirmation_path.resolve()
    disc_path = spec.discovery_bank_path.resolve()
    if conf_path == disc_path:
        raise RuntimeError("SECURITY VIOLATION: locked_confirmation_path aliases discovery_bank_path")

    # 1. Fail-closed Single-Reveal Check BEFORE anything else
    container_receipt_path = container / "evidence" / "CONFIRMATION_CONSUMPTION_RECEIPT.json"
    workdir_lock_path = workdir.resolve() / "locked_confirmation_consumed.json"
    existing_store_lock = store.get_meta("locked_confirmation_consumed")
    if container_receipt_path.is_file() or workdir_lock_path.is_file() or existing_store_lock:
        raise RuntimeError(
            "SINGLE_REVEAL_ALREADY_CONSUMED: Locked Confirmation pool has already been unsealed once for this study! "
            "Post-hoc re-evaluation is strictly prohibited under Kanon PRE_TRAINING_FREEZE_STANDARD."
        )

    def _safe_container_path(rel_path: str, label: str) -> Path:
        rp = Path(rel_path)
        if not rel_path or rp.is_absolute() or ".." in rp.parts or "\\" in rel_path:
            raise RuntimeError(f"SECURITY VIOLATION: invalid contract path for {label}: {rel_path!r}")
        resolved = (container / rp).resolve()
        try:
            resolved.relative_to(container)
        except ValueError as exc:
            raise RuntimeError(f"SECURITY VIOLATION: contract path escapes container for {label}: {rel_path!r}") from exc
        return resolved

    # 2. Complete Static Cryptographic & AST Validation of ALL Frozen Scripts/Workspaces BEFORE committing receipt!
    disc_prov = contract["discovery_provenance"]
    selected_node_id = disc_prov["selected_node_id"]
    selected_mods = list(disc_prov["modalities"])
    selected_tier = str(disc_prov.get("execution_tier") or "l1").strip().lower()
    ws_rel_dir = disc_prov.get("workspace_bundle_rel_dir")
    expected_ws_tree_sha = disc_prov.get("workspace_tree_sha256")
    selected_ws_dir: Path | None = None

    store_node = store.get_node(selected_node_id)
    if store_node is None:
        raise RuntimeError(
            f"TAMPER DETECTED: selected_node_id `{selected_node_id}` not found in authoritative frontier.sqlite!"
        )
    if store_node.get("hard_gates_passed") != 1 or str(store_node.get("eval_scope") or "full") != "full":
        raise RuntimeError(
            f"TAMPER DETECTED: selected_node_id `{selected_node_id}` is not a passing full-K node in frontier.sqlite!"
        )

    if ws_rel_dir:
        selected_ws_dir = _safe_container_path(str(ws_rel_dir), "workspace_bundle_rel_dir")
        if not selected_ws_dir.is_dir():
            raise FileNotFoundError(f"Frozen L3 workspace bundle missing: {selected_ws_dir}")
        live_tree_sha, _ = compute_workspace_tree_sha256(selected_ws_dir)
        if not expected_ws_tree_sha or live_tree_sha != expected_ws_tree_sha:
            raise RuntimeError(
                f"TAMPER DETECTED: L3 workspace bundle Merkle SHA-256 ({live_tree_sha}) != CONTRACT.json ({expected_ws_tree_sha})!"
            )
        store_tree_sha = (store_node.get("details") or {}).get("workspace_tree_sha256")
        if not store_tree_sha or live_tree_sha != store_tree_sha:
            raise RuntimeError(
                f"TAMPER DETECTED: L3 workspace bundle Merkle SHA-256 ({live_tree_sha}) != frontier.sqlite ({store_tree_sha})!"
            )
        frozen_cand = selected_ws_dir / "hodos_entry.py"
        if not frozen_cand.is_file():
            raise FileNotFoundError(f"Frozen L3 entry missing: {frozen_cand}")
        live_cand_sha = sha256_file(frozen_cand)
        cand_ast = audit_workspace_ast(selected_ws_dir, tier=selected_tier)
    else:
        frozen_cand = container / "code" / "candidate_frozen.py"
        if not frozen_cand.is_file():
            raise FileNotFoundError(f"Frozen candidate missing: {frozen_cand}")
        live_cand_sha = sha256_file(frozen_cand)
        cand_ast = audit_candidate_ast(frozen_cand.read_text(encoding="utf-8"), tier=selected_tier)

    expected_cand_sha = contract.get("inputs", {}).get("code/candidate_frozen.py")
    if not expected_cand_sha or live_cand_sha != expected_cand_sha:
        raise RuntimeError(
            f"TAMPER DETECTED: `code/candidate_frozen.py` SHA-256 ({live_cand_sha}) != CONTRACT.json ({expected_cand_sha})!"
        )
    if store_node.get("receipt_sha256") and live_cand_sha != store_node["receipt_sha256"]:
        raise RuntimeError(
            f"TAMPER DETECTED: `code/candidate_frozen.py` SHA-256 ({live_cand_sha}) != frontier.sqlite ({store_node['receipt_sha256']})!"
        )
    if not cand_ast.ok:
        raise RuntimeError(f"SECURITY VIOLATION in frozen candidate: {cand_ast.violations[:5]}")

    live_disc_sha = sha256_file(disc_path)
    expected_disc_sha = interlock.get("discovery_bank_sha256")
    if not expected_disc_sha or live_disc_sha != expected_disc_sha:
        raise RuntimeError(
            f"TAMPER DETECTED: Discovery bank SHA-256 ({live_disc_sha}) != init interlock ({expected_disc_sha})!"
        )

    live_conf_sha = sha256_file(conf_path)
    expected_conf_sha = interlock.get("locked_confirmation_sha256")
    if not expected_conf_sha or live_conf_sha != expected_conf_sha:
        raise RuntimeError(
            f"TAMPER DETECTED: Locked Confirmation bank SHA-256 ({live_conf_sha}) != init interlock ({expected_conf_sha})!"
        )

    # Verify volume_ref media manifest integrity if applicable BEFORE burning single-reveal lock
    if interlock.get("media_manifest_sha256"):
        from hodos.spec import validate_discovery_bank_and_interlock

        live_il = validate_discovery_bank_and_interlock(spec)
        if live_il.get("media_manifest_sha256") != interlock.get("media_manifest_sha256"):
            raise RuntimeError("TAMPER DETECTED: media_store_root volume_ref manifest SHA-256 changed since init!")

    disc_metrics_meta = disc_prov["discovery_metrics_exploratory_only"]
    arms_to_run: list[dict[str, Any]] = [
        {
            "node_id": selected_node_id,
            "role": "selected_champion",
            "tier": selected_tier,
            "workspace_dir": selected_ws_dir,
            "modalities": selected_mods,
            "tag": f"{selected_node_id}:{'+'.join(selected_mods)}:{disc_prov['backbone_family']}+{disc_prov['fusion_head']}",
            "path": frozen_cand,
            "discovery_primary_disc": disc_metrics_meta.get("primary_discrimination", disc_metrics_meta.get("auroc")),
            "discovery_brier": disc_metrics_meta.get("brier_score"),
        }
    ]
    for ca in contract.get("comparator_artifacts", []):
        c_path = _safe_container_path(str(ca["rel_path"]), f"comparator:{ca['node_id']}")
        c_tier = str(ca.get("execution_tier") or "l1").strip().lower()
        c_ws_dir: Path | None = (
            _safe_container_path(str(ca["workspace_rel_dir"]), f"comparator_ws:{ca['node_id']}")
            if ca.get("workspace_rel_dir")
            else None
        )
        if not c_path.is_file():
            raise FileNotFoundError(f"Frozen comparator missing: {c_path}")
        live_c_sha = sha256_file(c_path)
        if live_c_sha != ca["sha256"]:
            raise RuntimeError(f"TAMPER DETECTED: comparator {ca['rel_path']} SHA-256 mismatch!")
        c_store_node = store.get_node(ca["node_id"])
        if c_store_node is None or (c_store_node.get("receipt_sha256") and live_c_sha != c_store_node["receipt_sha256"]):
            raise RuntimeError(f"TAMPER DETECTED: comparator `{ca['node_id']}` SHA-256 != frontier.sqlite!")
        if c_ws_dir is not None:
            c_live_tree, _ = compute_workspace_tree_sha256(c_ws_dir)
            c_store_tree = (c_store_node.get("details") or {}).get("workspace_tree_sha256")
            if c_live_tree != ca.get("workspace_tree_sha256") or not c_store_tree or c_live_tree != c_store_tree:
                raise RuntimeError(f"TAMPER DETECTED: comparator workspace {ca['workspace_rel_dir']} Merkle SHA-256 mismatch!")
            c_ast = audit_workspace_ast(c_ws_dir, tier=c_tier)
        else:
            c_ast = audit_candidate_ast(c_path.read_text(encoding="utf-8"), tier=c_tier)
        if not c_ast.ok:
            raise RuntimeError(f"SECURITY VIOLATION in comparator {ca['rel_path']}: {c_ast.violations[:5]}")
        arms_to_run.append(
            {
                "node_id": ca["node_id"],
                "role": "comparator",
                "tier": c_tier,
                "workspace_dir": c_ws_dir,
                "modalities": list(ca["modalities"]),
                "tag": ca["tag"],
                "path": c_path,
                "discovery_primary_disc": ca.get("discovery_primary_discrimination", ca.get("discovery_auroc")),
                "discovery_brier": ca.get("discovery_brier"),
            }
        )

    # 3. WRITE-RECEIPT-BEFORE-READ: All static checks passed; atomically commit irreversible single-reveal lock!
    discovery_m = store.count_real_evaluations()
    consumption_receipt = {
        "status": "LOCKED_CONFIRMATION_UNSEALED",
        "unsealed_at_utc": datetime.now(timezone.utc).isoformat(),
        "study_name": spec.study_name,
        "selected_node_id": selected_node_id,
        "candidate_sha256": live_cand_sha,
        "locked_confirmation_sha256": live_conf_sha,
        "discovery_total_real_evals_M": discovery_m,
        "governance_regime": interlock.get("governance_regime"),
        "hodos_commit": contract.get("hodos_commit"),
        "kanon_commit": contract.get("kanon_commit"),
    }
    _atomic_write_json(container_receipt_path, consumption_receipt)
    _atomic_write_json(workdir_lock_path, consumption_receipt)
    store.set_meta("locked_confirmation_consumed", consumption_receipt)

    # 4. Open Discovery and Locked Confirmation banks & run isolated label-blind evaluation under uniform seed
    with np.load(disc_path, allow_pickle=False) as dl:
        disc_bank = {k: np.asarray(dl[k]) for k in dl.files}
    with np.load(conf_path, allow_pickle=False) as cl:
        conf_bank = {k: np.asarray(cl[k]) for k in cl.files}

    overlap = set(disc_bank["groups"].tolist()) & set(conf_bank["groups"].tolist())
    if overlap:
        raise RuntimeError(f"SECURITY VIOLATION: {len(overlap)} overlapping subject group IDs between Discovery and Confirmation!")

    ep = spec.endpoint_type.strip().lower()
    horizons = list(spec.eval_horizons)
    conf_groups = np.asarray(conf_bank["groups"])
    n_conf_units = len(conf_groups)
    n_conf_subjects = int(len(np.unique(conf_groups)))
    is_clustered = n_conf_units > n_conf_subjects

    raw_outputs: dict[str, dict[str, Any]] = {}
    for arm in arms_to_run:
        res = _run_discovery_to_confirm_subprocess(
            candidate_path=arm["path"],
            allowed_modalities=arm["modalities"],
            disc_bank=disc_bank,
            conf_bank=conf_bank,
            endpoint_type=ep,
            horizons=horizons,
            timeout_sec=max(spec.per_eval_timeout_sec, 180),
            seed=seed,  # Uniform training seed across all arms for noise-free paired comparison!
            tier=arm.get("tier", "l1"),
            workspace_dir=arm.get("workspace_dir"),
            media_root=spec.media_store_root,
            gpu_replay_atol=spec.gpu_replay_atol,
            gpu_batch_atol=spec.gpu_batch_invariance_atol,
            sandbox_provider=sandbox_provider,
            gpu_device=spec.gpu_device,
        )
        if not res.get("deterministic_replay_pass") or not res.get("batch_invariance_pass"):
            raise RuntimeError(
                f"Confirmation integrity probe failed on `{arm['node_id']}`: "
                f"replay={res.get('deterministic_replay_pass')}, batch_inv={res.get('batch_invariance_pass')}"
            )
        raw_outputs[arm["node_id"]] = res

    # Resolve anchor baseline arm cleanly
    anchor_mod_name = spec.anchor_modality()
    anchor_candidates = [a["node_id"] for a in arms_to_run if a["modalities"] == [anchor_mod_name]]
    if anchor_candidates:
        anchor_id = anchor_candidates[0]
    elif "n001" in raw_outputs:
        anchor_id = "n001"
    elif len(arms_to_run) > 1:
        anchor_id = arms_to_run[1]["node_id"]
    else:
        anchor_id = selected_node_id

    arm_reports: dict[str, Any] = {}
    paired_vs_comparators: dict[str, Any] = {}
    followup_warning_note = ""

    if ep == "binary":
        from hodos._stats_compat import (
            auroc,
            bootstrap_metric,
            brier_score,
            calibration_intercept,
            calibration_slope,
            decision_curve,
            delong_paired_auc_p_value,
            paired_bootstrap,
        )

        conf_y = np.asarray(conf_bank["y"], dtype=np.int64)
        n_conf_events = int(np.sum(conf_y == 1))
        arm_probs: dict[str, np.ndarray] = {}

        for arm in arms_to_run:
            nid = arm["node_id"]
            ro = raw_outputs[nid]
            p = np.asarray(ro["probs"], dtype=np.float64)
            arm_probs[nid] = p
            u = np.asarray(ro["uncertainties"], dtype=np.float64) if ro.get("uncertainties") is not None else None

            auc_ci = bootstrap_metric(
                conf_y, p, "auroc", resampling_unit=conf_groups, resampling_unit_name="subject_id", n_boot=n_boot, seed=seed
            )
            auprc_ci = bootstrap_metric(
                conf_y, p, "auprc", resampling_unit=conf_groups, resampling_unit_name="subject_id", n_boot=n_boot, seed=seed
            )
            brier_ci = bootstrap_metric(
                conf_y, p, "brier_score", resampling_unit=conf_groups, resampling_unit_name="subject_id", n_boot=n_boot, seed=seed
            )
            cal_s = float(calibration_slope(conf_y, np.clip(p, 1e-6, 1.0 - 1e-6)))
            cal_i = float(calibration_intercept(conf_y, np.clip(p, 1e-6, 1.0 - 1e-6)))
            dca = decision_curve(conf_y, p, spec.dca_thresholds)
            aurc = compute_risk_coverage_aurc(conf_y, p, uncertainty=u)

            disc_auc_prev = arm.get("discovery_primary_disc")
            arm_reports[nid] = {
                "node_id": nid,
                "role": arm["role"],
                "tag": arm["tag"],
                "auroc": auc_ci.as_dict(),
                "auprc": auprc_ci.as_dict(),
                "brier_score": brier_ci.as_dict(),
                "log_loss": round(_safe_log_loss(conf_y, p), 5),
                "calibration_slope": round(cal_s, 4) if math.isfinite(cal_s) else None,
                "calibration_intercept": round(cal_i, 4) if math.isfinite(cal_i) else None,
                "dca_net_benefit": {
                    f"nb@{pt:.2f}": round(float(nb), 5) for pt, nb in zip(dca["thresholds"], dca["model"]) if math.isfinite(float(nb))
                },
                "selective_prediction_aurc": aurc,
                "trainable_params_audited": ro["trainable_parameter_count"],
                "discovery_to_confirm_auroc_delta": round(float(auc_ci.point) - float(disc_auc_prev), 4)
                if disc_auc_prev is not None
                else None,
            }

        sel_p = arm_probs[selected_node_id]
        for arm in arms_to_run:
            cid = arm["node_id"]
            if cid == selected_node_id:
                continue
            cp = arm_probs[cid]
            d_auc = paired_bootstrap(
                conf_y, sel_p, cp, "auroc", resampling_unit=conf_groups, resampling_unit_name="subject_id", n_boot=n_boot, seed=seed
            )
            d_brier = paired_bootstrap(
                conf_y, sel_p, cp, "brier_score", resampling_unit=conf_groups, resampling_unit_name="subject_id", n_boot=n_boot, seed=seed
            )
            # Suppress row-level i.i.d. DeLong when multiple units are nested per subject cluster!
            dl_p = float(delong_paired_auc_p_value(conf_y, sel_p, cp)) if not is_clustered else float("nan")
            paired_vs_comparators[cid] = {
                "comparator_tag": arm["tag"],
                "delta_auroc": d_auc.as_dict(),
                "delta_auroc_p_display": _fmt_p(d_auc.p_value, d_auc.n_valid),
                "delta_brier": d_brier.as_dict(),
                "delta_brier_p_display": _fmt_p(d_brier.p_value, d_brier.n_valid),
                "delong_p_value": round(dl_p, 6) if math.isfinite(dl_p) else None,
                "delong_note": "omitted_due_to_within_subject_clustering (use paired cluster-bootstrap p_value)"
                if is_clustered
                else "iid_subject_level_delong",
            }

        multiplicity_audit = _cluster_max_t_permutation_pvalue(
            groups=conf_groups,
            arm_scores=arm_probs,
            selected_arm=selected_node_id,
            anchor_arm=anchor_id,
            eval_disc_fn=lambda s: float(auroc(conf_y, s)),
            discovery_trials_m=discovery_m,
            n_perm=min(400, max(200, n_boot // 4)),
            seed=seed,
        )
    else:
        from hodos import _stats_compat as R
        from hodos._stats_compat import c_index, followup_hard_rules

        conf_time = np.asarray(conf_bank["time"], dtype=np.float64)
        conf_event = np.asarray(conf_bank["event"], dtype=np.int64)
        conf_comp = (
            np.asarray(conf_bank["competing_event"], dtype=np.int64)
            if ep == "competing_risk" and "competing_event" in conf_bank
            else np.zeros_like(conf_event)
        )
        n_conf_events = int(np.sum(conf_event == 1))
        tau_star = horizons[-1]
        fu = followup_hard_rules(conf_time, conf_event, horizons=horizons)
        if not fu["all_passed"]:
            followup_warning_note = (
                f"Kanon `followup_hard_rules` flagged failed checks {fu['failed']} at horizon {tau_star:g} "
                f"(reverse-KM median follow-up = {fu['median_followup']['median_followup']}); interpret tail horizon metrics with caution."
            )

        arm_risks: dict[str, np.ndarray] = {}
        arm_cifs: dict[str, np.ndarray] = {}
        boot_indices = list(R.cluster_bootstrap_indices(conf_groups, n_obs=n_conf_units, n_boot=n_boot, seed=seed))

        for arm in arms_to_run:
            nid = arm["node_id"]
            ro = raw_outputs[nid]
            r_vec = np.asarray(ro["risk_scores"], dtype=np.float64)
            c_vec = np.asarray(ro["probs"], dtype=np.float64)
            arm_risks[nid] = r_vec
            arm_cifs[nid] = c_vec

            hm = compute_ipcw_horizon_metrics(
                time_arr=conf_time,
                event_arr=conf_event,
                competing_arr=conf_comp,
                cif_at_tau=c_vec,
                risk_scores=r_vec,
                tau=tau_star,
            )
            cs_c = float(c_index(conf_time, conf_event, r_vec))
            pt_disc = float(hm["subdistribution_c_index"]) if ep == "competing_risk" else cs_c
            pt_brier = float(hm["ipcw_brier"])

            boot_c, boot_b = [], []
            for idx in boot_indices:
                if int(np.sum(conf_event[idx] == 1)) < 2:
                    continue
                b_hm = compute_ipcw_horizon_metrics(
                    time_arr=conf_time[idx],
                    event_arr=conf_event[idx],
                    competing_arr=conf_comp[idx],
                    cif_at_tau=c_vec[idx],
                    risk_scores=r_vec[idx],
                    tau=tau_star,
                )
                c_b = (
                    float(b_hm["subdistribution_c_index"])
                    if ep == "competing_risk"
                    else float(c_index(conf_time[idx], conf_event[idx], r_vec[idx]))
                )
                if math.isfinite(c_b):
                    boot_c.append(c_b)
                if math.isfinite(b_hm["ipcw_brier"]):
                    boot_b.append(float(b_hm["ipcw_brier"]))

            disc_prev = arm.get("discovery_primary_disc")
            arm_reports[nid] = {
                "node_id": nid,
                "role": arm["role"],
                "tag": arm["tag"],
                "primary_horizon": tau_star,
                "c_index": {
                    "value": round(pt_disc, 4) if math.isfinite(pt_disc) else None,
                    "ci_low": round(float(np.quantile(boot_c, 0.025)), 4) if len(boot_c) >= 2 else None,
                    "ci_high": round(float(np.quantile(boot_c, 0.975)), 4) if len(boot_c) >= 2 else None,
                    "n_boot": n_boot,
                    "n_boot_valid": len(boot_c),
                    "n_clusters": n_conf_subjects,
                    "resampling_unit": "subject_id",
                },
                "cause_specific_c_index": round(cs_c, 4) if math.isfinite(cs_c) else None,
                "ipcw_brier_tau": {
                    "value": round(pt_brier, 4) if math.isfinite(pt_brier) else None,
                    "ci_low": round(float(np.quantile(boot_b, 0.025)), 4) if len(boot_b) >= 2 else None,
                    "ci_high": round(float(np.quantile(boot_b, 0.975)), 4) if len(boot_b) >= 2 else None,
                },
                "ipcw_auc_tau": round(float(hm["ipcw_auc"]), 4) if math.isfinite(hm["ipcw_auc"]) else None,
                "calibration_slope_tau": round(float(hm["cal_slope_tau"]), 4) if math.isfinite(hm["cal_slope_tau"]) else None,
                "followup_hard_rules_passed": bool(fu["all_passed"]),
                "followup_failed_rules": fu["failed"],
                "trainable_params_audited": ro["trainable_parameter_count"],
                "discovery_to_confirm_c_index_delta": round(pt_disc - float(disc_prev), 4)
                if (disc_prev is not None and math.isfinite(pt_disc))
                else None,
            }

        sel_r, sel_c = arm_risks[selected_node_id], arm_cifs[selected_node_id]
        for arm in arms_to_run:
            cid = arm["node_id"]
            if cid == selected_node_id:
                continue
            cr, cc = arm_risks[cid], arm_cifs[cid]
            d_cs = []
            for idx in boot_indices:
                if int(np.sum(conf_event[idx] == 1)) < 2:
                    continue
                if ep == "competing_risk":
                    h_a = compute_ipcw_horizon_metrics(
                        time_arr=conf_time[idx],
                        event_arr=conf_event[idx],
                        competing_arr=conf_comp[idx],
                        cif_at_tau=sel_c[idx],
                        risk_scores=sel_r[idx],
                        tau=tau_star,
                    )["subdistribution_c_index"]
                    h_b = compute_ipcw_horizon_metrics(
                        time_arr=conf_time[idx],
                        event_arr=conf_event[idx],
                        competing_arr=conf_comp[idx],
                        cif_at_tau=cc[idx],
                        risk_scores=cr[idx],
                        tau=tau_star,
                    )["subdistribution_c_index"]
                else:
                    h_a = c_index(conf_time[idx], conf_event[idx], sel_r[idx])
                    h_b = c_index(conf_time[idx], conf_event[idx], cr[idx])
                if math.isfinite(h_a) and math.isfinite(h_b):
                    d_cs.append(float(h_a - h_b))
            arr_d = np.asarray(d_cs, dtype=np.float64)
            if len(arr_d) >= 2:
                # Exact Kanon tie-symmetric two-sided bootstrap p-value (`p_lt + 0.5 * p_eq`)!
                p_lt = float(np.mean(arr_d < 0))
                p_gt = float(np.mean(arr_d > 0))
                p_eq = float(np.mean(arr_d == 0))
                p_val: float | None = min(1.0, 2.0 * min(p_lt + 0.5 * p_eq, p_gt + 0.5 * p_eq))
            else:
                p_val = None
            p_disp = _fmt_p(p_val, len(arr_d))
            v_sel = arm_reports[selected_node_id]["c_index"]["value"]
            v_cmp = arm_reports[cid]["c_index"]["value"]
            diff_pt = round(float(v_sel) - float(v_cmp), 4) if (v_sel is not None and v_cmp is not None) else None
            paired_vs_comparators[cid] = {
                "comparator_tag": arm["tag"],
                "delta_c_index": {
                    "difference": diff_pt,
                    "ci_low": round(float(np.quantile(arr_d, 0.025)), 4) if len(arr_d) >= 2 else None,
                    "ci_high": round(float(np.quantile(arr_d, 0.975)), 4) if len(arr_d) >= 2 else None,
                    "p_value": round(p_val, 5) if p_val is not None else None,
                    "p_value_display": p_disp,
                },
            }

        def _surv_rank_disc(rank_s: np.ndarray) -> float:
            if ep == "competing_risk":
                return float(
                    compute_ipcw_horizon_metrics(
                        time_arr=conf_time,
                        event_arr=conf_event,
                        competing_arr=conf_comp,
                        cif_at_tau=np.clip(rank_s, 1e-4, 1.0 - 1e-4),
                        risk_scores=rank_s,
                        tau=tau_star,
                    )["subdistribution_c_index"]
                )
            return float(c_index(conf_time, conf_event, rank_s))

        multiplicity_audit = _cluster_max_t_permutation_pvalue(
            groups=conf_groups,
            arm_scores=arm_risks,
            selected_arm=selected_node_id,
            anchor_arm=anchor_id,
            eval_disc_fn=_surv_rank_disc,
            discovery_trials_m=discovery_m,
            n_perm=min(300, max(150, n_boot // 4)),
            seed=seed,
        )

    results_payload = {
        "status": "LOCKED_CONFIRMATION_COMPLETE",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "study_name": spec.study_name,
        "endpoint_type": ep,
        "selected_node_id": selected_node_id,
        "confirmation_cohort": {
            "n_units": n_conf_units,
            "n_subjects": n_conf_subjects,
            "n_primary_events": n_conf_events,
            "is_clustered_multi_unit_per_subject": is_clustered,
            "resampling_unit": "subject_id",
            "n_bootstrap": n_boot,
        },
        "discovery_budget_provenance": {
            "governance_regime": interlock.get("governance_regime"),
            "total_discovery_evals_M": discovery_m,
            "max_evals_cap": interlock.get("max_evals_cap"),
        },
        "followup_warning": followup_warning_note or None,
        "multiplicity_and_null_audit": multiplicity_audit,
        "arms": arm_reports,
        "paired_comparisons_selected_minus_comparator": paired_vs_comparators,
    }

    res_json_path = container / "evidence" / "results" / "CONFIRMATION_RESULTS.json"
    _atomic_write_json(res_json_path, results_payload)

    sel_rep = arm_reports[selected_node_id]
    lines = [
        f"# Single-Reveal Locked Confirmation Report — {spec.study_name} (`{selected_node_id}`)\n",
        f"- **Unsealed At (UTC)**: `{consumption_receipt['unsealed_at_utc']}` (Irreversible Single-Use Receipt Recorded)",
        f"- **Confirmation Cohort**: $n={n_conf_units}$ units / ${n_conf_subjects}$ independent subjects / $E={n_conf_events}$ primary events (`{n_boot}`x subject-cluster bootstrap 95% CI)",
        f"- **Discovery Multiplicity Provenance**: $M={discovery_m}$ total Discovery evaluations under `{interlock.get('governance_regime')}`",
    ]
    if followup_warning_note:
        lines.append(f"\n> **WARNING (Follow-up Horizon Rule)**: {followup_warning_note}")
    lines.append("\n## 1. Confirmed Performance Across Pre-Frozen Arms\n")

    if ep == "binary":
        lines.append("| Arm | Role | AUROC (95% CI) | Brier (95% CI) | Cal Slope | Disc→Conf ΔAUC |")
        lines.append("|---|---|---|---|---:|---:|")
        for _nid, rep in arm_reports.items():
            a = rep["auroc"]
            b = rep["brier_score"]
            d_gen = _fmt_f(rep["discovery_to_confirm_auroc_delta"], "+.4f")
            lines.append(
                f"| `{rep['tag']}` | `{rep['role']}` | "
                f"{_fmt_f(a['value'])} [{_fmt_f(a['ci_low'])}, {_fmt_f(a['ci_high'])}] | "
                f"{_fmt_f(b['value'])} [{_fmt_f(b['ci_low'])}, {_fmt_f(b['ci_high'])}] | "
                f"{_fmt_f(rep['calibration_slope'])} | {d_gen} |"
            )
        lines.append("\n## 2. Paired Comparisons (`Selected - Comparator`, Subject-Cluster Bootstrap)\n")
        for _cid, pc in paired_vs_comparators.items():
            da = pc["delta_auroc"]
            db = pc["delta_brier"]
            dl_suffix = f", i.i.d. DeLong $p={pc['delong_p_value']}$" if pc["delong_p_value"] is not None else ""
            lines.append(
                f"- **vs `{pc['comparator_tag']}`**: ΔAUROC = `{_fmt_f(da['difference'], '+.4f')}` "
                f"[{_fmt_f(da['ci_low'], '+.4f')}, {_fmt_f(da['ci_high'], '+.4f')}] "
                f"(cluster-bootstrap $p={pc['delta_auroc_p_display']}${dl_suffix}); "
                f"ΔBrier = `{_fmt_f(db['difference'], '+.5f')}` "
                f"[{_fmt_f(db['ci_low'], '+.5f')}, {_fmt_f(db['ci_high'], '+.5f')}] ($p={pc['delta_brier_p_display']}$)"
            )
    else:
        c_lbl = "Subdist C-index" if ep == "competing_risk" else "Harrell C-index"
        lines.append(f"| Arm | Role | {c_lbl} (95% CI) | IPCW Brier(τ) (95% CI) | Cal Slope(τ) | Disc→Conf ΔC |")
        lines.append("|---|---|---|---|---:|---:|")
        for _nid, rep in arm_reports.items():
            c = rep["c_index"]
            b = rep["ipcw_brier_tau"]
            dc = _fmt_f(rep["discovery_to_confirm_c_index_delta"], "+.4f")
            lines.append(
                f"| `{rep['tag']}` | `{rep['role']}` | "
                f"{_fmt_f(c['value'])} [{_fmt_f(c['ci_low'])}, {_fmt_f(c['ci_high'])}] | "
                f"{_fmt_f(b['value'])} [{_fmt_f(b['ci_low'])}, {_fmt_f(b['ci_high'])}] | "
                f"{_fmt_f(rep['calibration_slope_tau'])} | {dc} |"
            )
        lines.append("\n## 2. Paired Comparisons (`Selected - Comparator`, Subject-Cluster Bootstrap)\n")
        for _cid, pc in paired_vs_comparators.items():
            dc = pc["delta_c_index"]
            lines.append(
                f"- **vs `{pc['comparator_tag']}`**: ΔC-index = `{_fmt_f(dc['difference'], '+.4f')}` "
                f"[{_fmt_f(dc['ci_low'], '+.4f')}, {_fmt_f(dc['ci_high'], '+.4f')}] "
                f"(cluster-bootstrap $p={dc['p_value_display']}$)"
            )

    lines.append(f"\n## 3. Multiplicity & Random-Search Null Calibration\n\n- `{json.dumps(multiplicity_audit)}`\n")
    report_md_path = container / "CONFIRMATION_REPORT.md"
    report_md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return {
        "status": "LOCKED_CONFIRMATION_COMPLETE",
        "selected_node_id": selected_node_id,
        "results_json_path": str(res_json_path),
        "report_md_path": str(report_md_path),
        "consumption_receipt_path": str(container_receipt_path),
        "selected_summary": sel_rep,
        "multiplicity_audit": multiplicity_audit,
    }
