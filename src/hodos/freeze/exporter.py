"""Export a human-selected Hodos discovery node into a frozen `Kanon` CONTRACT.json container + Akribeia Dual-Track Brief."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from hodos.spec import SearchSpec, sha256_file
from hodos.store import FrontierStore
from hodos.workspace.worktree import compute_workspace_tree_sha256


def _git_provenance(repo_path: Path) -> dict[str, Any]:
    """Capture HEAD commit SHA and working-tree cleanliness (plus diff SHA-256 if dirty)."""
    try:
        head = subprocess.check_output(
            ["git", "-C", str(repo_path), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return {"commit": "UNAVAILABLE", "clean": None, "dirty_diff_sha256": None}

    try:
        status_out = subprocess.check_output(
            ["git", "-C", str(repo_path), "status", "--porcelain"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        is_clean = len(status_out) == 0
        diff_sha = None
        if not is_clean:
            diff_bytes = subprocess.check_output(
                ["git", "-C", str(repo_path), "diff", "HEAD"],
                stderr=subprocess.DEVNULL,
            )
            payload = status_out.encode("utf-8") + b"\n---\n" + diff_bytes
            diff_sha = hashlib.sha256(payload).hexdigest()
        return {"commit": head, "clean": is_clean, "dirty_diff_sha256": diff_sha}
    except Exception:
        return {"commit": head, "clean": None, "dirty_diff_sha256": None}


def _redact_interlock_paths(interlock: dict[str, Any]) -> dict[str, Any]:
    """Strip host-specific absolute filesystem paths before writing shareable `AUDIT_TRAIL.json`."""
    clean = dict(interlock)
    for k in ("discovery_bank_path", "locked_confirmation_path", "media_store_root"):
        val = clean.get(k)
        if val:
            clean[k] = f"REDACTED_LOCAL_PATH/{Path(str(val)).name}"
    return clean


def _primary_disc_metric_name(endpoint_type: str) -> str:
    ep = endpoint_type.strip().lower()
    if ep == "binary":
        return "auroc"
    if ep == "competing_risk":
        return "subdistribution_c_index"
    return "c_index"


def _render_decision_brief(
    *,
    spec: SearchSpec,
    interlock: dict[str, Any],
    selected: dict[str, Any],
    pareto: dict[str, Any],
    all_nodes: list[dict[str, Any]],
    comparators: list[str],
    frozen_date: str,
    frozen_cand_sha: str,
    git_clean_warning: str,
    ceiling_status: dict[str, Any] | None = None,
) -> str:
    """Render <1-page Akribeia H-018 clinician/PI binary decision brief (`DECISION_BRIEF.md`)."""
    t1 = pareto.get("reliable_anchor")
    t2 = pareto.get("frontier_champion")
    disc_name = "AUROC" if spec.endpoint_type == "binary" else ("Subdist C-index" if spec.endpoint_type == "competing_risk" else "Harrell C-index")

    def _fmt_row(label: str, r: dict[str, Any] | None) -> str:
        if not r:
            return f"| {label} | — | — | — | — | — | — |"
        return (
            f"| {label} | `{r['node_id']}` | `{'+'.join(r['modalities'])}` | "
            f"`{r['backbone_family']}+{r['fusion_head']}` | {r.get('auroc')} | {r.get('brier_score')} | "
            f"{r.get('epv')} (`{r.get('epv_tier')}`) / Cost `{r.get('modality_cost')}` |"
        )

    sel_det = selected.get("details") or {}
    conf_attr = sel_det.get("confounder_attribution") or {}
    subgroups = conf_attr.get("subgroups") or {}
    cka = sel_det.get("probes", {}).get("cross_modality_cka") or {}
    aurc = sel_det.get("selective_prediction") or {}

    pruned_or_neg = [
        f"- `{r['node_id']}` (`{'+'.join(r['modalities'])}`, `{r['backbone_family']}+{r['fusion_head']}`): `{r['status']}` — {r.get('status_reason', '')}"
        for r in all_nodes
        if r.get("status") in {"PRUNED_NO_INCREMENTAL_GAIN", "FAILED_GATE"}
    ]
    neg_block = "\n".join(pruned_or_neg[:8]) if pruned_or_neg else "- None (all evaluated nodes passed incremental & hard gates)."

    sub_lines = [
        f"- Subgroup `{sname}` ($n={sval['n_units']}$): mean error={sval['mean_error']}, ratio vs cohort={sval['error_ratio_vs_cohort']}x, disc={sval['discrimination']}"
        for sname, sval in subgroups.items()
    ]
    sub_block = "\n".join(sub_lines) if sub_lines else "- No pre-declared `S_<subgroup>` masks supplied in Discovery bank."

    warn_banner = f"\n> **WARNING (Git Provenance)**: {git_clean_warning}\n" if git_clean_warning else ""

    ceil_block = ""
    if ceiling_status:
        cf = ceiling_status.get("cross_family_convergence") or {}
        knn = ceiling_status.get("knn_ber_audit") or {}
        av = ceiling_status.get("anytime_valid_meter") or {}
        ceil_block = (
            f"\n## 4. Data Ceiling & Stopping Audit (Discovery Pool — Anti-Validation-Erosion Radar)\n\n"
            f"- **Stopping Light**: `{ceiling_status.get('status')}` — {ceiling_status.get('reason')}\n"
            f"- **80%-Power Minimum Detectable Effect ($\\Delta_{{\\text{{MDE}}}}$)**: `{ceiling_status.get('delta_mde_80pct_power')}` "
            f"(Recent gain: `{ceiling_status.get('recent_disc_gain')}`)\n"
            f"- **Cross-Family Convergence**: `{cf.get('n_distinct_families')}` distinct families | "
            f"min Spearman $\\rho$ = `{cf.get('min_spearman_corr')}` | equal-weight ensemble residual gain = `{cf.get('ensemble_residual_gain')}`\n"
            f"- **Irreducible Local Overlap ($k$NN BER Proxy)**: BER floor = `{knn.get('knn_ber_lower_bound')}` "
            f"(opposite-outcome neighbor rate = `{knn.get('knn_opposite_outcome_rate')}`)\n"
            f"- **Anytime-Valid Sequential e-value**: `{av.get('e_value_remaining_gain')}`\n"
        )

    return (
        f"# Hodos Decision Brief — {spec.study_name} (`{selected['node_id']}`)\n"
        f"{warn_banner}\n"
        f"- **Frozen Date**: `{frozen_date}` | **Endpoint**: `{spec.primary_endpoint}` (`{spec.endpoint_type}`)\n"
        f"- **Cohort & Governance**: $n={interlock.get('n_samples')}$ units / ${interlock.get('n_groups')}$ subjects / "
        f"$E={interlock.get('n_events_minority')}$ subject-level events across ${interlock.get('n_folds_or_sites')}$ folds | "
        f"Regime `{interlock.get('governance_regime')}` ({len([r for r in all_nodes if r.get('eval_id') is not None])} / {interlock.get('max_evals_cap')} budget used)\n"
        f"- **Selected Frozen Candidate**: `{selected['node_id']}` (SHA-256 `{frozen_cand_sha[:16]}...`)\n\n"
        f"## 1. Two-Track Pareto Comparison (Discovery Exploratory Only — DO NOT Cite as Confirmation)\n\n"
        f"| Track | Node | Modalities | Architecture | {disc_name} | Brier | EPV / Clinical Cost |\n"
        f"|---|---|---|---|---:|---:|---|\n"
        f"{_fmt_row('Track 1 · Parsimonious Anchor', t1)}\n"
        f"{_fmt_row('Track 2 · High-Novelty Frontier', t2)}\n"
        f"{_fmt_row('**Selected for Confirmation**', selected)}\n\n"
        f"## 2. Operating Envelope, Redundancy & Confounder Audit (Discovery Pool)\n\n"
        f"- **Selective Prediction (`AURC_Brier`)**: `{aurc.get('aurc_brier')}` (gain vs random `{aurc.get('aurc_brier_gain_vs_random')}`, 60%-coverage Brier `{aurc.get('selective_brier_at_60pct')}`)\n"
        f"- **Cross-Modality Linear CKA**: `{json.dumps(cka)}`\n"
        f"- **Residual Site ICC**: `{conf_attr.get('residual_site_icc', 0.0)}` | **Steering Tags**: `{conf_attr.get('steering_tags', [])}`\n"
        f"{sub_block}\n\n"
        f"## 3. Honest Negative & Pruned Branches (Preserved for Supplement Disclosure)\n\n"
        f"{neg_block}\n"
        f"{ceil_block}\n"
        f"## 5. Binary Sign-Off Gate Before Single-Reveal Confirmation\n\n"
        f"- Pre-Registered Frozen Comparator Arms ({len(comparators)} comparators): `{comparators}`\n"
        f"- Execute ONCE after PI/clinician approval:\n"
        f"  `python -m hodos confirm --workdir <workdir> --container <this_container_dir>`\n"
    )


def export_frozen_contract(
    *,
    spec: SearchSpec,
    store: FrontierStore,
    node_id: str,
    out_container_dir: Path,
    require_clean_git: bool = False,
) -> dict[str, Any]:
    """Create a `Kanon`-compliant pre-training frozen experiment container + Dual-Track Brief for Confirmation."""
    node = store.get_node(node_id)
    if node is None:
        raise ValueError(f"Node `{node_id}` not found in frontier store")
    if node.get("hard_gates_passed") != 1:
        raise ValueError(
            f"Cannot freeze node `{node_id}`: failed hard scientific gates ({node.get('fail_reason')})"
        )
    if str(node.get("eval_scope") or "full") != "full":
        raise ValueError(
            f"Cannot freeze node `{node_id}`: eval_scope={node.get('eval_scope')!r} (only full-K evaluated nodes may be frozen)"
        )

    hodos_repo = Path(__file__).resolve().parents[3]
    hodos_git = _git_provenance(hodos_repo)
    kanon_git = _git_provenance(spec.research_kit_path)
    if require_clean_git and (hodos_git.get("clean") is False or kanon_git.get("clean") is False):
        raise RuntimeError(
            f"Refusing to freeze under `--require-clean-git`: hodos_clean={hodos_git.get('clean')}, kanon_clean={kanon_git.get('clean')}"
        )

    git_clean_warning = ""
    if hodos_git.get("clean") is False:
        git_clean_warning = f"Hodos working tree had uncommitted edits at freeze time (diff_sha256={str(hodos_git.get('dirty_diff_sha256'))[:12]})."

    cand_src = Path(node["candidate_path"])
    if not cand_src.is_file():
        raise FileNotFoundError(f"Candidate source file missing: {cand_src}")

    out_dir = out_container_dir.resolve()
    code_dir = out_dir / "code"
    comp_code_dir = code_dir / "comparators"
    ev_dir = out_dir / "evidence"
    comp_code_dir.mkdir(parents=True, exist_ok=True)
    ev_dir.mkdir(parents=True, exist_ok=True)

    is_l3_bundle = (
        str(node.get("execution_tier") or "l1").lower() == "l3"
        and cand_src.parent.name == "workspace_bundle"
        and cand_src.name == "hodos_entry.py"
    )
    frozen_workspace_tree_sha: str | None = None
    frozen_workspace_files: dict[str, str] = {}
    if is_l3_bundle:
        bundle_out = code_dir / "workspace_bundle"
        if bundle_out.exists():
            shutil.rmtree(bundle_out)
        shutil.copytree(
            cand_src.parent,
            bundle_out,
            ignore=lambda _s, names: {n for n in names if n in {".git", "__pycache__", ".pytest_cache"}},
        )
        frozen_cand = bundle_out / "hodos_entry.py"
        frozen_cand_sha = sha256_file(frozen_cand)
        frozen_workspace_tree_sha, frozen_workspace_files = compute_workspace_tree_sha256(bundle_out)
        # Keep backward-compatible copy of entry file at `code/candidate_frozen.py` as well
        shutil.copy2(frozen_cand, code_dir / "candidate_frozen.py")
    else:
        frozen_cand = code_dir / "candidate_frozen.py"
        shutil.copy2(cand_src, frozen_cand)
        frozen_cand_sha = sha256_file(frozen_cand)

    interlock = store.get_meta("interlock", {})
    all_nodes = store.list_nodes_with_evals()
    passed_nodes = [r for r in all_nodes if r.get("hard_gates_passed") == 1]
    pareto = store.compute_two_track_pareto(
        brier_se_mult=spec.parsimony_brier_se_mult,
        brier_abs_tol=spec.parsimony_abs_tol,
        max_auc_drop=spec.parsimony_max_auc_drop,
    )
    t1_id = pareto["reliable_anchor"]["node_id"] if pareto.get("reliable_anchor") else None
    disc_metric_key = _primary_disc_metric_name(spec.endpoint_type)

    # Build comparator arms (strictly excluding `node_id` itself and fast-screen probes!) and freeze their code
    comparators: list[str] = []
    comparator_artifacts: list[dict[str, Any]] = []
    for r in passed_nodes:
        if str(r.get("eval_scope") or "full") != "full":
            continue
        nid = r["node_id"]
        if nid == node_id:
            continue
        is_mandatory = len(r["modalities"]) == 1 or nid in {node.get("parent_id"), t1_id}
        if not is_mandatory:
            continue
        tag = f"{nid}:{'+'.join(r['modalities'])}:{r['backbone_family']}+{r['fusion_head']}"
        if tag not in comparators and r.get("candidate_path") and Path(r["candidate_path"]).is_file():
            comparators.append(tag)
            r_cand = Path(r["candidate_path"])
            r_is_l3 = str(r.get("execution_tier") or "l1").lower() == "l3" and r_cand.parent.name == "workspace_bundle"
            if r_is_l3:
                dst_ws = comp_code_dir / f"{nid}_workspace"
                if dst_ws.exists():
                    shutil.rmtree(dst_ws)
                shutil.copytree(r_cand.parent, dst_ws, ignore=lambda _s, names: {n for n in names if n in {".git", "__pycache__"}})
                c_tree_sha, _ = compute_workspace_tree_sha256(dst_ws)
                dst_c = dst_ws / "hodos_entry.py"
                rel_p = f"code/comparators/{nid}_workspace/hodos_entry.py"
                ws_rel = f"code/comparators/{nid}_workspace"
            else:
                dst_c = comp_code_dir / f"{nid}.py"
                shutil.copy2(r_cand, dst_c)
                c_tree_sha = None
                rel_p = f"code/comparators/{nid}.py"
                ws_rel = None
            comparator_artifacts.append(
                {
                    "node_id": nid,
                    "tag": tag,
                    "execution_tier": str(r.get("execution_tier") or "l1"),
                    "modalities": r["modalities"],
                    "backbone_family": r["backbone_family"],
                    "fusion_head": r["fusion_head"],
                    "rel_path": rel_p,
                    "workspace_rel_dir": ws_rel,
                    "workspace_tree_sha256": c_tree_sha,
                    "sha256": sha256_file(dst_c),
                    "primary_discrimination_metric": disc_metric_key,
                    "discovery_primary_discrimination": r.get("auroc"),
                    "discovery_brier": r.get("brier_score"),
                }
            )

    inputs_map: dict[str, str] = {
        "code/candidate_frozen.py": frozen_cand_sha,
    }
    if is_l3_bundle and frozen_workspace_tree_sha is not None:
        inputs_map["code/workspace_bundle (Merkle tree SHA-256)"] = frozen_workspace_tree_sha
        for rel_f, f_sha in sorted(frozen_workspace_files.items()):
            inputs_map[f"code/workspace_bundle/{rel_f}"] = f_sha
    for ca in comparator_artifacts:
        inputs_map[ca["rel_path"]] = ca["sha256"]
        if ca.get("workspace_tree_sha256"):
            inputs_map[f"{ca['workspace_rel_dir']} (Merkle tree SHA-256)"] = ca["workspace_tree_sha256"]
    if interlock.get("discovery_bank_sha256"):
        inputs_map["discovery_bank (private, SHA-256 only)"] = interlock["discovery_bank_sha256"]
    if interlock.get("locked_confirmation_sha256"):
        inputs_map["locked_confirmation_bank (private, SHA-256 only)"] = interlock["locked_confirmation_sha256"]

    frozen_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    metrics_list = (
        ["auroc", "auprc", "brier_score", "log_loss", "calibration_slope", "decision_curve", "aurc_brier"]
        if spec.endpoint_type == "binary"
        else ["c_index", "subdistribution_c_index", "ipcw_auc_tau", "ipcw_brier_tau", "cal_slope_tau"]
    )

    project_git = _git_provenance(out_dir.parent)
    selected_tag = f"{node_id}:{'+'.join(node['modalities'])}:{node['backbone_family']}+{node['fusion_head']}"
    contract: dict[str, Any] = {
        "frozen_on": frozen_date,
        "contract_source": "hodos_freeze_v1.0",
        "study_name": spec.study_name,
        "research_question": spec.clinical_question,
        "endpoint_type": spec.endpoint_type,
        "split_policy": "subject_grouped_outer_folds",
        "group_id_field": "groups",
        "primary_discrimination_metric": disc_metric_key,
        "eval_horizons": spec.eval_horizons,
        "dca_thresholds": spec.dca_thresholds,
        "inputs": inputs_map,
        "primary_endpoint": spec.primary_endpoint,
        "metrics": metrics_list,
        "selected_arm": selected_tag,
        "comparators": comparators,
        "comparator_artifacts": comparator_artifacts,
        "data_roles": {
            "discovery_pool": "hodos_adaptive_exploration_only (NEVER report as confirmation)",
            "confirmation_pool": "locked_single_reveal_holdout"
            if interlock.get("locked_confirmation_path")
            else "nested_cv_bounded_disclosure",
        },
        "stop_rules": [
            "Confirmation pool may be evaluated ONCE via `hodos confirm` (write-receipt-before-read); zero post-hoc retuning permitted.",
            f"EPV floor enforced via Kanon shared.evidence.sample_size (adequate >= {spec.min_epv_adequate}, hard floor >= {spec.min_epv_hard_floor}).",
            "Preserve and report negative/neutral paired incremental CIs honestly without dropping comparator arms.",
        ],
        "budget": {
            "discovery_governance_regime": interlock.get("governance_regime"),
            "discovery_total_real_evals": store.count_real_evaluations(),
            "discovery_max_evals_cap": interlock.get("max_evals_cap"),
        },
        "code_commit": project_git["commit"],
        "hodos_commit": hodos_git["commit"],
        "hodos_git_clean": hodos_git["clean"],
        "hodos_dirty_diff_sha256": hodos_git["dirty_diff_sha256"],
        "kanon_commit": kanon_git["commit"],
        "research_kit_commit": kanon_git["commit"],
        "discovery_provenance": {
            "selected_node_id": node_id,
            "parent_node_id": node.get("parent_id"),
            "execution_tier": str(node.get("execution_tier") or "l1"),
            "workspace_bundle_rel_dir": "code/workspace_bundle" if is_l3_bundle else None,
            "workspace_tree_sha256": frozen_workspace_tree_sha,
            "commit_sha": node.get("commit_sha"),
            "modalities": node["modalities"],
            "temporal_policy": node["temporal_policy"],
            "backbone_family": node["backbone_family"],
            "fusion_head": node["fusion_head"],
            "missingness_policy": node["missingness_policy"],
            "discovery_metrics_exploratory_only": {
                "primary_discrimination_metric": disc_metric_key,
                "primary_discrimination": node.get("auroc"),
                "auroc": node.get("auroc") if spec.endpoint_type == "binary" else None,
                "c_index": node.get("auroc") if spec.endpoint_type != "binary" else None,
                "brier_score": node.get("brier_score"),
                "log_loss": node.get("log_loss"),
                "cal_slope": node.get("cal_slope"),
                "epv": node.get("epv"),
                "epv_tier": node.get("epv_tier"),
                "modality_cost": node.get("modality_cost"),
                "trainable_params": node.get("trainable_params"),
                "receipt_sha256": node.get("receipt_sha256"),
            },
            "confounder_attribution": node.get("details", {}).get("confounder_attribution", {}),
            "governance_note": interlock.get("governance_note"),
        },
    }

    contract_path = ev_dir / "CONTRACT.json"
    contract_path.write_text(json.dumps(contract, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Akribeia H-018 Track B: Machine-verifiable Audit Trail with private paths redacted!
    audit_trail = {
        "study_name": spec.study_name,
        "endpoint_type": spec.endpoint_type,
        "primary_discrimination_metric": disc_metric_key,
        "exported_at_utc": datetime.now(timezone.utc).isoformat(),
        "selected_node_id": node_id,
        "interlock": _redact_interlock_paths(interlock),
        "two_track_pareto": {
            "reliable_anchor": pareto["reliable_anchor"]["node_id"] if pareto.get("reliable_anchor") else None,
            "frontier_champion": pareto["frontier_champion"]["node_id"] if pareto.get("frontier_champion") else None,
            "brier_non_inferiority_tol": pareto.get("brier_non_inferiority_tol"),
        },
        "operator_ttl_telemetry": store.get_meta("operator_ttl_telemetry", {}),
        "ceiling_monitor": store.get_meta("ceiling_status", {}),
        "ablation_probe_audit": store.get_meta("ablation_probe_audit", []),
        "all_attempted_arms": [
            {
                "node_id": r["node_id"],
                "parent_id": r.get("parent_id"),
                "execution_tier": r.get("execution_tier", "l1"),
                "eval_scope": r.get("eval_scope", "full"),
                "folds_evaluated": r.get("folds_evaluated"),
                "lane_id": r.get("lane_id"),
                "sprint_id": r.get("sprint_id"),
                "commit_sha": r.get("commit_sha"),
                "ladder_tier": r.get("ladder_tier"),
                "train_oof_gap": r.get("train_oof_gap"),
                "expansion_axis": r.get("expansion_axis"),
                "status": r["status"],
                "status_reason": r.get("status_reason"),
                "modalities": r["modalities"],
                "backbone_family": r["backbone_family"],
                "fusion_head": r["fusion_head"],
                "temporal_policy": r["temporal_policy"],
                "missingness_policy": r["missingness_policy"],
                "primary_discrimination": r.get("auroc"),
                "brier_score": r.get("brier_score"),
                "epv": r.get("epv"),
                "modality_cost": r.get("modality_cost"),
                "novelty_score": r.get("novelty_score"),
                "receipt_sha256": r.get("receipt_sha256"),
            }
            for r in all_nodes
        ],
    }
    audit_path = ev_dir / "AUDIT_TRAIL.json"
    audit_path.write_text(json.dumps(audit_trail, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    brief_md = _render_decision_brief(
        spec=spec,
        interlock=interlock,
        selected=node,
        pareto=pareto,
        all_nodes=all_nodes,
        comparators=comparators,
        frozen_date=frozen_date,
        frozen_cand_sha=frozen_cand_sha,
        git_clean_warning=git_clean_warning,
        ceiling_status=store.get_meta("ceiling_status"),
    )
    brief_path = out_dir / "DECISION_BRIEF.md"
    brief_path.write_text(brief_md, encoding="utf-8")
    (out_dir / "README.md").write_text(brief_md, encoding="utf-8")

    return {
        "status": "FROZEN_CONTRACT_EXPORTED",
        "container_dir": str(out_dir),
        "contract_path": str(contract_path),
        "decision_brief_path": str(brief_path),
        "audit_trail_path": str(audit_path),
        "candidate_sha256": frozen_cand_sha,
        "comparators_count": len(comparators),
        "hodos_git_clean": hodos_git["clean"],
    }
