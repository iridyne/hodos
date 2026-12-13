"""Export a human-selected Hodos discovery node into a frozen `research-kit` CONTRACT.json container."""

from __future__ import annotations

import json
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from hodos.spec import SearchSpec, sha256_file
from hodos.store import FrontierStore


def _git_head_sha(repo_path: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(repo_path), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "UNAVAILABLE"


def export_frozen_contract(
    *,
    spec: SearchSpec,
    store: FrontierStore,
    node_id: str,
    out_container_dir: Path,
) -> dict[str, Any]:
    """Create a `research-kit`-compliant pre-training frozen experiment container for Confirmation."""
    node = store.get_node(node_id)
    if node is None:
        raise ValueError(f"Node `{node_id}` not found in frontier store")
    if node.get("hard_gates_passed") != 1:
        raise ValueError(
            f"Cannot freeze node `{node_id}`: failed hard scientific gates ({node.get('fail_reason')})"
        )

    cand_src = Path(node["candidate_path"])
    if not cand_src.is_file():
        raise FileNotFoundError(f"Candidate source file missing: {cand_src}")

    out_dir = out_container_dir.resolve()
    code_dir = out_dir / "code"
    ev_dir = out_dir / "evidence"
    code_dir.mkdir(parents=True, exist_ok=True)
    ev_dir.mkdir(parents=True, exist_ok=True)

    frozen_cand = code_dir / "candidate_frozen.py"
    shutil.copy2(cand_src, frozen_cand)
    frozen_cand_sha = sha256_file(frozen_cand)

    interlock = store.get_meta("interlock", {})
    all_nodes = store.list_nodes_with_evals()
    passed_nodes = [r for r in all_nodes if r.get("hard_gates_passed") == 1]

    # Build mandatory comparator arms: anchor incumbent + all unimodal branches + parent branch + selected node
    comparators: list[str] = []
    for r in passed_nodes:
        tag = f"{r['node_id']}:{'+'.join(r['modalities'])}:{r['backbone_family']}+{r['fusion_head']}"
        if len(r["modalities"]) == 1 or r["node_id"] in {node["parent_id"], node_id}:
            if tag not in comparators:
                comparators.append(tag)

    inputs_map: dict[str, str] = {
        "code/candidate_frozen.py": frozen_cand_sha,
    }
    if interlock.get("discovery_bank_sha256"):
        inputs_map["discovery_bank (private, SHA-256 only)"] = interlock["discovery_bank_sha256"]
    if interlock.get("locked_confirmation_sha256"):
        inputs_map["locked_confirmation_bank (private, SHA-256 only)"] = interlock["locked_confirmation_sha256"]

    frozen_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    contract: dict[str, Any] = {
        "frozen_on": frozen_date,
        "contract_source": "hodos_freeze_v0.1",
        "research_question": spec.clinical_question,
        "inputs": inputs_map,
        "primary_endpoint": spec.primary_endpoint,
        "metrics": ["auroc", "brier_score", "log_loss", "calibration_slope"],
        "comparators": comparators,
        "data_roles": {
            "discovery_pool": "hodos_adaptive_exploration_only (NEVER report as confirmation)",
            "confirmation_pool": "locked_single_reveal_holdout"
            if interlock.get("locked_confirmation_path")
            else "nested_cv_bounded_disclosure",
        },
        "stop_rules": [
            "Confirmation pool may be evaluated ONCE after human sign-off; zero post-hoc retuning permitted.",
            f"EPV floor enforced via research-kit shared.evidence.sample_size (adequate >= {spec.min_epv_adequate}, hard floor >= {spec.min_epv_hard_floor}).",
            "Preserve and report negative/neutral paired incremental CIs honestly without dropping comparator arms.",
        ],
        "budget": {
            "discovery_governance_regime": interlock.get("governance_regime"),
            "discovery_total_real_evals": store.count_real_evaluations(),
            "discovery_max_evals_cap": interlock.get("max_evals_cap"),
        },
        "code_commit": _git_head_sha(out_dir.parent),
        "hodos_commit": _git_head_sha(Path(__file__).resolve().parents[3]),
        "research_kit_commit": _git_head_sha(spec.research_kit_path),
        "discovery_provenance": {
            "selected_node_id": node_id,
            "parent_node_id": node.get("parent_id"),
            "modalities": node["modalities"],
            "temporal_policy": node["temporal_policy"],
            "backbone_family": node["backbone_family"],
            "fusion_head": node["fusion_head"],
            "missingness_policy": node["missingness_policy"],
            "discovery_metrics_exploratory_only": {
                "auroc": node.get("auroc"),
                "brier_score": node.get("brier_score"),
                "log_loss": node.get("log_loss"),
                "cal_slope": node.get("cal_slope"),
                "epv": node.get("epv"),
                "epv_tier": node.get("epv_tier"),
                "modality_cost": node.get("modality_cost"),
                "receipt_sha256": node.get("receipt_sha256"),
            },
            "governance_note": interlock.get("governance_note"),
        },
    }

    contract_path = ev_dir / "CONTRACT.json"
    contract_path.write_text(json.dumps(contract, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    readme_path = out_dir / "README.md"
    readme_path.write_text(
        f"# Frozen Confirmation Container — {spec.study_name} ({node_id})\n\n"
        f"- **Frozen Date**: `{frozen_date}` (exported via `hodos freeze`)\n"
        f"- **Selected Candidate**: `{node_id}` (`{' + '.join(node['modalities'])}`, `{node['backbone_family']} + {node['fusion_head']}`)\n"
        f"- **Candidate SHA-256**: `{frozen_cand_sha}`\n"
        f"- **Discovery Exploratory Metrics (DO NOT cite as confirmation)**: "
        f"AUROC={node.get('auroc')}, Brier={node.get('brier_score')}, LogLoss={node.get('log_loss')}, EPV={node.get('epv')} ({node.get('epv_tier')})\n"
        f"- **Governance Regime**: `{interlock.get('governance_regime')}` ({store.count_real_evaluations()} / {interlock.get('max_evals_cap')} discovery evals)\n\n"
        "## Next Step (Human Sign-Off Required)\n"
        "1. Review `evidence/CONTRACT.json` and `code/candidate_frozen.py`.\n"
        "2. Run the single-use Confirmation evaluation on the untouched locked holdout and record final numbers in `RESULTS_LEDGER.md`.\n",
        encoding="utf-8",
    )

    return {
        "status": "FROZEN_CONTRACT_EXPORTED",
        "container_dir": str(out_dir),
        "contract_path": str(contract_path),
        "candidate_sha256": frozen_cand_sha,
        "comparators_count": len(comparators),
    }
