#!/usr/bin/env python3
"""60-second self-contained Hodos demo (zero external data or heavy deps required).

Walks through the complete clinical epistemic lifecycle on a synthetic multicenter cohort:
  1. Generate subject-disjoint Discovery (4 sites, n=280) and Locked Confirmation (2 sites, n=120) pools.
  2. `hodos init`    — Verify Discovery vs Locked Confirmation hash & patient-group interlock.
  3. `hodos redteam` — Self-audit all 8 anti-cheat, AST, weights_only & DoF-smuggling probes.
  4. `hodos run`     — Run L1 fast-floor multimodal discovery (clinical anchor + imaging).
  5. `hodos tree`    — Inspect Two-Track Pareto Champions + CeilingMonitor traffic light.
  6. `hodos freeze`  — Export CONTRACT.json, DECISION_BRIEF.md, AUDIT_TRAIL.json & code SHA-256.
  7. `hodos confirm` — Execute irreversible 1x single-reveal confirmation, then verify that a
                       second unlock attempt is permanently blocked by the lock-box firewall.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if SRC_DIR.is_dir() and str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from hodos.cli import main as hodos_main
from hodos.store import FrontierStore


def _make_cohort(n: int, group_start: int, n_sites: int, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    groups = np.arange(group_start, group_start + n, dtype=np.int64)
    folds = groups % n_sites
    x_clinical = rng.normal(size=(n, 4))
    # Imaging modality carries complementary orthogonal signal + subtle site offset
    site_shift = (folds - folds.mean())[:, None] * 0.12
    x_imaging = rng.normal(size=(n, 6)) + site_shift
    logit = -0.35 + 0.75 * x_clinical[:, 0] - 0.40 * x_clinical[:, 1] + 1.15 * x_imaging[:, 0] - 0.85 * x_imaging[:, 1]
    prob = 1.0 / (1.0 + np.exp(-logit))
    y = (rng.uniform(size=n) < prob).astype(np.int64)
    return {
        "y": y,
        "groups": groups,
        "folds": folds,
        "X_clinical": x_clinical,
        "X_imaging": x_imaging,
        "S_early_stage": (x_clinical[:, 0] < 0.0).astype(np.int64),
    }


def run_demo(workdir: Path) -> int:
    if workdir.exists():
        shutil.rmtree(workdir)
    workdir.mkdir(parents=True, exist_ok=True)

    disc_path = workdir / "discovery_sites_A_D.npz"
    conf_path = workdir / "locked_confirmation_sites_E_F.npz"
    np.savez(disc_path, **_make_cohort(280, group_start=1000, n_sites=4, seed=42))
    np.savez(conf_path, **_make_cohort(120, group_start=9000, n_sites=2, seed=99))

    spec_path = workdir / "search_spec.yaml"
    spec_path.write_text(
        yaml.safe_dump(
            {
                "study_name": "Multicenter_Clinical_Imaging_Demo",
                "clinical_question": "Does imaging add validated prognostic value over baseline clinical predictors?",
                "primary_endpoint": "adverse_event_24m",
                "discovery_bank_path": str(disc_path),
                "locked_confirmation_path": str(conf_path),
                "modalities": [
                    {"name": "clinical", "clinical_cost": 0.0, "is_anchor": True, "kind": "tabular"},
                    {"name": "imaging", "clinical_cost": 0.4, "kind": "tabular"},
                ],
                "allowed_backbones": ["l2_logistic", "hist_gbdt"],
                "allowed_fusions": ["equal_late", "stacked_logit", "glm_orthogonal_residual"],
                "max_evals": 6,
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    run_dir = workdir / "run"
    freeze_dir = workdir / "frozen_champion"

    print("==> [1/7] hodos init (Discovery vs Locked Confirmation interlock)")
    assert hodos_main(["init", "--spec", str(spec_path), "--workdir", str(run_dir)]) == 0

    print("\n==> [2/7] hodos redteam (8 anti-cheat, AST, weights_only & DoF probes)")
    assert hodos_main(["redteam", "--workdir", str(run_dir)]) == 0

    print("\n==> [3/7] hodos run (L1 fast-floor discovery on CPU, 6 audited trials)")
    assert hodos_main(["run", "--workdir", str(run_dir), "--worker", "template", "--max-evals", "6"]) == 0

    print("\n==> [4/7] hodos tree (Two-Track Pareto Champions + CeilingMonitor)")
    assert hodos_main(["tree", "--workdir", str(run_dir)]) == 0

    store = FrontierStore(run_dir / "frontier.sqlite")
    pareto = store.compute_two_track_pareto()
    champ = pareto["frontier_champion"] or pareto["reliable_anchor"]
    assert champ is not None, "Expected at least one passing candidate"
    node_id = champ["node_id"]

    print(f"\n==> [5/7] hodos freeze --node {node_id} (Merkle SHA-256 + AUDIT_TRAIL.json)")
    assert hodos_main(["freeze", "--workdir", str(run_dir), "--node", node_id, "--out", str(freeze_dir)]) == 0

    print("\n==> [6/7] hodos confirm (1st and ONLY legal unlock of Locked Confirmation)")
    assert hodos_main(["confirm", "--workdir", str(run_dir), "--container", str(freeze_dir), "--n-boot", "400"]) == 0

    receipt_path = freeze_dir / "evidence" / "results" / "CONFIRMATION_RESULTS.json"
    report = json.loads(receipt_path.read_text(encoding="utf-8"))
    selected = (report.get("arms") or {}).get(node_id) or {}
    auroc_v = float((selected.get("auroc") or {}).get("value", float("nan")))
    cal_slope = float(selected.get("calibration_slope", float("nan")))
    delta_auc = float(selected.get("discovery_to_confirm_auroc_delta", float("nan")))
    print(f"    Confirmed AUROC={auroc_v:.4f} | CalSlope={cal_slope:.4f} | Discovery->Confirm Delta={delta_auc:+.4f}")

    print("\n==> [7/7] Attempting a 2nd hodos confirm (must be HARD-BLOCKED by single-reveal firewall)")
    try:
        rc2 = hodos_main(["confirm", "--workdir", str(run_dir), "--container", str(freeze_dir), "--n-boot", "400"])
    except SystemExit as exc:
        rc2 = int(exc.code) if isinstance(exc.code, int) else 1
    except Exception as exc:
        print(f"    BLOCKED as designed: {exc}")
        rc2 = 1
    assert rc2 != 0, "Single-reveal firewall must block a second confirm attempt!"
    print("    PASS: 2nd confirmation attempt permanently blocked (single-reveal firewall verified).")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the 60-second standalone Hodos lifecycle demo.")
    parser.add_argument("--workdir", type=Path, default=Path("/tmp/hodos_quickstart_demo"))
    args = parser.parse_args()
    return run_demo(args.workdir)


if __name__ == "__main__":
    raise SystemExit(main())
