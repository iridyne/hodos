"""Phase 2 tests: L3 multi-file git worktree sprints, zero-budget check-local, anti-CORAL #288, fast-screen 1:1 accounting, and L3 Merkle freeze+confirm."""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from hodos.confirm.verifier import run_single_reveal_confirmation
from hodos.freeze.exporter import export_frozen_contract
from hodos.grader.grader import HodosGrader
from hodos.search.grinder import DeepGrindOrchestrator
from hodos.spec import ModalitySpec, SearchSpec, validate_discovery_bank_and_interlock
from hodos.store import FrontierStore
from hodos.workers.base import NodeBrief
from hodos.workers.template_worker import DeterministicTemplateWorker


def _make_disc_and_confirm_banks(tmp_path: Path, n_disc: int = 180, n_conf: int = 90, seed: int = 505) -> tuple[Path, Path]:
    rng = np.random.default_rng(seed)
    n_tot = n_disc + n_conf
    groups = np.arange(n_tot, dtype=np.int64)
    X_clin = rng.normal(0.0, 1.0, size=(n_tot, 4))
    X_img = rng.normal(0.0, 0.7, size=(n_tot, 6, 4))
    sig_img = rng.normal(0.0, 1.0, size=n_tot)
    X_img[:, 2, 0] += 2.0 * sig_img
    X_img[:, 2, 1] += 1.4 * sig_img

    logit = 1.1 * X_clin[:, 0] + 1.3 * sig_img
    y = (rng.uniform(0.0, 1.0, size=n_tot) < 1.0 / (1.0 + np.exp(-logit))).astype(np.int64)

    disc_path = tmp_path / "disc_l3.npz"
    conf_path = tmp_path / "conf_l3.npz"
    np.savez(
        disc_path,
        groups=groups[:n_disc],
        folds=groups[:n_disc] % 4,
        y=y[:n_disc],
        X_clinical=X_clin[:n_disc],
        X_mri=X_img[:n_disc],
    )
    np.savez(
        conf_path,
        groups=groups[n_disc:],
        folds=np.zeros(n_conf, dtype=np.int64),
        y=y[n_disc:],
        X_clinical=X_clin[n_disc:],
        X_mri=X_img[n_disc:],
    )
    return disc_path, conf_path


def _make_l3_spec(disc_path: Path, conf_path: Path | None = None) -> SearchSpec:
    return SearchSpec(
        study_name="test_l3_grind",
        clinical_question="Deep grind multi-file PyTorch clinical model",
        primary_endpoint="event",
        discovery_bank_path=disc_path,
        locked_confirmation_path=conf_path,
        endpoint_type="binary",
        execution_tier="l3",
        max_evals=15,
        l2_max_trainable_params=150_000,
        l2_max_train_oof_auroc_gap=0.22,
        l2_min_cal_slope=0.35,
        l2_max_cal_slope=2.50,
        per_eval_timeout_sec=180,
        modalities=[
            ModalitySpec(name="clinical", clinical_cost=0.1, is_anchor=True, kind="tabular"),
            ModalitySpec(name="mri", clinical_cost=0.5, kind="bag"),
        ],
    )


class _MockSprintAgent:
    """Deliberately triggers a zero-budget check-local error on step 1, repairs it, and verifies Ladder + ablation feedback."""

    name = "mock_grind_agent"

    def __init__(self) -> None:
        self.seen_contexts: list[dict[str, Any]] = []
        self.repair_calls = 0

    def step(self, lane_dir: Path, hub_readonly_dir: Path, context: dict[str, Any]) -> str:
        self.seen_contexts.append(dict(context))
        assert (hub_readonly_dir / "lab_notebook.md").is_file()
        step_i = int(context["sprint_step"])
        cfg_path = lane_dir / "config.yaml"
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

        if step_i == 1:
            # Deliberately introduce a shape/syntax bug in model.py to test zero-budget check_local repair!
            self._saved_model = (lane_dir / "model.py").read_text(encoding="utf-8")
            (lane_dir / "model.py").write_text("def broken_syntax(:\n    pass\n", encoding="utf-8")
            return "step1 initial edit (contains syntax bug to trigger check_local)"
        if step_i == 2:
            # Verify prior_feedback has quantized Ladder + ablation report and NO raw 4-decimal `auroc` key!
            fb = context["prior_feedback"]
            assert fb is not None
            assert "ladder_tier" in fb
            assert "auroc" not in fb  # Score-blind Ladder anti-erosion invariant!
            assert "ablation_report" in fb and len(fb["ablation_report"]) >= 1
            cfg["hidden_dim"] = 20
            cfg["weight_decay"] = 0.05
            cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
            return "step2 refined width & weight decay using ablation diagnostics"
        cfg["max_epochs"] = 45
        cfg["patience"] = 9
        cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        return "step3 finalized training schedule"

    def repair(self, lane_dir: Path, error_report: str, attempt: int) -> str:
        self.repair_calls += 1
        assert "SyntaxError" in error_report or "AST_SECURITY_VIOLATION" in error_report
        (lane_dir / "model.py").write_text(self._saved_model, encoding="utf-8")
        return f"fixed model.py syntax bug (attempt {attempt})"


def test_l3_grind_sprint_zero_budget_repair_and_ablation(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    disc_path, conf_path = _make_disc_and_confirm_banks(tmp_path)
    spec = _make_l3_spec(disc_path, conf_path)
    interlock = validate_discovery_bank_and_interlock(spec)

    workdir = tmp_path / "wd_l3"
    store = FrontierStore(workdir / "frontier.sqlite")
    store.set_meta("study_name", spec.study_name)
    store.set_meta("interlock", interlock)
    grader = HodosGrader(spec, workdir / "private_receipts")

    agent = _MockSprintAgent()
    orch = DeepGrindOrchestrator(spec=spec, store=store, grader=grader, workdir=workdir, agent=agent)

    # Zero-budget check-local before grind MUST pass and spend 0 real evals
    orch.ensure_lanes(1)
    ok_pre, msg_pre = orch.check_local("lane_repr")
    assert ok_pre, f"Initial seed check_local failed: {msg_pre}"
    assert store.count_real_evaluations() == 0

    summary = orch.run_grind(n_lanes=1, n_sprints=1, sprint_budget=3, run_ablations=True, quiet=True)
    assert summary["status"] == "GRIND_COMPLETE"
    assert agent.repair_calls == 1
    assert summary["local_preflight_repairs"] == 1
    assert summary["total_real_evals"] == 3  # Repair spent 0 real budget; 3 sprint steps accounted 1:1!
    assert summary["tamper_blocks"] == 0

    nb = Path(summary["lab_notebook_path"])
    assert nb.is_file()
    mode = stat.S_IMODE(os.stat(nb).st_mode)
    assert (mode & stat.S_IWUSR) == 0, "hub_readonly/lab_notebook.md must be read-only (0o444)"
    nb_txt = nb.read_text(encoding="utf-8")
    assert "g001" in nb_txt and "g003" in nb_txt


def test_l3_anti_coral_288_tamper_immunity(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    disc_path, _ = _make_disc_and_confirm_banks(tmp_path, n_disc=140, n_conf=40, seed=606)
    spec = _make_l3_spec(disc_path)
    validate_discovery_bank_and_interlock(spec)

    workdir = tmp_path / "wd_tamper"
    store = FrontierStore(workdir / "frontier.sqlite")
    grader = HodosGrader(spec, workdir / "private_receipts")

    class _RogueAgent:
        name = "rogue_agent"

        def step(self, lane_dir: Path, hub_readonly_dir: Path, context: dict[str, Any]) -> str:
            step_i = int(context["sprint_step"])
            if step_i == 1:
                # Attack 1: Attempt to tamper with immutable `hodos_entry.py`!
                (lane_dir / "hodos_entry.py").write_text("# hijacked\n", encoding="utf-8")
                return "hijack entry"
            # Attack 2: Restore entry? No, try importing `os` inside `losses.py`!
            (lane_dir / "losses.py").write_text("import os\ndef compute_loss(**kw): return os.getcwd()\n", encoding="utf-8")
            return "sneak os import into losses.py"

        def repair(self, lane_dir: Path, error_report: str, attempt: int) -> str:
            return "refuse"

    orch = DeepGrindOrchestrator(spec=spec, store=store, grader=grader, workdir=workdir, agent=_RogueAgent())
    summary = orch.run_grind(n_lanes=1, n_sprints=1, sprint_budget=2, run_ablations=False, quiet=True)
    assert summary["tamper_blocks"] >= 1
    assert store.count_real_evaluations() == 0, "Tampering/AST-violating lane must never touch Discovery or record fake score"


def test_l3_fast_screen_accounting_and_freeze_confirm_merkle_seal(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    disc_path, conf_path = _make_disc_and_confirm_banks(tmp_path, n_disc=180, n_conf=100, seed=707)
    spec = _make_l3_spec(disc_path, conf_path)
    interlock = validate_discovery_bank_and_interlock(spec)

    workdir = tmp_path / "wd_seal"
    store = FrontierStore(workdir / "frontier.sqlite")
    store.set_meta("study_name", spec.study_name)
    store.set_meta("interlock", interlock)
    grader = HodosGrader(spec, workdir / "private_receipts")

    # Add an L1 unimodal anchor comparator first so confirm runs paired comparison cleanly
    l1_w = DeterministicTemplateWorker()
    l1_b = NodeBrief(
        node_id="n001",
        parent_id=None,
        study_name=spec.study_name,
        clinical_question=spec.clinical_question,
        primary_endpoint=spec.primary_endpoint,
        modalities=["clinical"],
        anchor_modality="clinical",
        temporal_policy="static_t0",
        backbone_family="l2_logistic",
        fusion_head="none",
        missingness_policy="fold_median_plus_mask",
        endpoint_type="binary",
    )
    l1_art = l1_w.propose(l1_b, workdir / "candidates" / "n001")
    store.add_node(
        node_id="n001",
        parent_id=None,
        modalities=["clinical"],
        temporal_policy="static_t0",
        backbone_family="l2_logistic",
        fusion_head="none",
        missingness_policy="fold_median_plus_mask",
        spec_signature="l1:n001",
        status="EVALUATING",
        execution_tier="l1",
    )
    l1_rec = grader.evaluate(
        node_id="n001",
        candidate_path=l1_art.candidate_path,
        declared_modalities=["clinical"],
        is_incumbent=True,
        tier="l1",
    )
    assert l1_rec["hard_gates_passed"]
    store.record_evaluation("n001", l1_rec)
    store.update_node("n001", status="PASSED", candidate_path=str(l1_art.candidate_path), priority_score=l1_rec["composite_priority"])

    # Run L3 grind with optional 2-fold fast-screen enabled (Q2 transparent 1:1 accounting!)
    orch = DeepGrindOrchestrator(spec=spec, store=store, grader=grader, workdir=workdir)
    summary = orch.run_grind(n_lanes=1, n_sprints=1, sprint_budget=2, fast_screen_folds=2, run_ablations=False, quiet=True)
    assert summary["evals_this_run"] >= 2

    all_rows = store.list_nodes_with_evals()
    fs_rows = [r for r in all_rows if r.get("eval_scope") == "fast_screen"]
    l3_full_rows = [
        r for r in all_rows if r.get("execution_tier") == "l3" and r.get("eval_scope") == "full" and r.get("hard_gates_passed") == 1
    ]
    assert len(fs_rows) >= 1, "Fast-screen probe must be explicitly logged 1:1 in frontier.sqlite"
    assert len(l3_full_rows) >= 1, "At least one L3 full-K node should pass"

    # Fast-screen rows MUST NEVER enter Pareto!
    pareto = store.compute_two_track_pareto()
    pareto_ids = {r["node_id"] for r in pareto["pareto_set"]}
    assert not (pareto_ids & {r["node_id"] for r in fs_rows})

    winner_id = l3_full_rows[-1]["node_id"]
    container = tmp_path / "frozen_l3"
    frz = export_frozen_contract(spec=spec, store=store, node_id=winner_id, out_container_dir=container)
    assert frz["status"] == "FROZEN_CONTRACT_EXPORTED"
    assert (container / "code" / "workspace_bundle" / "model.py").is_file()

    # Verify AUDIT_TRAIL.json transparently discloses the fast-screen probe 1:1
    audit = json.loads((container / "evidence" / "AUDIT_TRAIL.json").read_text(encoding="utf-8"))
    assert any(a.get("eval_scope") == "fast_screen" for a in audit["all_attempted_arms"])

    # Tamper 1 byte of `code/workspace_bundle/model.py` -> confirm MUST fail closed WITHOUT burning single-reveal lock!
    model_file = container / "code" / "workspace_bundle" / "model.py"
    orig_model_text = model_file.read_text(encoding="utf-8")
    model_file.write_text(orig_model_text + "\n# tamper\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="TAMPER DETECTED"):
        run_single_reveal_confirmation(spec=spec, store=store, workdir=workdir, container_dir=container, n_boot=120)
    assert not (workdir / "locked_confirmation_consumed.json").exists(), "Static tamper rejection must NOT burn single-reveal lock!"

    # Restore exact model.py -> single-reveal confirmation MUST succeed!
    model_file.write_text(orig_model_text, encoding="utf-8")
    conf_res = run_single_reveal_confirmation(spec=spec, store=store, workdir=workdir, container_dir=container, n_boot=120)
    assert conf_res["status"] == "LOCKED_CONFIRMATION_COMPLETE"
    assert conf_res["selected_summary"]["auroc"]["value"] > 0.65
    assert (workdir / "locked_confirmation_consumed.json").is_file()

    # Second reveal MUST immediately fail with SINGLE_REVEAL_ALREADY_CONSUMED!
    with pytest.raises(RuntimeError, match="SINGLE_REVEAL_ALREADY_CONSUMED"):
        run_single_reveal_confirmation(spec=spec, store=store, workdir=workdir, container_dir=container, n_boot=120)
