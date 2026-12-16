"""End-to-end unit, security interlock, novelty gate, red-team, and CLI worker tests for Hodos."""

from __future__ import annotations

import json
import shutil
import stat
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from hodos.cli import main as hodos_main
from hodos.search.novelty import check_structural_novelty
from hodos.spec import load_search_spec, validate_discovery_bank_and_interlock
from hodos.workers.base import NodeBrief
from hodos.workers.cli_workers import SubprocessCliWorker


def _make_synthetic_banks(tmp_path: Path, n_disc: int = 360, n_conf: int = 90, seed: int = 42):
    rng = np.random.default_rng(seed)

    def _gen(n: int, group_offset: int, n_folds: int):
        x_clin = rng.normal(0.0, 1.0, size=(n, 4))
        x_img = rng.normal(0.0, 1.0, size=(n, 5))
        x_noise = rng.normal(0.0, 1.0, size=(n, 4))
        logit = -0.3 + 0.9 * x_clin[:, 0] - 0.7 * x_clin[:, 1] + 1.1 * x_img[:, 0] + 0.6 * x_img[:, 1]
        prob = 1.0 / (1.0 + np.exp(-logit))
        y = (rng.uniform(0.0, 1.0, size=n) < prob).astype(np.int64)
        # Inject realistic missingness (~8%)
        mask_c = rng.uniform(0.0, 1.0, size=x_clin.shape) < 0.08
        x_clin[mask_c] = np.nan
        groups = np.arange(group_offset, group_offset + n, dtype=np.int64)
        folds = groups % n_folds
        return {"y": y, "groups": groups, "folds": folds, "X_clinical": x_clin, "X_imaging": x_img, "X_noise": x_noise}

    disc_path = tmp_path / "discovery_bank.npz"
    conf_path = tmp_path / "locked_confirm_bank.npz"
    np.savez(disc_path, **_gen(n_disc, 1000, 4))
    np.savez(conf_path, **_gen(n_conf, 5000, 2))
    return disc_path, conf_path


def _write_spec(tmp_path: Path, disc_path: Path, conf_path: Path | None, max_evals: int = 10) -> Path:
    spec = {
        "study_name": "synthetic_multimodal_smoke",
        "clinical_question": "Does imaging add incremental value over clinical baseline?",
        "primary_endpoint": "binary_event",
        "discovery_bank_path": str(disc_path),
        "locked_confirmation_path": str(conf_path) if conf_path else None,
        "modalities": [
            {"name": "clinical", "clinical_cost": 0.0, "is_anchor": True},
            {"name": "imaging", "clinical_cost": 0.4},
            {"name": "noise", "clinical_cost": 0.5},
        ],
        "allowed_backbones": ["l2_logistic", "hist_gbdt"],
        "allowed_fusions": ["equal_late", "conditional_residual_anchor"],
        "allowed_missingness": ["fold_median_plus_mask"],
        "max_evals": max_evals,
        "min_epv_adequate": 10.0,
        "min_epv_hard_floor": 5.0,
        "min_events_adequate": 80,
        "min_events_hard_floor": 30,
    }
    p = tmp_path / "search_spec.yaml"
    p.write_text(yaml.safe_dump(spec, sort_keys=False), encoding="utf-8")
    return p


def test_full_cli_lifecycle_init_redteam_run_tree_freeze(tmp_path: Path):
    disc_path, conf_path = _make_synthetic_banks(tmp_path)
    spec_path = _write_spec(tmp_path, disc_path, conf_path, max_evals=10)
    workdir = tmp_path / "run1"

    assert hodos_main(["init", "--spec", str(spec_path), "--workdir", str(workdir)]) == 0
    assert hodos_main(["redteam", "--workdir", str(workdir)]) == 0
    assert hodos_main(["run", "--workdir", str(workdir), "--worker", "template", "--max-evals", "10", "--quiet"]) == 0
    assert hodos_main(["tree", "--workdir", str(workdir)]) == 0

    # Verify Two-Track Pareto Champions exist and multimodal outperforms unimodal clinical
    from hodos.store import FrontierStore

    store = FrontierStore(workdir / "frontier.sqlite")
    pareto = store.compute_two_track_pareto()
    assert pareto["reliable_anchor"] is not None
    assert pareto["frontier_champion"] is not None
    t2 = pareto["frontier_champion"]
    assert "imaging" in t2["modalities"] and "clinical" in t2["modalities"]
    assert t2["auroc"] > 0.78

    # Freeze Track 2 champion into CONTRACT.json container
    freeze_dir = tmp_path / "experiments" / "[2026-12-13]_frozen_smoke"
    assert hodos_main(["freeze", "--workdir", str(workdir), "--node", t2["node_id"], "--out", str(freeze_dir)]) == 0

    contract = json.loads((freeze_dir / "evidence" / "CONTRACT.json").read_text(encoding="utf-8"))
    for req_key in (
        "frozen_on",
        "research_question",
        "inputs",
        "primary_endpoint",
        "metrics",
        "comparators",
        "data_roles",
        "stop_rules",
        "budget",
        "code_commit",
        "research_kit_commit",
        "discovery_provenance",
    ):
        assert req_key in contract
    assert (freeze_dir / "code" / "candidate_frozen.py").is_file()


def test_security_interlocks_reject_confirmation_aliasing_and_overlap(tmp_path: Path):
    disc_path, conf_path = _make_synthetic_banks(tmp_path)

    # 1. Exact same path rejected
    s1 = _write_spec(tmp_path, disc_path, disc_path)
    with pytest.raises(ValueError, match="aliases"):
        validate_discovery_bank_and_interlock(load_search_spec(s1))

    # 2. Copied identical SHA-256 file rejected
    dup_path = tmp_path / "copied_disc.npz"
    shutil.copy2(disc_path, dup_path)
    s2 = _write_spec(tmp_path, disc_path, dup_path)
    with pytest.raises(ValueError, match="identical SHA-256"):
        validate_discovery_bank_and_interlock(load_search_spec(s2))

    # 3. Overlapping patient/group IDs rejected
    with np.load(conf_path) as c:
        bad_conf = {k: np.asarray(c[k]).copy() for k in c.files}
    bad_conf["groups"][0] = 1000  # Exists in discovery!
    overlap_path = tmp_path / "overlap_conf.npz"
    np.savez(overlap_path, **bad_conf)
    s3 = _write_spec(tmp_path, disc_path, overlap_path)
    with pytest.raises(ValueError, match="overlap"):
        validate_discovery_bank_and_interlock(load_search_spec(s3))


def test_small_sample_event_count_enforces_regime_c_bounded_cap(tmp_path: Path):
    # Only ~50 events across 3 folds -> Regime C MUST clamp max_evals down to 8!
    disc_path, _ = _make_synthetic_banks(tmp_path, n_disc=110, n_conf=20, seed=7)
    with np.load(disc_path) as d:
        arrs = {k: np.asarray(d[k]).copy() for k in d.files}
    arrs["folds"] = arrs["groups"] % 3
    np.savez(disc_path, **arrs)

    spec_path = _write_spec(tmp_path, disc_path, None, max_evals=40)
    spec = load_search_spec(spec_path)
    info = validate_discovery_bank_and_interlock(spec)
    assert info["governance_regime"] == "C_small_bounded"
    assert info["max_evals_cap"] == 8
    assert spec.max_evals == 8


def test_novelty_gate_blocks_hyperparam_only_tweaks_and_allows_new_structure():
    code_a = """
import numpy as np
from sklearn.linear_model import LogisticRegression
def fit(tb, seed):
    clf = LogisticRegression(C=0.1, max_iter=300, random_state=seed)
    clf.fit(tb['X_clinical'], tb['y'])
    return {'clf': clf}
"""
    code_b_tweak = """
import numpy as np
from sklearn.linear_model import LogisticRegression
def fit(tb, seed):
    clf = LogisticRegression(C=0.5, max_iter=900, random_state=seed)
    clf.fit(tb['X_clinical'], tb['y'])
    return {'clf': clf}
"""
    code_c_new = """
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import Ridge
def fit(tb, seed):
    base = HistGradientBoostingClassifier(max_depth=3, random_state=seed)
    base.fit(tb['X_clinical'], tb['y'])
    res = Ridge(alpha=10.0).fit(tb['X_imaging'], tb['y'])
    return {'base': base, 'res': res}
"""
    d1 = check_structural_novelty(
        source_code=code_a, spec_tokens={"MOD:clinical", "BB:l2"}, existing_ast_signatures=[]
    )
    assert d1.accepted

    # Changing only C=0.1 -> 0.5 and max_iter=300 -> 900 MUST be rejected!
    d2 = check_structural_novelty(
        source_code=code_b_tweak,
        spec_tokens={"MOD:clinical", "BB:l2"},
        existing_ast_signatures=[("n001", d1.ast_signature)],
        min_distance=0.15,
    )
    assert not d2.accepted
    assert d2.min_distance == 0.0

    # Structurally different model MUST pass!
    d3 = check_structural_novelty(
        source_code=code_c_new,
        spec_tokens={"MOD:clinical,imaging", "BB:hist_gbdt"},
        existing_ast_signatures=[("n001", d1.ast_signature)],
        min_distance=0.15,
    )
    assert d3.accepted
    assert d3.min_distance >= 0.30

    # Same template AST on a DIFFERENT modality subset MUST NOT be falsely rejected!
    d4 = check_structural_novelty(
        source_code=code_a,
        spec_tokens={"MOD:clinical,imaging", "BB:l2"},
        existing_ast_signatures=[("n001", d1.ast_signature)],
        min_distance=0.15,
    )
    assert d4.accepted


def test_deepseek_harness_cli_adapter_with_mock_dsh(tmp_path: Path):
    mock_dsh = tmp_path / "mock_dsh.py"
    mock_dsh.write_text(
        f"""#!{sys.executable}
import sys
from pathlib import Path
assert "--profile" in sys.argv and "headless" in sys.argv
assert "--patch" in sys.argv
Path("candidate.py").write_text("def get_spec(): return {{'modalities': ['clinical']}}\\n", encoding="utf-8")
print("mock dsh ok")
""",
        encoding="utf-8",
    )
    mock_dsh.chmod(mock_dsh.stat().st_mode | stat.S_IXUSR)

    worker = SubprocessCliWorker(name="dsh", command=str(mock_dsh), model="deepseek-v4-flash")
    brief = NodeBrief(
        node_id="n001",
        parent_id=None,
        study_name="test",
        clinical_question="q",
        primary_endpoint="y",
        modalities=["clinical"],
        anchor_modality="clinical",
        temporal_policy="static_t0",
        backbone_family="l2_logistic",
        fusion_head="none",
        missingness_policy="fold_median_plus_mask",
    )
    art = worker.propose(brief, tmp_path / "node_dsh")
    assert art.candidate_path.is_file()
    assert "get_spec" in art.source_code
    assert (tmp_path / "node_dsh" / ".hodos_dsh_model.patch.yml").is_file()


def test_evidential_cbf_bcf_fusion_aurc_cka_and_base_rate_transfer(tmp_path: Path):
    import importlib.util

    from hodos.grader.grader import HodosGrader
    from hodos.workers.template_worker import DeterministicTemplateWorker

    disc_path, conf_path = _make_synthetic_banks(tmp_path, n_disc=360, n_conf=90, seed=101)
    spec_path = _write_spec(tmp_path, disc_path, conf_path, max_evals=6)
    spec = load_search_spec(spec_path)
    grader = HodosGrader(spec, tmp_path / "receipts")

    worker = DeterministicTemplateWorker()
    brief = NodeBrief(
        node_id="n_evid",
        parent_id=None,
        study_name="synthetic_evidential",
        clinical_question="q",
        primary_endpoint="y",
        modalities=["clinical", "imaging"],
        anchor_modality="clinical",
        temporal_policy="static_t0",
        backbone_family="l2_logistic",
        fusion_head="evidential_cbf_bcf",
        missingness_policy="fold_median_plus_mask",
    )
    art = worker.propose(brief, tmp_path / "cand_evid")
    rec = grader.evaluate(
        node_id="n_evid",
        candidate_path=art.candidate_path,
        declared_modalities=["clinical", "imaging"],
        is_incumbent=True,
    )
    assert rec["hard_gates_passed"], f"evidential_cbf_bcf failed gates: {rec['fail_reason']}"
    assert rec["auroc"] > 0.78

    # Verify Risk-Coverage AURC (Zenk et al. MedIA 2024/2025) and candidate_uncertainty wiring
    sel = rec["details"]["selective_prediction"]
    assert sel["uncertainty_source"] == "candidate_uncertainty"
    assert sel["aurc_brier"] < sel["full_brier"]
    assert sel["aurc_brier_gain_vs_random"] > 0.01

    # Verify Cross-Modality Linear CKA probe (Co-BioNet)
    cka = rec["details"]["probes"]["cross_modality_cka"]
    assert "clinical_vs_imaging" in cka
    assert 0.0 <= cka["clinical_vs_imaging"] <= 1.0

    # Verify graceful Contextual Discounting when imaging is 100% missing (NaN) & Base Rate projection
    mod_spec = importlib.util.spec_from_file_location("evid_mod_test", str(art.candidate_path))
    mod = importlib.util.module_from_spec(mod_spec)
    mod_spec.loader.exec_module(mod)
    with np.load(disc_path) as d:
        tb = {"y": d["y"], "X_clinical": d["X_clinical"], "X_imaging": d["X_imaging"]}
        vb = {"X_clinical": d["X_clinical"][:40].copy(), "X_imaging": d["X_imaging"][:40].copy()}
    fitted = mod.fit(tb, seed=7)
    u_full = mod.predict_uncertainty(fitted, vb)
    vb_miss = {"X_clinical": vb["X_clinical"].copy(), "X_imaging": np.full_like(vb["X_imaging"], np.nan)}
    p_miss = mod.predict_proba(fitted, vb_miss)
    u_miss = mod.predict_uncertainty(fitted, vb_miss)
    assert np.isfinite(p_miss).all()
    assert float(np.mean(u_miss)) > float(np.mean(u_full))  # Missing modality raises epistemic uncertainty!

    # MERIT Class-Prior Base Rate shift test: lower target base rate shifts predicted mean downward cleanly
    p_low_prior = mod.predict_proba_with_base_rate(fitted, vb_miss, target_base_rate=0.08)
    p_high_prior = mod.predict_proba_with_base_rate(fitted, vb_miss, target_base_rate=0.50)
    assert float(np.mean(p_low_prior)) < float(np.mean(p_high_prior))

    # Regression test: under clinical class imbalance (~10% prevalence), AURC_Brier gain MUST stay positive
    rng = np.random.default_rng(2026)
    n_imb = 500
    Xc_imb = rng.normal(size=(n_imb, 5))
    Xi_imb = rng.normal(size=(n_imb, 5))
    logits_imb = -2.6 + 1.2 * Xc_imb[:, 0] + 1.1 * Xi_imb[:, 0]
    y_imb = (rng.uniform(size=n_imb) < (1.0 / (1.0 + np.exp(-logits_imb)))).astype(np.int64)
    fitted_imb = mod.fit({"y": y_imb, "X_clinical": Xc_imb, "X_imaging": Xi_imb}, seed=11)
    p_imb = mod.predict_proba(fitted_imb, {"X_clinical": Xc_imb, "X_imaging": Xi_imb})
    u_imb = mod.predict_uncertainty(fitted_imb, {"X_clinical": Xc_imb, "X_imaging": Xi_imb})
    from hodos.grader.grader import compute_risk_coverage_aurc

    aurc_imb = compute_risk_coverage_aurc(y_imb, p_imb, u_imb)
    assert aurc_imb["aurc_brier_gain_vs_random"] > 0.02, f"Imbalanced AURC regression: {aurc_imb}"
