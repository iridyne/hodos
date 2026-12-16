"""Phase 4 tests: CeilingMonitor (Δ_MDE power wall, cross-family convergence, kNN BER, and 3-state stopping meter)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from hodos.freeze.exporter import export_frozen_contract
from hodos.search.ceiling import compute_ceiling_status, compute_paired_auc_mde
from hodos.spec import ModalitySpec, SearchSpec, validate_discovery_bank_and_interlock
from hodos.store import FrontierStore


def _make_ceiling_bank(path: Path, n: int = 160, seed: int = 909) -> tuple[Path, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    groups = np.arange(n, dtype=np.int64)
    folds = groups % 5
    X_clin = rng.normal(0.0, 1.0, size=(n, 4))
    X_img = rng.normal(0.0, 1.0, size=(n, 4))
    true_logit = 1.15 * X_clin[:, 0] + 1.05 * X_img[:, 0]
    p_true = 1.0 / (1.0 + np.exp(-true_logit))
    y = (rng.uniform(0.0, 1.0, size=n) < p_true).astype(np.int64)
    np.savez(path, groups=groups, folds=folds, y=y, X_clinical=X_clin, X_img=X_img)
    return path, y, true_logit


def _register_eval(
    *,
    store: FrontierStore,
    receipts_dir: Path,
    cand_dir: Path,
    node_id: str,
    tier: str,
    backbone: str,
    oof_probs: np.ndarray,
    auc: float,
    brier: float,
    gap: float | None = None,
) -> None:
    cand_dir.mkdir(parents=True, exist_ok=True)
    cp = cand_dir / f"{node_id}.py"
    cp.write_text("def get_spec(): return {'modalities': ['clinical', 'img']}\n", encoding="utf-8")
    store.add_node(
        node_id=node_id,
        parent_id=None,
        modalities=["clinical", "img"],
        temporal_policy="static_t0",
        backbone_family=backbone,
        fusion_head="fusion",
        missingness_policy="fold_median_plus_mask",
        spec_signature=f"{tier}:{backbone}:{node_id}",
        status="PASSED",
        execution_tier=tier,
    )
    store.update_node(node_id, candidate_path=str(cp), priority_score=10.0)
    store.record_evaluation(
        node_id,
        {
            "hard_gates_passed": True,
            "execution_tier": tier,
            "eval_scope": "full",
            "folds_evaluated": 5,
            "auroc": auc,
            "brier_score": brier,
            "log_loss": 0.45,
            "cal_slope": 1.0,
            "d_auroc": 0.0,
            "d_brier": 0.0,
            "d_log_loss": 0.0,
            "epv": 12.0,
            "epv_tier": "adequate",
            "modality_cost": 0.5,
            "trainable_params": 10,
            "train_oof_gap": gap,
            "walltime_sec": 1.0,
            "utility_score": 10.0,
            "composite_priority": 10.0,
            "receipt_sha256": "abc" * 10,
            "details": {},
        },
    )
    receipts_dir.mkdir(parents=True, exist_ok=True)
    np.savez(receipts_dir / f"{node_id}_oof.npz", probs=np.asarray(oof_probs, dtype=np.float64))


def test_ceiling_power_mde_calibration_small_vs_large_cohort() -> None:
    mde_small = compute_paired_auc_mde(n_subjects=120, n_events=50, best_auc=0.84, mean_cross_corr=0.85, n_folds=5)
    mde_large = compute_paired_auc_mde(n_subjects=5000, n_events=500, best_auc=0.81, mean_cross_corr=0.85, n_folds=4)
    assert 0.040 <= mde_small <= 0.080, f"Small-cohort Δ_MDE out of expected clinical power range: {mde_small}"
    assert 0.008 <= mde_large <= 0.025, f"Large-cohort Δ_MDE out of expected multicenter range: {mde_large}"
    assert mde_small > 2.5 * mde_large


def test_ceiling_red_stop_on_small_converged_cohort(tmp_path: Path) -> None:
    bank_path, _y, true_logit = _make_ceiling_bank(tmp_path / "small160.npz", n=160, seed=909)
    spec = SearchSpec(
        study_name="small_cohort_ceiling",
        clinical_question="Detect data ceiling on small cohort",
        primary_endpoint="event",
        discovery_bank_path=bank_path,
        max_evals=15,
        modalities=[
            ModalitySpec(name="clinical", clinical_cost=0.1, is_anchor=True, kind="tabular"),
            ModalitySpec(name="img", clinical_cost=0.5, kind="tabular"),
        ],
    )
    interlock = validate_discovery_bank_and_interlock(spec)
    wd = tmp_path / "wd_red"
    store = FrontierStore(wd / "frontier.sqlite")
    store.set_meta("study_name", spec.study_name)
    store.set_meta("interlock", interlock)
    receipts = wd / "private_receipts"
    rng = np.random.default_rng(123)

    # Three distinct model families (L1, L2, L3) all tightly converged around the true signal (min rho > 0.95)
    base_sig = true_logit
    p1 = 1.0 / (1.0 + np.exp(-(base_sig + rng.normal(0, 0.12, size=len(base_sig)))))
    p2 = 1.0 / (1.0 + np.exp(-(base_sig + rng.normal(0, 0.12, size=len(base_sig)))))
    p3 = 1.0 / (1.0 + np.exp(-(base_sig + rng.normal(0, 0.12, size=len(base_sig)))))
    p4 = 1.0 / (1.0 + np.exp(-(base_sig + rng.normal(0, 0.12, size=len(base_sig)))))

    _register_eval(store=store, receipts_dir=receipts, cand_dir=wd / "cands", node_id="n001", tier="l1", backbone="l2_logistic", oof_probs=p1, auc=0.834, brier=0.165)
    _register_eval(store=store, receipts_dir=receipts, cand_dir=wd / "cands", node_id="n002", tier="l2", backbone="torch_abmil", oof_probs=p2, auc=0.836, brier=0.164, gap=0.09)
    _register_eval(store=store, receipts_dir=receipts, cand_dir=wd / "cands", node_id="g001", tier="l3", backbone="l3_lane_repr", oof_probs=p3, auc=0.837, brier=0.164, gap=0.11)
    _register_eval(store=store, receipts_dir=receipts, cand_dir=wd / "cands", node_id="g002", tier="l3", backbone="l3_lane_arch", oof_probs=p4, auc=0.836, brier=0.165, gap=0.12)

    ceiling = compute_ceiling_status(spec=spec, store=store, private_receipts_dir=receipts)
    assert ceiling["status"] == "RED_CEILING_REACHED_STOP", f"Expected RED stop, got {ceiling}"
    assert ceiling["cross_family_convergence"]["converged"] is True
    assert ceiling["cross_family_convergence"]["min_spearman_corr"] >= 0.92
    assert ceiling["knn_ber_audit"]["knn_ber_lower_bound"] is not None
    assert ceiling["knn_ber_audit"]["knn_ber_lower_bound"] > 0.05

    # Verify DECISION_BRIEF.md includes the Data Ceiling & Stopping Audit section
    store.set_meta("ceiling_status", ceiling)
    frz = export_frozen_contract(spec=spec, store=store, node_id="g001", out_container_dir=tmp_path / "out_brief")
    brief_txt = Path(frz["decision_brief_path"]).read_text(encoding="utf-8")
    assert "Data Ceiling & Stopping Audit" in brief_txt
    assert "RED_CEILING_REACHED_STOP" in brief_txt


def test_ceiling_green_complementary_and_amber_escalate(tmp_path: Path) -> None:
    bank_path, _y, _tl = _make_ceiling_bank(tmp_path / "comp.npz", n=160, seed=910)
    with np.load(bank_path, allow_pickle=False) as z:
        x_clin = z["X_clinical"][:, 0]
        x_img = z["X_img"][:, 0]
    spec = SearchSpec(
        study_name="test_green_amber",
        clinical_question="Distinguish complementary headroom vs tier plateau",
        primary_endpoint="event",
        discovery_bank_path=bank_path,
        max_evals=20,
        modalities=[
            ModalitySpec(name="clinical", clinical_cost=0.1, is_anchor=True, kind="tabular"),
            ModalitySpec(name="img", clinical_cost=0.5, kind="tabular"),
        ],
    )
    interlock = validate_discovery_bank_and_interlock(spec)

    # Scenario A: 2 orthogonal models (clinical-only vs img-only) -> huge ensemble residual gain -> GREEN_CONTINUE_GRIND!
    wd_g = tmp_path / "wd_green"
    st_g = FrontierStore(wd_g / "frontier.sqlite")
    st_g.set_meta("interlock", interlock)
    rc_g = wd_g / "private_receipts"
    p_clin = 1.0 / (1.0 + np.exp(-1.2 * x_clin))
    p_img = 1.0 / (1.0 + np.exp(-1.1 * x_img))
    _register_eval(store=st_g, receipts_dir=rc_g, cand_dir=wd_g / "cands", node_id="n001", tier="l1", backbone="l2_logistic", oof_probs=p_clin, auc=0.710, brier=0.21)
    _register_eval(store=st_g, receipts_dir=rc_g, cand_dir=wd_g / "cands", node_id="n002", tier="l1", backbone="hist_gbdt", oof_probs=p_img, auc=0.705, brier=0.21)

    cg = compute_ceiling_status(spec=spec, store=st_g, private_receipts_dir=rc_g)
    assert cg["status"] == "GREEN_CONTINUE_GRIND", f"Expected GREEN, got {cg}"
    assert cg["cross_family_convergence"]["complementary_signal"] is True
    assert cg["cross_family_convergence"]["ensemble_residual_gain"] > 0.03

    # Scenario B: 3 plateaued L1 models with low overfit pressure (only 2 families) -> AMBER_ESCALATE_TIER!
    wd_a = tmp_path / "wd_amber"
    st_a = FrontierStore(wd_a / "frontier.sqlite")
    st_a.set_meta("interlock", interlock)
    rc_a = wd_a / "private_receipts"
    _register_eval(store=st_a, receipts_dir=rc_a, cand_dir=wd_a / "cands", node_id="n001", tier="l1", backbone="l2_logistic", oof_probs=p_clin, auc=0.710, brier=0.21)
    _register_eval(store=st_a, receipts_dir=rc_a, cand_dir=wd_a / "cands", node_id="n002", tier="l1", backbone="elastic_net", oof_probs=p_clin, auc=0.711, brier=0.21)
    _register_eval(store=st_a, receipts_dir=rc_a, cand_dir=wd_a / "cands", node_id="n003", tier="l1", backbone="l2_logistic", oof_probs=p_clin, auc=0.712, brier=0.21)

    ca = compute_ceiling_status(spec=spec, store=st_a, private_receipts_dir=rc_a)
    assert ca["status"] == "AMBER_ESCALATE_TIER", f"Expected AMBER_ESCALATE_TIER, got {ca}"
    assert "L2" in ca["reason"]
