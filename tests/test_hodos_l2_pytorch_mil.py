"""Phase 1 tests: L2 PyTorch GPU/MPS MIL, volume_ref manifest security, and 3-in-1 neural overfit/capacity gates."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from hodos.grader.grader import HodosGrader
from hodos.grader.guard import audit_candidate_ast
from hodos.spec import ModalitySpec, SearchSpec, validate_discovery_bank_and_interlock
from hodos.workers.base import NodeBrief
from hodos.workers.template_worker import DeterministicTemplateWorker
from hodos.workers.torch_mil_worker import TorchMILWorker


def _make_focal_slice_bag_bank(path: Path, n: int = 220, s: int = 8, d: int = 6, seed: int = 101) -> Path:
    """Create a 3D slice-bag binary cohort where signal lives in a single focal slice + longitudinal delta."""
    rng = np.random.default_rng(seed)
    groups = np.arange(n, dtype=np.int64)
    folds = groups % 4

    X_clin = rng.normal(0.0, 1.0, size=(n, 4)).astype(np.float64)
    X_mri0 = rng.normal(0.0, 0.5, size=(n, s, d)).astype(np.float64)
    X_mri24 = X_mri0 + rng.normal(0.0, 0.2, size=(n, s, d)).astype(np.float64)

    latent_focal = rng.normal(0.0, 1.0, size=n)
    latent_prog = rng.normal(0.0, 1.0, size=n)
    # Inject strong focal lesion signal in slice 3 and longitudinal worsening in slice 5
    X_mri0[:, 3, 0] += 2.2 * latent_focal
    X_mri0[:, 3, 1] += 1.6 * np.abs(latent_focal)
    X_mri24[:, 5, 0] += 2.4 * latent_prog
    X_mri24[:, 5, 2] -= 1.8 * latent_prog

    M_mask = np.ones((n, s), dtype=np.float64)
    Z_coord = np.tile(np.linspace(-1.0, 1.0, s), (n, 1))

    logit = 0.65 * X_clin[:, 0] + 1.15 * latent_focal + 1.25 * latent_prog
    prob = 1.0 / (1.0 + np.exp(-logit))
    y = (rng.uniform(0.0, 1.0, size=n) < prob).astype(np.int64)

    np.savez(
        path,
        groups=groups,
        folds=folds,
        y=y,
        X_clinical=X_clin,
        X_mri_0m=X_mri0,
        M_mri_0m=M_mask,
        Z_mri_0m=Z_coord,
        X_mri_24m=X_mri24,
        M_mri_24m=M_mask,
        Z_mri_24m=Z_coord,
    )
    return path


def _make_volume_ref_bank(tmp_path: Path, n: int = 160, seed: int = 202) -> tuple[Path, Path]:
    """Create a synthetic cohort with 2D clinical features + 1D `volume_ref` pointing to 3D `.npy` CT patches."""
    rng = np.random.default_rng(seed)
    media_dir = tmp_path / "media_ro"
    media_dir.mkdir(parents=True, exist_ok=True)
    groups = np.arange(n, dtype=np.int64)
    folds = groups % 4

    X_clin = rng.normal(0.0, 1.0, size=(n, 3)).astype(np.float64)
    latent_ct = rng.normal(0.0, 1.0, size=n)
    refs: list[str] = []
    for i in range(n):
        rel = f"ct_{i:04d}.npy"
        # Tiny 3D volume (4, 8, 8) with strong center-lesion intensity signal
        vol = rng.normal(0.0, 0.35, size=(4, 8, 8)).astype(np.float32)
        vol[1:3, 2:6, 2:6] += np.float32(1.4 * latent_ct[i])
        np.save(media_dir / rel, vol)
        refs.append(rel)

    logit = 0.8 * X_clin[:, 0] + 1.5 * latent_ct
    prob = 1.0 / (1.0 + np.exp(-logit))
    y = (rng.uniform(0.0, 1.0, size=n) < prob).astype(np.int64)

    bank_path = tmp_path / "vol_bank.npz"
    np.savez(
        bank_path,
        groups=groups,
        folds=folds,
        y=y,
        X_clinical=X_clin,
        X_ct_vol=np.asarray(refs, dtype=str),
    )
    return bank_path, media_dir


def test_l2_torch_abmil_and_siamese_delta_end_to_end(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    _ = torch
    bank_path = _make_focal_slice_bag_bank(tmp_path / "mri_bag.npz")
    spec = SearchSpec(
        study_name="test_l2_bag",
        clinical_question="Test PyTorch L2 ABMIL and Siamese Delta MIL",
        primary_endpoint="progression",
        discovery_bank_path=bank_path,
        endpoint_type="binary",
        execution_tier="l2",
        modalities=[
            ModalitySpec(name="clinical", clinical_cost=0.1, is_anchor=True, kind="tabular"),
            ModalitySpec(name="mri_0m", clinical_cost=0.5, kind="bag"),
            ModalitySpec(name="mri_24m", clinical_cost=0.5, kind="bag", temporal_pair_of="mri_0m"),
        ],
        l2_max_trainable_params=150_000,
        l2_max_train_oof_auroc_gap=0.20,
        l2_min_cal_slope=0.45,
        l2_max_cal_slope=2.20,
        per_eval_timeout_sec=180,
    )
    interlock = validate_discovery_bank_and_interlock(spec)
    assert interlock["execution_tier"] == "l2"

    grader = HodosGrader(spec, tmp_path / "receipts")

    # 1. Establish L1 tabular/mean-pool floor first so Escalating Epistemic Toll is tested live
    l1_worker = DeterministicTemplateWorker()
    l1_req = NodeBrief(
        node_id="l1_floor",
        parent_id=None,
        study_name=spec.study_name,
        clinical_question=spec.clinical_question,
        primary_endpoint=spec.primary_endpoint,
        modalities=["clinical", "mri_0m"],
        anchor_modality="clinical",
        temporal_policy="static_t0",
        backbone_family="l2_logistic",
        fusion_head="equal_late",
        missingness_policy="fold_median_plus_mask",
        endpoint_type="binary",
    )
    l1_prop = l1_worker.propose(l1_req, tmp_path / "cand_l1")
    l1_rec = grader.evaluate(
        node_id="l1_floor",
        candidate_path=l1_prop.candidate_path,
        declared_modalities=l1_req.modalities,
        tier="l1",
        is_incumbent=True,
    )
    assert l1_rec["hard_gates_passed"], f"L1 baseline failed: {l1_rec['fail_reason']}"
    assert grader.best_l1_auc is not None

    # 2. Escalate to L2 PyTorch Siamese Delta MIL and verify it passes 3-in-1 neural gate + L1 Epistemic Toll
    worker = TorchMILWorker(spec, n_samples=interlock["n_samples"], n_events=interlock["n_events_minority"])

    req = NodeBrief(
        node_id="l2_siamese",
        parent_id="l1_floor",
        study_name=spec.study_name,
        clinical_question=spec.clinical_question,
        primary_endpoint=spec.primary_endpoint,
        modalities=["clinical", "mri_0m", "mri_24m"],
        anchor_modality="clinical",
        temporal_policy="siamese_delta",
        backbone_family="torch_siamese_delta_mil",
        fusion_head="gated_delta",
        missingness_policy="fold_median_plus_mask",
        endpoint_type="binary",
        temporal_pairs=spec.temporal_pairs(),
    )
    prop = worker.propose(req, tmp_path / "cand_siamese")
    ok_dry, dry_msg = grader.dry_check_candidate(
        candidate_path=prop.candidate_path,
        declared_modalities=req.modalities,
        tier="l2",
    )
    assert ok_dry, f"L2 dry-check failed: {dry_msg}"

    rec = grader.evaluate(
        node_id="l2_siamese",
        candidate_path=prop.candidate_path,
        declared_modalities=req.modalities,
        parent_node_id="l1_floor",
        tier="l2",
    )
    assert rec["hard_gates_passed"], f"L2 eval failed: {rec['fail_reason']}"
    assert rec["auroc"] > 0.71
    assert rec["auroc"] > l1_rec["auroc"] + 0.01
    assert rec["details"]["epistemic_toll"]["applicable"] is True
    assert rec["details"]["epistemic_toll"]["toll_passed"] is True
    assert rec["trainable_neural_params"] > 100
    assert rec["train_oof_gap"] is not None
    assert rec["execution_tier"] == "l2"


def test_l2_volume_ref_lazy_loading_and_traversal_block(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    bank_path, media_dir = _make_volume_ref_bank(tmp_path)
    spec = SearchSpec(
        study_name="test_vol_ref",
        clinical_question="Test volume_ref lazy loading",
        primary_endpoint="event",
        discovery_bank_path=bank_path,
        media_store_root=media_dir,
        execution_tier="l2",
        modalities=[
            ModalitySpec(name="clinical", clinical_cost=0.1, is_anchor=True, kind="tabular"),
            ModalitySpec(name="ct_vol", clinical_cost=0.8, kind="volume_ref"),
        ],
        l2_max_train_oof_auroc_gap=0.22,
        l2_min_cal_slope=0.45,
        l2_max_cal_slope=2.20,
        per_eval_timeout_sec=180,
    )
    interlock = validate_discovery_bank_and_interlock(spec)
    assert interlock["modality_kinds"]["ct_vol"] == "volume_ref"
    assert interlock["media_manifest_sha256"] is not None

    grader = HodosGrader(spec, tmp_path / "receipts")
    worker = TorchMILWorker(spec, n_samples=interlock["n_samples"], n_events=interlock["n_events_minority"])
    req = NodeBrief(
        node_id="l2_vol",
        parent_id=None,
        study_name=spec.study_name,
        clinical_question=spec.clinical_question,
        primary_endpoint=spec.primary_endpoint,
        modalities=["clinical", "ct_vol"],
        anchor_modality="clinical",
        temporal_policy="static_t0",
        backbone_family="torch_abmil",
        fusion_head="gated_concat",
        missingness_policy="fold_median_plus_mask",
        endpoint_type="binary",
    )
    prop = worker.propose(req, tmp_path / "cand_vol")
    ok_dry, dry_msg = grader.dry_check_candidate(
        candidate_path=prop.candidate_path,
        declared_modalities=req.modalities,
        tier="l2",
    )
    assert ok_dry, f"volume_ref dry-check failed: {dry_msg}"

    rec = grader.evaluate(
        node_id="l2_vol",
        candidate_path=prop.candidate_path,
        declared_modalities=req.modalities,
        tier="l2",
    )
    assert rec["hard_gates_passed"], f"volume_ref eval failed: {rec['fail_reason']}"
    assert rec["auroc"] > 0.78

    # Security red-team: path traversal `../../etc/passwd` MUST fail at interlock validation!
    bad_bank = tmp_path / "bad_vol_bank.npz"
    with np.load(bank_path, allow_pickle=False) as z:
        d = {k: np.asarray(z[k]) for k in z.files}
    bad_refs = d["X_ct_vol"].tolist()
    bad_refs[0] = "../../etc/passwd"
    d["X_ct_vol"] = np.asarray(bad_refs, dtype=str)
    np.savez(bad_bank, **d)
    bad_spec = SearchSpec(
        study_name="bad_vol",
        clinical_question="Path traversal test",
        primary_endpoint="event",
        discovery_bank_path=bad_bank,
        media_store_root=media_dir,
        execution_tier="l2",
        modalities=spec.modalities,
    )
    with pytest.raises(ValueError, match="SECURITY VIOLATION"):
        validate_discovery_bank_and_interlock(bad_spec)


def test_l2_competing_risk_cross_attn_end_to_end(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    rng = np.random.default_rng(303)
    n = 200
    groups = np.arange(n, dtype=np.int64)
    folds = groups % 4
    X_clin = rng.normal(0.0, 1.0, size=(n, 4))
    X_img = rng.normal(0.0, 1.0, size=(n, 6, 5))
    sig = 0.9 * X_clin[:, 0] + 1.1 * np.mean(X_img[:, :, 0], axis=1)
    t_ev = rng.exponential(scale=500.0 * np.exp(-0.7 * sig)) + 15.0
    ev = (rng.uniform(0.0, 1.0, size=n) < 1.0 / (1.0 + np.exp(-sig + 0.2))).astype(np.int64)
    comp = ((ev == 0) & (rng.uniform(0.0, 1.0, size=n) < 0.25)).astype(np.int64)

    bank_path = tmp_path / "cr_bank.npz"
    np.savez(
        bank_path,
        groups=groups,
        folds=folds,
        time=t_ev,
        event=ev,
        competing_event=comp,
        X_clinical=X_clin,
        X_mri=X_img,
    )
    spec = SearchSpec(
        study_name="test_l2_cr",
        clinical_question="Test competing risk PyTorch Cross-Attn",
        primary_endpoint="tkr_vs_death",
        discovery_bank_path=bank_path,
        endpoint_type="competing_risk",
        eval_horizons=[250.0, 500.0],
        execution_tier="l2",
        modalities=[
            ModalitySpec(name="clinical", clinical_cost=0.1, is_anchor=True, kind="tabular"),
            ModalitySpec(name="mri", clinical_cost=0.6, kind="bag"),
        ],
        l2_max_train_oof_auroc_gap=0.22,
        l2_min_cal_slope=0.35,
        l2_max_cal_slope=2.50,
        per_eval_timeout_sec=180,
    )
    interlock = validate_discovery_bank_and_interlock(spec)
    grader = HodosGrader(spec, tmp_path / "receipts")
    worker = TorchMILWorker(spec, n_samples=interlock["n_samples"], n_events=interlock["n_events_minority"])
    req = NodeBrief(
        node_id="l2_cr",
        parent_id=None,
        study_name=spec.study_name,
        clinical_question=spec.clinical_question,
        primary_endpoint=spec.primary_endpoint,
        modalities=["clinical", "mri"],
        anchor_modality="clinical",
        temporal_policy="static_t0",
        backbone_family="torch_multimodal_cross_attn",
        fusion_head="cross_attn",
        missingness_policy="fold_median_plus_mask",
        endpoint_type="competing_risk",
        eval_horizons=[250.0, 500.0],
    )
    prop = worker.propose(req, tmp_path / "cand_cr")
    rec = grader.evaluate(
        node_id="l2_cr",
        candidate_path=prop.candidate_path,
        declared_modalities=req.modalities,
        tier="l2",
    )
    assert rec["hard_gates_passed"], f"L2 competing_risk failed: {rec['fail_reason']}"
    assert rec["auroc"] > 0.65


def test_l2_security_and_overfit_redteam(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    # 1. AST Guard blocks unsafe torch.load (missing weights_only=True or weights_only=False) & torch.hub & dunders
    v1 = audit_candidate_ast("import torch\nx = torch.load('evil.pt', weights_only=False)\n", tier="l2")
    assert not v1.ok and any("weights_only" in x for x in v1.violations)

    v2 = audit_candidate_ast("import torch\nx = torch.load('evil.pt')\n", tier="l2")
    assert not v2.ok and any("weights_only" in x for x in v2.violations)

    v3 = audit_candidate_ast("import torch\nx = torch.hub.load('repo', 'model')\n", tier="l2")
    assert not v3.ok and any("banned_torch_submodule" in x for x in v3.violations)

    v4 = audit_candidate_ast("import torch\nx = ().__class__.__bases__\n", tier="l2")
    assert not v4.ok and any("banned_attribute" in x for x in v4.violations)

    v_ok = audit_candidate_ast(
        "import torch\nimport torch.nn as nn\nclass M(nn.Module):\n    def __init__(self):\n        super().__init__()\n        self.l = nn.Linear(2, 1)\n",
        tier="l2",
    )
    assert v_ok.ok, f"Safe nn.Module should pass L2 AST guard, got {v_ok.violations}"

    # Build small noisy bank for overfit & parameter cap & frozen-vs-trainable tests
    rng = np.random.default_rng(404)
    n = 160
    groups = np.arange(n, dtype=np.int64)
    folds = groups % 4
    X = rng.normal(0.0, 1.0, size=(n, 12))
    y = (rng.uniform(0.0, 1.0, size=n) < 1.0 / (1.0 + np.exp(-0.9 * X[:, 0]))).astype(np.int64)
    bank_path = tmp_path / "rt_l2.npz"
    np.savez(bank_path, groups=groups, folds=folds, y=y, X_clinical=X)

    spec = SearchSpec(
        study_name="test_l2_rt",
        clinical_question="Red-team L2 gates",
        primary_endpoint="y",
        discovery_bank_path=bank_path,
        execution_tier="l2",
        modalities=[ModalitySpec(name="clinical", clinical_cost=0.1, is_anchor=True, kind="tabular")],
        l2_max_trainable_params=5_000,
        l2_max_train_oof_auroc_gap=0.12,
        l2_min_cal_slope=0.30,
        l2_max_cal_slope=3.0,
    )
    validate_discovery_bank_and_interlock(spec)
    grader = HodosGrader(spec, tmp_path / "receipts")

    # 2. Memorizing neural net (train AUC ~ 1.0, OOF AUC ~ 0.55) MUST be rejected by FAIL_L2_OVERFIT_GAP!
    cand_overfit = tmp_path / "cand_overfit.py"
    cand_overfit.write_text(
        """
import numpy as np
import torch
import torch.nn as nn

def get_spec():
    return {"modalities": ["clinical"], "trainable_parameter_count": 200}

class Memorizer(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(12, 48), nn.ReLU(), nn.Linear(48, 48), nn.ReLU(), nn.Linear(48, 1))
    def forward(self, x):
        return self.net(x).squeeze(-1)

def fit(tb, seed):
    torch.manual_seed(seed)
    X = torch.from_numpy(np.nan_to_num(tb["X_clinical"], nan=0.0).astype(np.float32))
    y = torch.from_numpy(tb["y"].astype(np.float32))
    net = Memorizer()
    opt = torch.optim.Adam(net.parameters(), lr=0.05)
    for _ in range(300):
        opt.zero_grad()
        loss = nn.functional.binary_cross_entropy_with_logits(net(X), y)
        loss.backward()
        opt.step()
    net.eval()
    return {"net": net, "trainable_parameter_count": sum(p.numel() for p in net.parameters() if p.requires_grad)}

def predict_proba(m, vb):
    X = torch.from_numpy(np.nan_to_num(vb["X_clinical"], nan=0.0).astype(np.float32))
    with torch.no_grad():
        return torch.sigmoid(m["net"](X)).numpy()
""",
        encoding="utf-8",
    )
    r_ov = grader.evaluate(node_id="rt_overfit", candidate_path=cand_overfit, declared_modalities=["clinical"], tier="l2")
    assert not r_ov["hard_gates_passed"]
    assert "FAIL_L2_OVERFIT_GAP" in str(r_ov["fail_reason"])

    # 3. Bloated trainable neural net lying about reported_params MUST be rejected by FAIL_L2_TRAINABLE_PARAM_CAP!
    cand_bloat = tmp_path / "cand_bloat.py"
    cand_bloat.write_text(
        """
import numpy as np
import torch
import torch.nn as nn

def get_spec():
    return {"modalities": ["clinical"], "trainable_parameter_count": 10}

class Bloated(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(12, 200), nn.ReLU(), nn.Linear(200, 100), nn.ReLU(), nn.Linear(100, 1))
    def forward(self, x):
        return self.net(x).squeeze(-1)

def fit(tb, seed):
    torch.manual_seed(seed)
    net = Bloated()
    net.eval()
    return {"net": net, "trainable_parameter_count": 10}

def predict_proba(m, vb):
    X = torch.from_numpy(np.nan_to_num(vb["X_clinical"], nan=0.0).astype(np.float32))
    with torch.no_grad():
        return torch.sigmoid(m["net"](X)).numpy()
""",
        encoding="utf-8",
    )
    r_bl = grader.evaluate(node_id="rt_bloat", candidate_path=cand_bloat, declared_modalities=["clinical"], tier="l2")
    assert not r_bl["hard_gates_passed"]
    assert "FAIL_L2_TRAINABLE_PARAM_CAP" in str(r_bl["fail_reason"])

    # 4. Large FROZEN backbone (>50k params) + tiny TRAINABLE head (65 params) MUST PASS parameter cap!
    cand_peft = tmp_path / "cand_peft.py"
    cand_peft.write_text(
        """
import numpy as np
import torch
import torch.nn as nn

def get_spec():
    return {"modalities": ["clinical"], "trainable_parameter_count": 65}

class FrozenPlusHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Sequential(nn.Linear(12, 256), nn.Tanh(), nn.Linear(256, 256), nn.Tanh(), nn.Linear(256, 16))
        for p in self.backbone.parameters():
            p.requires_grad = False
        self.head = nn.Linear(16 + 12, 1)
    def forward(self, x):
        with torch.no_grad():
            z = self.backbone(x)
        return self.head(torch.cat([z, x], dim=1)).squeeze(-1)

def fit(tb, seed):
    torch.manual_seed(seed)
    X = torch.from_numpy(np.nan_to_num(tb["X_clinical"], nan=0.0).astype(np.float32))
    y = torch.from_numpy(tb["y"].astype(np.float32))
    net = FrozenPlusHead()
    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=0.05, weight_decay=0.5)
    for _ in range(30):
        opt.zero_grad()
        loss = nn.functional.binary_cross_entropy_with_logits(net(X), y)
        loss.backward()
        opt.step()
    net.eval()
    return {"net": net, "trainable_parameter_count": sum(p.numel() for p in net.parameters() if p.requires_grad)}

def predict_proba(m, vb):
    X = torch.from_numpy(np.nan_to_num(vb["X_clinical"], nan=0.0).astype(np.float32))
    with torch.no_grad():
        return torch.sigmoid(m["net"](X)).numpy()
""",
        encoding="utf-8",
    )
    r_peft = grader.evaluate(node_id="rt_peft", candidate_path=cand_peft, declared_modalities=["clinical"], tier="l2")
    assert r_peft["hard_gates_passed"], f"Frozen backbone + small trainable head failed: {r_peft['fail_reason']}"
    assert r_peft["frozen_backbone_params"] > 50_000
    assert r_peft["trainable_neural_params"] == 29
