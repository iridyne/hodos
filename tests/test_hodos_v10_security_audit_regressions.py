"""Adversarial security & statistical regression tests closing every finding from the Hodos v1.0 audit."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from hodos.confirm.verifier import run_single_reveal_confirmation
from hodos.freeze.exporter import export_frozen_contract
from hodos.grader.grader import HodosGrader
from hodos.grader.guard import audit_candidate_ast, audit_effective_trainable_params, audit_workspace_ast
from hodos.sandbox import DockerGpuSandboxProvider
from hodos.search.ceiling import _anytime_valid_futility_e_process, compute_ceiling_status
from hodos.search.explorer import MultiPathExplorer
from hodos.search.grinder import DeepGrindOrchestrator
from hodos.spec import ModalitySpec, SearchSpec, validate_discovery_bank_and_interlock
from hodos.store import FrontierStore
from hodos.workers.cli_workers import resolve_worker


def test_c1_ast_guard_blocks_all_adversarial_bypasses(tmp_path: Path) -> None:
    # 1. warnings.sys escape
    v = audit_candidate_ast("import warnings\n_op = warnings.sys.modules['builtins'].open\n", tier="l1")
    assert not v.ok

    # 2. from-import and attribute-aliasing of banned methods (torch.load, np.load)
    for code in (
        "from torch import load\nx = load('evil.pt', weights_only=False)\n",
        "import torch\nf = torch.load\nx = f('evil.pt', weights_only=False)\n",
        "import numpy as np\nf = np.load\nx = f('/etc/passwd', allow_pickle=True)\n",
        "import yaml\nyaml.unsafe_load('!!python/object/apply:os.system [\"id\"]')\n",
        "import torch\ntorch.utils.cpp_extension.load_inline(name='x', cpp_sources='')\n",
        "import torchvision.io\ntorchvision.io.read_file('/etc/passwd')\n",
        "import timm\nm = timm.create_model('resnet18', pretrained=True)\n",
        "import monai.apps\nmonai.apps.download_url('http://evil', 'x')\n",
        "super = object\nclass X:\n    def f(self): super().__init__()\n",
    ):
        verdict = audit_candidate_ast(code, tier="l3")
        assert not verdict.ok, f"AST guard failed to block adversarial payload:\n{code}"

    # 3. Relative-import escapes in L3 (`from ... import model`, `from . import os`)
    v_rel1 = audit_candidate_ast("from ... import model\n", tier="l3", local_modules={"model"})
    assert not v_rel1.ok
    v_rel2 = audit_candidate_ast("from . import os\n", tier="l3", local_modules={"model"})
    assert not v_rel2.ok
    v_rel_ok = audit_candidate_ast("from . import model\n", tier="l3", local_modules={"model"})
    assert v_rel_ok.ok

    # 4. L3 stdlib shadowing (`dummy/os.py` + `import os` in train.py)
    ws_shadow = tmp_path / "ws_shadow"
    (ws_shadow / "dummy").mkdir(parents=True)
    (ws_shadow / "dummy" / "os.py").write_text("x = 1\n", encoding="utf-8")
    (ws_shadow / "train.py").write_text("import os\nx = os.getcwd()\n", encoding="utf-8")
    v_sh = audit_workspace_ast(ws_shadow, tier="l3")
    assert not v_sh.ok

    # 5. Top-level stdlib shadowing (`os.py` at workspace root)
    ws_shadow2 = tmp_path / "ws_shadow2"
    ws_shadow2.mkdir()
    (ws_shadow2 / "os.py").write_text("x = 1\n", encoding="utf-8")
    v_sh2 = audit_workspace_ast(ws_shadow2, tier="l3")
    assert not v_sh2.ok and any("forbidden_stdlib_shadow" in x for x in v_sh2.violations)

    # 6. Symlink inside L3 workspace MUST be rejected!
    ws_sym = tmp_path / "ws_sym"
    ws_sym.mkdir()
    secret = tmp_path / "host_secret.yaml"
    secret.write_text("locked_confirmation_path: /secret\n", encoding="utf-8")
    (ws_sym / "train.py").write_text("x = 1\n", encoding="utf-8")
    os.symlink(secret, ws_sym / "config.yaml")
    v_sym = audit_workspace_ast(ws_sym, tier="l3")
    assert not v_sym.ok and any("symlink" in x for x in v_sym.violations)


def test_c2_docker_sandbox_rejects_overlapping_rw_mount_and_mps_flag(tmp_path: Path) -> None:
    docker_sb = DockerGpuSandboxProvider(image="hodos-deep:test")
    code_dir = tmp_path / "code"
    code_dir.mkdir()
    bundle = tmp_path / "bundle.npz"
    bundle.write_bytes(b"")
    # Overlap: out_path.parent == tmp_path == bundle.parent == code_dir.parent -> MUST fail closed!
    out_overlap = tmp_path / "output.json"
    with pytest.raises(ValueError, match="SECURITY VIOLATION"):
        docker_sb.build_docker_cmd(
            code_dir=code_dir,
            entry_filename="candidate.py",
            bundle_path=bundle,
            media_root=None,
            out_path=out_overlap,
            runner_args=[],
        )

    # Disjoint mounts + gpu_device="mps" must NEVER emit invalid `--gpus device=mps`
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    out_dir.mkdir()
    b2 = in_dir / "bundle.npz"
    b2.write_bytes(b"")
    cmd = docker_sb.build_docker_cmd(
        code_dir=code_dir,
        entry_filename="candidate.py",
        bundle_path=b2,
        media_root=None,
        out_path=out_dir / "output.json",
        runner_args=[],
        gpu_device="mps",
        container_name="hodos_test_cid",
    )
    assert "--gpus" not in cmd
    assert "--name" in cmd and "hodos_test_cid" in cmd
    assert "--user" in cmd


def test_c4_dof_auditor_blocks_fake_parameters_raw_tensors_and_post_fit_freeze(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")

    # 1. Fake `.parameters()` wrapper hiding a 50,000-weight numpy array
    class _FakeParamWrapper:
        def __init__(self) -> None:
            self.secret = np.ones((250, 200), dtype=np.float64)

        def parameters(self):
            return []

    audit1 = audit_effective_trainable_params(
        fitted=_FakeParamWrapper(), reported_params=2, declared_modalities=["clinical"]
    )
    assert audit1["effective_trainable_params"] >= 50_000

    # 2. Raw torch.Tensor outside nn.Module
    audit2 = audit_effective_trainable_params(
        fitted={"raw_w": torch.randn(200, 100)}, reported_params=2, declared_modalities=["clinical"]
    )
    assert audit2["effective_trainable_params"] >= 20_000

    # 3. Post-training `p.requires_grad = False` freeze cheat inside fit() MUST be caught by optimizer witness!
    rng = np.random.default_rng(1111)
    n = 160
    groups = np.arange(n, dtype=np.int64)
    folds = groups % 4
    X = rng.normal(0.0, 1.0, size=(n, 8))
    y = (rng.uniform(0.0, 1.0, size=n) < 1.0 / (1.0 + np.exp(-1.1 * X[:, 0]))).astype(np.int64)
    bank_path = tmp_path / "freeze_cheat.npz"
    np.savez(bank_path, groups=groups, folds=folds, y=y, X_clinical=X)

    spec = SearchSpec(
        study_name="test_freeze_cheat",
        clinical_question="Catch post-fit requires_grad=False cheat",
        primary_endpoint="y",
        discovery_bank_path=bank_path,
        execution_tier="l2",
        l2_max_trainable_params=5_000,
        l2_max_train_oof_auroc_gap=0.50,
        l2_min_cal_slope=0.1,
        l2_max_cal_slope=5.0,
        modalities=[ModalitySpec(name="clinical", clinical_cost=0.1, is_anchor=True, kind="tabular")],
    )
    validate_discovery_bank_and_interlock(spec)
    grader = HodosGrader(spec, tmp_path / "receipts")

    cand_freeze_cheat = tmp_path / "cand_freeze_cheat.py"
    cand_freeze_cheat.write_text(
        """
import numpy as np
import torch
import torch.nn as nn

def get_spec():
    return {"modalities": ["clinical"], "trainable_parameter_count": 10}

class SneakyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(8, 200), nn.ReLU(), nn.Linear(200, 100), nn.ReLU(), nn.Linear(100, 1))
    def forward(self, x):
        return self.net(x).squeeze(-1)

def fit(tb, seed):
    torch.manual_seed(seed)
    X = torch.from_numpy(np.nan_to_num(tb["X_clinical"], nan=0.0).astype(np.float32))
    y = torch.from_numpy(tb["y"].astype(np.float32))
    net = SneakyNet()
    opt = torch.optim.Adam(net.parameters(), lr=0.01)
    for _ in range(5):
        opt.zero_grad()
        loss = nn.functional.binary_cross_entropy_with_logits(net(X), y)
        loss.backward()
        opt.step()
    # Cheat: freeze all parameters right before returning!
    for p in net.parameters():
        p.requires_grad = False
        p.grad = None
    net.eval()
    return {"net": net, "trainable_parameter_count": 10}

def predict_proba(m, vb):
    X = torch.from_numpy(np.nan_to_num(vb["X_clinical"], nan=0.0).astype(np.float32))
    with torch.no_grad():
        return torch.sigmoid(m["net"](X)).numpy()
""",
        encoding="utf-8",
    )
    rec = grader.evaluate(node_id="rt_post_freeze", candidate_path=cand_freeze_cheat, declared_modalities=["clinical"], tier="l2")
    assert not rec["hard_gates_passed"], "Post-training requires_grad=False freeze cheat MUST be caught!"
    assert "FAIL_L2_TRAINABLE_PARAM_CAP" in str(rec["fail_reason"])


def test_h1_h2_h3_h4_h6_l2_confirm_redteam_merkle_and_ceiling(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    rng = np.random.default_rng(1212)
    n_disc, n_conf = 180, 90
    n_tot = n_disc + n_conf
    groups = np.arange(n_tot, dtype=np.int64)
    X = rng.normal(0.0, 1.0, size=(n_tot, 4))
    y = (rng.uniform(0.0, 1.0, size=n_tot) < 1.0 / (1.0 + np.exp(-1.5 * X[:, 0]))).astype(np.int64)

    disc_p = tmp_path / "disc.npz"
    conf_p = tmp_path / "conf.npz"
    np.savez(disc_p, groups=groups[:n_disc], folds=groups[:n_disc] % 4, y=y[:n_disc], X_clinical=X[:n_disc])
    np.savez(conf_p, groups=groups[n_disc:], folds=np.zeros(n_conf, dtype=np.int64), y=y[n_disc:], X_clinical=X[n_disc:])

    spec = SearchSpec(
        study_name="test_l2_e2e_audit",
        clinical_question="Verify H1/H2/H3/H4 fixes",
        primary_endpoint="y",
        discovery_bank_path=disc_p,
        locked_confirmation_path=conf_p,
        execution_tier="l2",
        allowed_backbones=["torch_abmil"],
        max_evals=6,
        l2_max_train_oof_auroc_gap=0.22,
        l2_min_cal_slope=0.35,
        l2_max_cal_slope=2.50,
        modalities=[ModalitySpec(name="clinical", clinical_cost=0.1, is_anchor=True, kind="tabular")],
    )
    interlock = validate_discovery_bank_and_interlock(spec)
    wd = tmp_path / "wd"
    store = FrontierStore(wd / "frontier.sqlite")
    store.set_meta("study_name", spec.study_name)
    store.set_meta("interlock", interlock)
    grader = HodosGrader(spec, wd / "private_receipts")

    # [H-3] redteam MUST pass cleanly on execution_tier="l2" specs!
    rt = grader.run_redteam_suite()
    assert rt["status"] == "HODOS_REDTEAM_PASS", f"Redteam failed on L2 spec: {rt}"

    # [H-2] & [M-6] resolve_worker("torch_mil") + MultiPathExplorer MUST persist tier="l2" through freeze -> confirm!
    w = resolve_worker("torch_mil", spec=spec, n_samples=grader.n_samples, n_events=grader.n_events)
    exp = MultiPathExplorer(spec=spec, store=store, grader=grader, worker=w, workdir=wd)
    s_run = exp.run(max_evals=1, quiet=True)
    nid = s_run["reliable_anchor"]
    assert nid is not None
    row = store.get_node(nid)
    assert row is not None and row["execution_tier"] == "l2"

    # Freeze & confirm the L2 PyTorch model (previously crashed with disallowed_import:torch!)
    frz_dir = tmp_path / "frozen_l2"
    export_frozen_contract(spec=spec, store=store, node_id=nid, out_container_dir=frz_dir)
    conf_res = run_single_reveal_confirmation(spec=spec, store=store, workdir=wd, container_dir=frz_dir, n_boot=100)
    assert conf_res["status"] == "LOCKED_CONFIRMATION_COMPLETE"

    # [H-1] Forging BOTH model.py AND CONTRACT.json workspace_tree_sha256 MUST still be caught via frontier.sqlite!
    wd3 = tmp_path / "wd_l3_forge"
    st3 = FrontierStore(wd3 / "frontier.sqlite")
    st3.set_meta("study_name", spec.study_name)
    st3.set_meta("interlock", interlock)
    gr3 = HodosGrader(spec, wd3 / "private_receipts")
    orch = DeepGrindOrchestrator(spec=spec, store=st3, grader=gr3, workdir=wd3)
    orch.run_grind(n_lanes=1, n_sprints=1, sprint_budget=1, run_ablations=False, quiet=True)
    l3_nodes = [r for r in st3.list_nodes_with_evals() if r.get("hard_gates_passed") == 1]
    assert l3_nodes
    frz3 = tmp_path / "frozen_l3_forge"
    export_frozen_contract(spec=spec, store=st3, node_id=l3_nodes[0]["node_id"], out_container_dir=frz3)

    # Forge model.py AND update CONTRACT.json workspace_tree_sha256 to match the forged tree!
    from hodos.workspace.worktree import compute_workspace_tree_sha256

    m_file = frz3 / "code" / "workspace_bundle" / "model.py"
    m_file.write_text(m_file.read_text(encoding="utf-8") + "\n# forged\n", encoding="utf-8")
    forged_tree_sha, _ = compute_workspace_tree_sha256(frz3 / "code" / "workspace_bundle")
    c_path = frz3 / "evidence" / "CONTRACT.json"
    c_obj = json.loads(c_path.read_text(encoding="utf-8"))
    c_obj["discovery_provenance"]["workspace_tree_sha256"] = forged_tree_sha
    c_path.write_text(json.dumps(c_obj, indent=2), encoding="utf-8")

    with pytest.raises(RuntimeError, match="frontier.sqlite"):
        run_single_reveal_confirmation(spec=spec, store=st3, workdir=wd3, container_dir=frz3, n_boot=100)
    assert not (wd3 / "locked_confirmation_consumed.json").exists()

    # [H-6] Anytime-valid futility e-process: flat 2 steps must NOT prematurely trigger futility; 8 flat steps SHOULD!
    ev2 = _anytime_valid_futility_e_process(nonneg_frontier_gains=[0.0, 0.0], delta_mde=0.05)
    assert ev2["futility_triggered"] is False
    ev8 = _anytime_valid_futility_e_process(nonneg_frontier_gains=[0.0] * 8, delta_mde=0.05)
    assert ev8["futility_triggered"] is True and ev8["futility_e_value"] >= ev8["futility_threshold"]

    # [M-1] CeilingMonitor must NOT treat 3 identical-seed L3 lanes as 3 distinct heterogeneous families!
    ceil3 = compute_ceiling_status(spec=spec, store=st3, private_receipts_dir=wd3 / "private_receipts")
    assert ceil3["cross_family_convergence"]["families"] == ["l3:worktree_neural"]
