"""Phase 3 tests: Native & Docker GPU SandboxProviders, macOS MPS graceful fallback, and optional MONAI/LoRA/LLRD recipes."""

from __future__ import annotations

import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

from hodos.grader.grader import HodosGrader
from hodos.sandbox import (
    DockerGpuSandboxProvider,
    NativeSandboxProvider,
    resolve_sandbox_provider,
)
from hodos.sandbox.native import build_macos_seatbelt_profile
from hodos.spec import ModalitySpec, SearchSpec, validate_discovery_bank_and_interlock
from hodos.workers.base import NodeBrief
from hodos.workers.medical_recipes import (
    apply_lora_to_backbone,
    build_llrd_param_groups,
    build_monai_3d_transform_pipeline,
    detect_deep_stack,
    resolve_offline_pretrained_path,
)
from hodos.workers.template_worker import DeterministicTemplateWorker


def test_native_sandbox_provider_end_to_end_and_seatbelt_profile(tmp_path: Path) -> None:
    rng = np.random.default_rng(808)
    n = 160
    groups = np.arange(n, dtype=np.int64)
    folds = groups % 4
    X = rng.normal(0.0, 1.0, size=(n, 4))
    y = (rng.uniform(0.0, 1.0, size=n) < 1.0 / (1.0 + np.exp(-1.2 * X[:, 0]))).astype(np.int64)
    bank_path = tmp_path / "sb_bank.npz"
    np.savez(bank_path, groups=groups, folds=folds, y=y, X_clinical=X)

    spec = SearchSpec(
        study_name="test_native_sb",
        clinical_question="Test NativeSandboxProvider",
        primary_endpoint="y",
        discovery_bank_path=bank_path,
        sandbox_mode="native",
        modalities=[ModalitySpec(name="clinical", clinical_cost=0.1, is_anchor=True, kind="tabular")],
    )
    validate_discovery_bank_and_interlock(spec)

    sb = NativeSandboxProvider(use_macos_seatbelt=False)
    ok_v, msg_v = sb.validate()
    assert ok_v, msg_v

    grader = HodosGrader(spec, tmp_path / "receipts", sandbox_provider=sb)
    worker = DeterministicTemplateWorker()
    brief = NodeBrief(
        node_id="sb01",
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
    )
    art = worker.propose(brief, tmp_path / "cand")
    rec = grader.evaluate(node_id="sb01", candidate_path=art.candidate_path, declared_modalities=["clinical"], is_incumbent=True)
    assert rec["hard_gates_passed"], f"Native sandbox eval failed: {rec['fail_reason']}"
    assert rec["auroc"] > 0.72

    # Verify macOS seatbelt SBPL generator syntax
    prof = build_macos_seatbelt_profile(writable_dirs=[tmp_path], deny_network=True)
    assert "(deny file-write*)" in prof
    assert "(deny network*)" in prof
    assert "(allow file-write*" in prof


def test_docker_gpu_sandbox_hardening_flags_and_macos_fallback(tmp_path: Path) -> None:
    docker_sb = DockerGpuSandboxProvider(image="hodos-deep:test", memory_limit="24g", pids_limit=128)
    code_dir = tmp_path / "code"
    code_dir.mkdir()
    bundle = tmp_path / "in" / "bundle.npz"
    bundle.parent.mkdir()
    bundle.write_bytes(b"")
    media = tmp_path / "media"
    media.mkdir()
    out_p = tmp_path / "out" / "output.json"
    out_p.parent.mkdir()

    cmd = docker_sb.build_docker_cmd(
        code_dir=code_dir,
        entry_filename="hodos_entry.py",
        bundle_path=bundle,
        media_root=media,
        out_path=out_p,
        runner_args=[
            "42",
            "1",
            "binary",
            "[]",
            "--tier",
            "l3",
            "--media-root",
            str(media),
            "--workspace-dir",
            str(code_dir),
        ],
        gpu_device="0",
    )

    assert "--network=none" in cmd
    assert "--read-only" in cmd
    assert "--cap-drop=ALL" in cmd
    assert "--security-opt=no-new-privileges" in cmd
    assert "--pids-limit=128" in cmd
    assert "--memory=24g" in cmd
    assert "--gpus" in cmd and "device=0" in cmd

    # Verify read-only mounts for code, input, media, hodos_src and ONLY output is :rw
    mounts = [cmd[i + 1] for i, tok in enumerate(cmd) if tok == "-v"]
    assert any(m.endswith(":/code:ro") for m in mounts)
    assert any(m.endswith(":/input:ro") for m in mounts)
    assert any(m.endswith(":/media:ro") for m in mounts)
    assert any(m.endswith(":/hodos_src:ro") for m in mounts)
    rw_mounts = [m for m in mounts if m.endswith(":rw")]
    assert len(rw_mounts) == 1 and rw_mounts[0].endswith(":/output:rw")

    # Verify host paths were rewritten to container paths
    assert "/media" in cmd and str(media) not in cmd[cmd.index("hodos-deep:test") :]
    assert "/code" in cmd and str(code_dir) not in cmd[cmd.index("hodos-deep:test") :]

    # On macOS, validate() MUST report MPS VM limitation and resolve_sandbox_provider MUST gracefully fall back
    if sys.platform == "darwin":
        ok_d, msg_d = docker_sb.validate()
        assert not ok_d and "MPS" in msg_d
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            resolved = resolve_sandbox_provider("docker", docker_image="hodos-deep:test", allow_fallback=True)
            assert resolved.name == "native"
            assert any("falling back to NativeSandboxProvider" in str(w.message) for w in caught)


def test_medical_recipes_lora_llrd_monai_and_offline_cache(tmp_path: Path) -> None:
    stack = detect_deep_stack()
    assert isinstance(stack["torch"], bool)
    assert isinstance(stack["monai"], bool)

    if not stack["monai"]:
        with pytest.raises(ImportError, match=r"hodos\[deep\]"):
            build_monai_3d_transform_pipeline(modality="ct")

    # Offline pretrained cache & path traversal guard
    cache_dir = tmp_path / "weights_ro"
    cache_dir.mkdir()
    ckpt = cache_dir / "med_backbone.pt"
    ckpt.write_bytes(b"weights")
    old_env = os.environ.get("HODOS_PRETRAINED_CACHE")
    try:
        os.environ["HODOS_PRETRAINED_CACHE"] = str(cache_dir)
        assert resolve_offline_pretrained_path("med_backbone.pt") == ckpt.resolve()
        with pytest.raises(ValueError, match="SECURITY VIOLATION"):
            resolve_offline_pretrained_path("../../etc/passwd")
    finally:
        if old_env is None:
            os.environ.pop("HODOS_PRETRAINED_CACHE", None)
        else:
            os.environ["HODOS_PRETRAINED_CACHE"] = old_env

    torch = pytest.importorskip("torch")
    import torch.nn as nn

    class _MockBackbone(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.block1_fc1 = nn.Linear(256, 256)
            self.block2_fc2 = nn.Linear(256, 256)
            self.block3_proj = nn.Linear(256, 128)
            self.head = nn.Linear(128, 1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = torch.relu(self.block1_fc1(x))
            h = torch.relu(self.block2_fc2(h))
            h = torch.relu(self.block3_proj(h))
            return self.head(h)

    m = _MockBackbone()
    lora_info = apply_lora_to_backbone(m, rank=4, alpha=16.0)
    adapted = lora_info["model"]
    # Unfreeze head for clinical fine-tuning
    for p in adapted.head.parameters():
        p.requires_grad = True
    trainable_tot = sum(p.numel() for p in adapted.parameters() if p.requires_grad)
    total_tot = sum(p.numel() for p in adapted.parameters())
    assert trainable_tot / total_tot < 0.05, f"LoRA trainable fraction too high: {trainable_tot}/{total_tot}"

    # Verify forward + backward works cleanly
    x = torch.randn(4, 256)
    loss = adapted(x).pow(2).mean()
    loss.backward()

    # Verify LLRD param groups decay monotonically from head -> top body -> bottom body
    pgs = build_llrd_param_groups(adapted, base_lr=1e-4, head_lr=1e-3, layer_decay=0.85)
    assert pgs[0]["lr"] == pytest.approx(1e-3)
    assert pgs[-1]["lr"] >= pgs[1]["lr"]
