"""Optional zero-core-dependency medical imaging & PEFT/LoRA recipes (`MONAI`, `peft`, `LLRD`, offline cache).

Keeps `import hodos` 100% free of heavy ML dependencies: `torch`, `monai`, `peft`, and `timm` are imported
strictly lazily inside helper functions with graceful diagnostics and clean-room PyTorch LoRA fallback.
"""

from __future__ import annotations

import importlib.util
import math
import os
from pathlib import Path
from typing import Any


def _has_pkg(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def detect_deep_stack() -> dict[str, Any]:
    """Inspect optional deep-learning & medical imaging packages available on the current machine."""
    info: dict[str, Any] = {
        "torch": _has_pkg("torch"),
        "cuda_available": False,
        "mps_available": False,
        "monai": _has_pkg("monai"),
        "peft": _has_pkg("peft"),
        "timm": _has_pkg("timm"),
        "nibabel": _has_pkg("nibabel"),
        "pretrained_cache_dir": os.environ.get("HODOS_PRETRAINED_CACHE") or None,
    }
    if info["torch"]:
        import torch

        info["torch_version"] = str(torch.__version__)
        info["cuda_available"] = bool(torch.cuda.is_available())
        info["mps_available"] = bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available())
    return info


def resolve_offline_pretrained_path(filename: str) -> Path:
    """Resolve a local pretrained checkpoint ONLY under `HODOS_PRETRAINED_CACHE` (blocks network downloads)."""
    cache_env = os.environ.get("HODOS_PRETRAINED_CACHE")
    if not cache_env:
        raise RuntimeError(
            "HODOS_PRETRAINED_CACHE is not set. Pre-download foundation model weights offline into a local "
            "read-only directory and set HODOS_PRETRAINED_CACHE before running L2/L3 evaluation."
        )
    root = Path(cache_env).resolve()
    rel = Path(filename)
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError(f"SECURITY VIOLATION: invalid offline pretrained weight path: {filename!r}")
    target = (root / rel).resolve()
    target.relative_to(root)
    if not target.is_file():
        raise FileNotFoundError(f"Offline pretrained weight not found under HODOS_PRETRAINED_CACHE: {target}")
    return target


def build_monai_3d_transform_pipeline(
    *,
    image_key: str = "image",
    modality: str = "ct",
    pixdim: tuple[float, float, float] = (1.5, 1.5, 1.5),
    hu_window: tuple[float, float] = (-1000.0, 400.0),
    training: bool = True,
) -> Any:
    """Return a standardized MONAI 3D medical dictionary transform pipeline (lazy `monai` import)."""
    if not _has_pkg("monai"):
        raise ImportError(
            "Optional package `monai` is not installed. Install with `pip install 'hodos[deep]'` "
            "or `pip install monai>=1.5` to activate 3D MONAI medical transforms."
        )
    from monai.transforms import (
        Compose,
        EnsureChannelFirstd,
        NormalizeIntensityd,
        Orientationd,
        RandAffined,
        RandFlipd,
        RandGaussianNoised,
        ScaleIntensityRanged,
        Spacingd,
    )

    tx: list[Any] = [
        EnsureChannelFirstd(keys=[image_key]),
        Orientationd(keys=[image_key], axcodes="RAS"),
        Spacingd(keys=[image_key], pixdim=pixdim, mode="bilinear"),
    ]
    if modality.strip().lower() == "ct":
        tx.append(
            ScaleIntensityRanged(
                keys=[image_key],
                a_min=hu_window[0],
                a_max=hu_window[1],
                b_min=0.0,
                b_max=1.0,
                clip=True,
            )
        )
    else:
        tx.append(NormalizeIntensityd(keys=[image_key], nonzero=True, channel_wise=True))

    if training:
        tx.extend(
            [
                RandFlipd(keys=[image_key], prob=0.5, spatial_axis=0),
                RandAffined(
                    keys=[image_key],
                    prob=0.35,
                    rotate_range=(0.1, 0.1, 0.1),
                    scale_range=(0.08, 0.08, 0.08),
                    padding_mode="border",
                ),
                RandGaussianNoised(keys=[image_key], prob=0.25, mean=0.0, std=0.03),
            ]
        )
    return Compose(tx)


def apply_lora_to_backbone(
    model: Any,
    *,
    rank: int = 4,
    alpha: float = 16.0,
    target_modules: tuple[str, ...] = ("qkv", "proj", "fc1", "fc2", "linear"),
    dropout: float = 0.1,
) -> dict[str, Any]:
    """Freeze 100% of backbone weights and inject low-rank LoRA adapters (uses `peft` if installed, else clean-room PyTorch)."""
    if not _has_pkg("torch"):
        raise ImportError("PyTorch is required for `apply_lora_to_backbone`. Install with `pip install 'hodos[deep]'`.")
    import torch
    import torch.nn as nn

    if rank < 1 or rank > 16:
        raise ValueError(f"Small-sample clinical LoRA rank must be in [1, 16] (got {rank})")

    # Freeze base backbone strictly first
    for p in model.parameters():
        p.requires_grad = False

    if _has_pkg("peft"):
        from peft import LoraConfig, get_peft_model

        matched_names = [
            name
            for name, mod in model.named_modules()
            if isinstance(mod, nn.Linear) and any(t in name.lower() for t in target_modules)
        ]
        if matched_names:
            cfg = LoraConfig(
                r=rank,
                lora_alpha=int(alpha),
                lora_dropout=dropout,
                target_modules=matched_names,
                bias="none",
            )
            peft_model = get_peft_model(model, cfg)
            trainable = sum(int(p.numel()) for p in peft_model.parameters() if p.requires_grad)
            total = sum(int(p.numel()) for p in peft_model.parameters())
            return {
                "model": peft_model,
                "backend": "peft",
                "rank": rank,
                "trainable_params": trainable,
                "total_params": total,
                "trainable_fraction": round(trainable / max(1, total), 6),
            }

    # Clean-room zero-dependency PyTorch LoRA wrapper for nn.Linear layers (Apache-2.0)
    class _LoRALinear(nn.Module):
        def __init__(self, base: nn.Linear, r: int, lora_alpha: float, drop: float) -> None:
            super().__init__()
            self.base = base
            for p in self.base.parameters():
                p.requires_grad = False
            self.scale = float(lora_alpha) / float(r)
            self.drop = nn.Dropout(drop)
            self.lora_a = nn.Parameter(torch.empty(r, base.in_features))
            self.lora_b = nn.Parameter(torch.zeros(base.out_features, r))
            nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.base(x) + (self.drop(x) @ self.lora_a.t() @ self.lora_b.t()) * self.scale

    replaced = 0
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            full_name = f"{name}.{child_name}" if name else child_name
            if isinstance(child, nn.Linear) and (
                not target_modules or any(t in full_name.lower() for t in target_modules)
            ):
                if min(child.in_features, child.out_features) >= rank * 2:
                    setattr(module, child_name, _LoRALinear(child, rank, alpha, dropout))
                    replaced += 1

    # Fallback: if no module matched target_modules filter, adapt the largest Linear layers
    if replaced == 0:
        for name, module in list(model.named_modules()):
            for child_name, child in list(module.named_children()):
                if isinstance(child, nn.Linear) and min(child.in_features, child.out_features) >= rank * 2:
                    setattr(module, child_name, _LoRALinear(child, rank, alpha, dropout))
                    replaced += 1

    trainable = sum(int(p.numel()) for p in model.parameters() if p.requires_grad)
    total = sum(int(p.numel()) for p in model.parameters())
    return {
        "model": model,
        "backend": "clean_room_torch_lora",
        "rank": rank,
        "layers_adapted": replaced,
        "trainable_params": trainable,
        "total_params": total,
        "trainable_fraction": round(trainable / max(1, total), 6),
    }


def build_llrd_param_groups(
    model: Any,
    *,
    base_lr: float = 1e-4,
    head_lr: float = 1e-3,
    layer_decay: float = 0.85,
    weight_decay: float = 0.05,
    head_keywords: tuple[str, ...] = ("head", "classifier", "fc_out"),
) -> list[dict[str, Any]]:
    """Build Layer-wise Learning Rate Decay (LLRD) optimizer parameter groups (AutoGluon-Multimodal paradigm)."""
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    head_params = [p for n, p in named if any(k in n.lower() for k in head_keywords)]
    body_named = [(n, p) for n, p in named if not any(k in n.lower() for k in head_keywords)]

    groups: list[dict[str, Any]] = []
    if head_params:
        groups.append({"params": head_params, "lr": float(head_lr), "weight_decay": float(weight_decay)})

    n_body = max(1, len(body_named))
    for idx, (_name, p) in enumerate(body_named):
        depth_from_top = max(0, n_body - 1 - idx)
        lr_i = float(base_lr) * (float(layer_decay) ** min(depth_from_top, 12))
        groups.append({"params": [p], "lr": lr_i, "weight_decay": float(weight_decay)})
    return groups
