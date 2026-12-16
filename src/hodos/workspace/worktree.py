"""Multi-file git worktree seed repository, lane isolation, detached-commit grading, and Merkle tree hashing."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import textwrap
from pathlib import Path
from typing import Any

import yaml

from hodos.spec import SearchSpec, sha256_file

_IGNORED_DIRS = frozenset({".git", "__pycache__", ".pytest_cache", ".mypy_cache"})
_IGNORED_FILES = frozenset({".DS_Store"})


def _run_git(repo_dir: Path, args: list[str]) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo_dir), *args],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed in {repo_dir}: {(proc.stderr or proc.stdout).strip()}")
    return proc.stdout.strip()


def compute_workspace_tree_sha256(root_dir: Path) -> tuple[str, dict[str, str]]:
    """Compute deterministic Merkle-like sorted-manifest SHA-256 over every source/config file (rejects symlinks)."""
    root = root_dir.resolve()
    file_hashes: dict[str, str] = {}
    for p in sorted(root.rglob("*")):
        rel_parts = p.relative_to(root).parts
        if any(part in _IGNORED_DIRS for part in rel_parts):
            continue
        if p.is_symlink():
            raise RuntimeError(f"SECURITY VIOLATION: symlink forbidden inside L3 workspace: {p.relative_to(root).as_posix()}")
        if not p.is_file():
            continue
        if p.name in _IGNORED_FILES:
            continue
        rel_posix = p.relative_to(root).as_posix()
        file_hashes[rel_posix] = sha256_file(p)
    manifest = "\n".join(f"{k}:{v}" for k, v in sorted(file_hashes.items()))
    tree_sha = hashlib.sha256(manifest.encode("utf-8")).hexdigest()
    return tree_sha, file_hashes


def _render_hodos_entry(modalities: list[str], endpoint_type: str) -> str:
    ep = endpoint_type.strip().lower()
    return textwrap.dedent(
        f'''\
        """IMMUTABLE Hodos L3 Entry Contract — DO NOT MODIFY (SHA-256 verified by Control Plane)."""
        from __future__ import annotations

        from typing import Any

        import numpy as np

        import train as hodos_train

        MODALITIES = {json.dumps(list(modalities))}
        ENDPOINT_TYPE = {ep!r}


        def get_spec() -> dict[str, Any]:
            return {{
                "modalities": list(MODALITIES),
                "endpoint_type": ENDPOINT_TYPE,
                "execution_tier": "l3",
                "trainable_parameter_count": 1,
            }}


        def fit(train_bundle: dict[str, Any], seed: int) -> dict[str, Any]:
            cfg = dict(train_bundle.get("workspace_config") or {{}})
            return hodos_train.train_fold_model(
                train_bundle=train_bundle,
                modalities=list(MODALITIES),
                endpoint_type=ENDPOINT_TYPE,
                config=cfg,
                seed=seed,
            )


        def predict_proba(model: dict[str, Any], valid_bundle: dict[str, Any]) -> np.ndarray:
            return hodos_train.predict_proba(model, valid_bundle, list(MODALITIES))


        def predict_risk(model: dict[str, Any], valid_bundle: dict[str, Any]) -> np.ndarray:
            return hodos_train.predict_risk(model, valid_bundle, list(MODALITIES))


        def predict_cif_at(model: dict[str, Any], valid_bundle: dict[str, Any], horizons: list[float]) -> np.ndarray:
            return hodos_train.predict_cif_at(model, valid_bundle, list(MODALITIES), horizons)
        '''
    )


def _render_dataset_py() -> str:
    return textwrap.dedent(
        '''\
        """Modular L3 preprocessing & augmentation for 2D tabular, 3D slice-bag, and 1D volume_ref."""
        from __future__ import annotations

        from typing import Any

        import numpy as np


        def is_vol_ref(arr: Any) -> bool:
            return isinstance(arr, np.ndarray) and arr.ndim == 1 and arr.dtype.kind in {"U", "S"}


        def extract_volume_slices(bundle: dict[str, Any], mod: str) -> tuple[np.ndarray, np.ndarray]:
            refs = bundle[f"X_{mod}"]
            loader = bundle.get("load_volume")
            if loader is None:
                raise RuntimeError("volume_ref modality requires `bundle['load_volume']`")
            bags: list[np.ndarray] = []
            masks: list[np.ndarray] = []
            for raw in refs.tolist():
                ref = raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
                vol = np.nan_to_num(np.asarray(loader(ref), dtype=np.float32), nan=0.0)
                if vol.ndim == 1:
                    vol = np.tile(vol[None, :], (8, 1))
                elif vol.ndim == 2:
                    chunks = np.array_split(vol, min(8, vol.shape[0]), axis=0)
                    vol = np.stack(
                        [
                            np.array([float(c.mean()), float(c.std()), float(np.quantile(c, 0.25)), float(np.quantile(c, 0.75))], dtype=np.float32)
                            for c in chunks
                        ],
                        axis=0,
                    )
                else:
                    if vol.ndim >= 4:
                        vol = np.mean(vol, axis=0)
                    chunks = np.array_split(vol, min(8, vol.shape[0]), axis=0)
                    feats = []
                    for c in chunks:
                        flat = c.reshape(-1)
                        h, w = c.shape[-2], c.shape[-1]
                        center = c[..., h // 4 : max(h // 4 + 1, 3 * h // 4), w // 4 : max(w // 4 + 1, 3 * w // 4)].reshape(-1)
                        feats.append(
                            np.array(
                                [float(flat.mean()), float(flat.std()), float(center.mean()), float(center.std()), float(center.mean() - flat.mean())],
                                dtype=np.float32,
                            )
                        )
                    vol = np.stack(feats, axis=0)
                # Normalize depth to fixed S=8 with valid mask so variable-depth patient scans stack cleanly
                s_cur = vol.shape[0]
                if s_cur < 8:
                    pad = np.zeros((8 - s_cur, vol.shape[1]), dtype=np.float32)
                    vol = np.concatenate([vol, pad], axis=0)
                    m_vec = np.concatenate([np.ones(s_cur, dtype=np.float32), np.zeros(8 - s_cur, dtype=np.float32)])
                else:
                    vol = vol[:8]
                    m_vec = np.ones(8, dtype=np.float32)
                bags.append(vol.astype(np.float32))
                masks.append(m_vec)
            arr = np.stack(bags, axis=0)
            return arr, np.stack(masks, axis=0)


        def fit_preprocessors(train_bundle: dict[str, Any], modalities: list[str]) -> dict[str, dict[str, Any]]:
            preps: dict[str, dict[str, Any]] = {}
            for m in modalities:
                raw = train_bundle[f"X_{m}"]
                if is_vol_ref(raw):
                    X, _ = extract_volume_slices(train_bundle, m)
                    kind = "bag"
                else:
                    X = np.asarray(raw, dtype=np.float32)
                    kind = "bag" if X.ndim == 3 else "tabular"
                if kind == "bag":
                    flat = X.reshape(-1, X.shape[-1])
                    med = np.nanmedian(flat, axis=0)
                    med = np.where(np.isfinite(med), med, 0.0).astype(np.float32)
                    clean = np.where(np.isnan(flat), med, flat)
                    mu = np.mean(clean, axis=0).astype(np.float32)
                    sd = np.where(np.std(clean, axis=0) > 1e-6, np.std(clean, axis=0), 1.0).astype(np.float32)
                    preps[m] = {"kind": "bag", "is_vol_ref": is_vol_ref(raw), "med": med, "mu": mu, "sd": sd, "in_dim": int(X.shape[-1])}
                else:
                    med = np.nanmedian(X, axis=0)
                    med = np.where(np.isfinite(med), med, 0.0).astype(np.float32)
                    miss_rate = np.mean(np.isnan(X), axis=0)
                    mask_cols = np.flatnonzero(miss_rate >= 0.02).astype(np.int64)
                    clean = np.where(np.isnan(X), med, X)
                    mu = np.mean(clean, axis=0).astype(np.float32)
                    sd = np.where(np.std(clean, axis=0) > 1e-6, np.std(clean, axis=0), 1.0).astype(np.float32)
                    preps[m] = {
                        "kind": "tabular",
                        "is_vol_ref": False,
                        "med": med,
                        "mu": mu,
                        "sd": sd,
                        "mask_cols": mask_cols,
                        "in_dim": int(X.shape[1] + len(mask_cols)),
                    }
            return preps


        def transform_bundle(
            bundle: dict[str, Any],
            modalities: list[str],
            preps: dict[str, dict[str, Any]],
            *,
            augment: bool = False,
            rng: np.random.Generator | None = None,
        ) -> dict[str, tuple[np.ndarray, np.ndarray | None]]:
            out: dict[str, tuple[np.ndarray, np.ndarray | None]] = {}
            for m in modalities:
                p = preps[m]
                if p["is_vol_ref"]:
                    X, mask = extract_volume_slices(bundle, m)
                    X = np.clip((np.where(np.isnan(X), p["med"], X) - p["mu"]) / p["sd"], -6.0, 6.0).astype(np.float32)
                else:
                    X = np.asarray(bundle[f"X_{m}"], dtype=np.float32)
                    if p["kind"] == "bag":
                        mk = f"M_{m}"
                        mask = (np.asarray(bundle[mk], dtype=np.float32) > 0.5).astype(np.float32) if mk in bundle else (~np.isnan(X)).any(axis=2).astype(np.float32)
                        X = np.clip((np.where(np.isnan(X), p["med"], X) - p["mu"]) / p["sd"], -6.0, 6.0).astype(np.float32)
                    else:
                        nan_m = np.isnan(X)
                        X = np.clip((np.where(nan_m, p["med"], X) - p["mu"]) / p["sd"], -6.0, 6.0).astype(np.float32)
                        if len(p["mask_cols"]) > 0:
                            X = np.concatenate([X, nan_m[:, p["mask_cols"]].astype(np.float32)], axis=1)
                        mask = None
                if augment and rng is not None:
                    X = X + rng.normal(0.0, 0.05, size=X.shape).astype(np.float32)
                out[m] = (X, mask)
            return out
        '''
    )


def _render_model_py() -> str:
    return textwrap.dedent(
        '''\
        """Modular L3 multimodal PyTorch architecture with explicit MLE-STAR ablation toggles."""
        from __future__ import annotations

        from typing import Any

        import torch
        import torch.nn as nn


        class BagBranch(nn.Module):
            def __init__(self, in_dim: int, hidden_dim: int, dropout: float, use_attention: bool = True) -> None:
                super().__init__()
                self.use_attention = use_attention
                self.proj = nn.Sequential(
                    nn.Linear(in_dim, hidden_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                )
                self.att_v = nn.Linear(hidden_dim, hidden_dim)
                self.att_u = nn.Linear(hidden_dim, hidden_dim)
                self.att_w = nn.Linear(hidden_dim, 1)
                self.out_norm = nn.LayerNorm(hidden_dim)

            def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
                h = self.proj(x)
                if not self.use_attention:
                    if mask is not None:
                        m = (mask > 0.5).float().unsqueeze(-1)
                        return self.out_norm(torch.sum(h * m, dim=1) / torch.clamp(m.sum(dim=1), min=1.0))
                    return self.out_norm(torch.mean(h, dim=1))
                gate = torch.tanh(self.att_v(h)) * torch.sigmoid(self.att_u(h))
                logits = self.att_w(gate).squeeze(-1) + 0.35 * torch.norm(h, dim=-1)
                if mask is not None:
                    sm = mask > 0.5
                    sm = torch.where(~sm.any(dim=1, keepdim=True), torch.ones_like(sm), sm)
                    logits = logits.masked_fill(~sm, -1e4)
                alpha = torch.softmax(logits, dim=1)
                return self.out_norm(torch.sum(h * alpha.unsqueeze(-1), dim=1))


        class MultimodalGrindNet(nn.Module):
            def __init__(
                self,
                modalities: list[str],
                preps: dict[str, dict[str, Any]],
                hidden_dim: int,
                dropout: float,
                toggles: dict[str, Any],
            ) -> None:
                super().__init__()
                self.modalities = list(modalities)
                use_att = bool(toggles.get("use_attention_pool", True))
                self.branches = nn.ModuleDict()
                for m in self.modalities:
                    p = preps[m]
                    if p["kind"] == "bag":
                        self.branches[m] = BagBranch(p["in_dim"], hidden_dim, dropout, use_attention=use_att)
                    else:
                        self.branches[m] = nn.Sequential(
                            nn.Linear(p["in_dim"], hidden_dim),
                            nn.LayerNorm(hidden_dim),
                            nn.GELU(),
                            nn.Dropout(dropout),
                        )
                self.head = nn.Sequential(
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim * len(self.modalities), 1),
                )

            def forward(self, mod_tensors: dict[str, tuple[torch.Tensor, torch.Tensor | None]]) -> torch.Tensor:
                reps = []
                for m in self.modalities:
                    x, mask = mod_tensors[m]
                    br = self.branches[m]
                    reps.append(br(x, mask) if isinstance(br, BagBranch) else br(x))
                z = torch.cat(reps, dim=1)
                return self.head(z).squeeze(-1)


        def build_model(
            modalities: list[str],
            preps: dict[str, dict[str, Any]],
            config: dict[str, Any],
        ) -> nn.Module:
            toggles = dict(config.get("ablation_toggles") or {})
            return MultimodalGrindNet(
                modalities=modalities,
                preps=preps,
                hidden_dim=int(config.get("hidden_dim", 16)),
                dropout=float(config.get("dropout", 0.30)),
                toggles=toggles,
            )
        '''
    )


def _render_losses_py() -> str:
    return textwrap.dedent(
        '''\
        """Modular L3 loss & regularization functions (binary, survival, competing_risk)."""
        from __future__ import annotations

        from typing import Any

        import torch
        import torch.nn as nn
        import torch.nn.functional as F


        def compute_loss(
            *,
            logits: torch.Tensor,
            model: nn.Module,
            endpoint_type: str,
            y: torch.Tensor | None = None,
            time_t: torch.Tensor | None = None,
            event_t: torch.Tensor | None = None,
            comp_t: torch.Tensor | None = None,
            config: dict[str, Any] | None = None,
        ) -> torch.Tensor:
            toggles = dict((config or {}).get("ablation_toggles") or {})
            use_aux = bool(toggles.get("use_aux_reg", True))
            if endpoint_type == "binary":
                assert y is not None
                yb = y * 0.96 + 0.02 if use_aux else y
                base = F.binary_cross_entropy_with_logits(logits, yb)
            else:
                assert time_t is not None and event_t is not None
                order = torch.argsort(time_t, descending=True)
                eta = torch.clamp(logits[order], -15.0, 15.0)
                ev = event_t[order]
                if comp_t is not None:
                    comp = comp_t[order]
                    exp_eta = torch.exp(eta)
                    cum_risk = torch.cumsum(exp_eta * (1.0 - comp), dim=0) + torch.sum(exp_eta * comp)
                else:
                    cum_risk = torch.cumsum(torch.exp(eta), dim=0)
                n_ev = torch.sum(ev)
                if float(n_ev.item()) <= 0.0:
                    base = torch.sum(eta * 0.0)
                else:
                    base = -torch.sum(ev * (eta - torch.log(torch.clamp(cum_risk, min=1e-8)))) / n_ev

            if use_aux:
                reg = sum(p.pow(2).mean() for p in model.parameters() if p.requires_grad)
                return base + 0.01 * reg
            return base
        '''
    )


def _render_train_py() -> str:
    return textwrap.dedent(
        '''\
        """Modular L3 fold trainer with nested subject-grouped early stopping and temperature calibration."""
        from __future__ import annotations

        import copy
        import math
        from typing import Any

        import numpy as np
        import torch

        import dataset as hodos_data
        import losses as hodos_losses
        import model as hodos_model


        def _inner_group_split(groups: np.ndarray, y_strat: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
            uniq = np.unique(groups)
            rng = np.random.default_rng(seed + 1337)
            perm = rng.permutation(uniq)
            n_val = max(2, int(round(0.18 * len(perm))))
            if n_val >= len(perm) - 2:
                n_val = max(1, len(perm) // 5)
            val_mask = np.isin(groups, perm[:n_val].tolist())
            # Keep fallback strictly subject-grouped (`uniq[::5]`) so multi-unit subjects never split across inner train/val
            if int(np.sum(val_mask)) < 4 or int(np.sum(~val_mask)) < 8 or len(np.unique(y_strat[~val_mask])) < 2:
                val_groups = uniq[::5] if len(uniq) >= 5 else uniq[:1]
                val_mask = np.isin(groups, val_groups.tolist())
            return np.flatnonzero(~val_mask), np.flatnonzero(val_mask)


        def _fit_breslow(time_arr: np.ndarray, event_arr: np.ndarray, comp_arr: np.ndarray | None, risk: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            order = np.argsort(time_arr, kind="mergesort")
            t_s, e_s = time_arr[order], event_arr[order]
            c_s = comp_arr[order] if comp_arr is not None else np.zeros_like(e_s)
            exp_r = np.exp(np.clip(risk[order], -12.0, 12.0))
            ev_t = np.unique(t_s[e_s == 1])
            if len(ev_t) == 0:
                return np.array([1.0], dtype=np.float64), np.array([0.01], dtype=np.float64)
            cum_h, acc = [], 0.0
            for t0 in ev_t:
                d_k = float(np.sum((t_s == t0) & (e_s == 1)))
                at_risk = (t_s >= t0) | ((c_s == 1) & (t_s < t0))
                acc += d_k / max(float(np.sum(exp_r[at_risk])), 1e-8)
                cum_h.append(acc)
            return ev_t.astype(np.float64), np.asarray(cum_h, dtype=np.float64)


        def train_fold_model(
            *,
            train_bundle: dict[str, Any],
            modalities: list[str],
            endpoint_type: str,
            config: dict[str, Any],
            seed: int,
        ) -> dict[str, Any]:
            torch.manual_seed(seed)
            np.random.seed(seed % (2**32 - 1))
            toggles = dict(config.get("ablation_toggles") or {})
            use_aug = bool(toggles.get("use_aug", True))

            groups = np.asarray(train_bundle["groups"])
            if endpoint_type == "binary":
                y_np = np.asarray(train_bundle["y"], dtype=np.float32)
                t_np, e_np, c_np = None, y_np, None
            else:
                t_np = np.asarray(train_bundle["time"], dtype=np.float32)
                e_np = np.asarray(train_bundle["event"], dtype=np.float32)
                c_np = (
                    np.asarray(train_bundle["competing_event"], dtype=np.float32)
                    if endpoint_type == "competing_risk" and "competing_event" in train_bundle
                    else None
                )
                y_np = e_np

            tr_idx, va_idx = _inner_group_split(groups, e_np.astype(np.int64), seed)
            # Fit preprocessors strictly on inner `tr_idx` ONLY (zero inner-val leakage!) and cache volume_ref once
            tr_sub_bundle = {
                k: (v[tr_idx] if isinstance(v, np.ndarray) else v) for k, v in train_bundle.items()
            }
            preps = hodos_data.fit_preprocessors(tr_sub_bundle, modalities)
            clean_arrays = hodos_data.transform_bundle(train_bundle, modalities, preps, augment=False)
            net = hodos_model.build_model(modalities, preps, config)
            opt = torch.optim.AdamW(
                net.parameters(),
                lr=float(config.get("lr", 3e-3)),
                weight_decay=float(config.get("weight_decay", 4e-2)),
            )
            max_epochs = int(config.get("max_epochs", 40))
            patience = int(config.get("patience", 8))
            batch_size = int(config.get("batch_size", 32))

            def _slice_tensors(arr_map: dict[str, tuple[np.ndarray, np.ndarray | None]], idx: np.ndarray):
                return {
                    m: (
                        torch.from_numpy(arr_map[m][0][idx]),
                        torch.from_numpy(arr_map[m][1][idx]) if arr_map[m][1] is not None else None,
                    )
                    for m in modalities
                }

            va_tensors = _slice_tensors(clean_arrays, va_idx)
            rng = np.random.default_rng(seed + 77)
            best_loss = float("inf")
            best_state = copy.deepcopy(net.state_dict())
            no_imp = 0

            for _ in range(max_epochs):
                net.train()
                # Augment cached in-memory arrays (avoids re-reading volume_ref files from disk every epoch!)
                if use_aug:
                    arr_ep = {
                        m: (
                            clean_arrays[m][0] + rng.normal(0.0, 0.05, size=clean_arrays[m][0].shape).astype(np.float32),
                            clean_arrays[m][1],
                        )
                        for m in modalities
                    }
                else:
                    arr_ep = clean_arrays
                perm = rng.permutation(tr_idx)
                for s in range(0, len(perm), batch_size):
                    bi = perm[s : s + batch_size]
                    if len(bi) < 4:
                        continue
                    opt.zero_grad(set_to_none=True)
                    logits = net(_slice_tensors(arr_ep, bi))
                    loss = hodos_losses.compute_loss(
                        logits=logits,
                        model=net,
                        endpoint_type=endpoint_type,
                        y=torch.from_numpy(y_np[bi]) if endpoint_type == "binary" else None,
                        time_t=torch.from_numpy(t_np[bi]) if t_np is not None else None,
                        event_t=torch.from_numpy(e_np[bi]) if endpoint_type != "binary" else None,
                        comp_t=torch.from_numpy(c_np[bi]) if c_np is not None else None,
                        config=config,
                    )
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                    opt.step()

                net.eval()
                with torch.no_grad():
                    v_logits = net(va_tensors)
                    v_loss = float(
                        hodos_losses.compute_loss(
                            logits=v_logits,
                            model=net,
                            endpoint_type=endpoint_type,
                            y=torch.from_numpy(y_np[va_idx]) if endpoint_type == "binary" else None,
                            time_t=torch.from_numpy(t_np[va_idx]) if t_np is not None else None,
                            event_t=torch.from_numpy(e_np[va_idx]) if endpoint_type != "binary" else None,
                            comp_t=torch.from_numpy(c_np[va_idx]) if c_np is not None else None,
                            config=config,
                        ).item()
                    )
                if math.isfinite(v_loss) and v_loss < best_loss - 1e-4:
                    best_loss = v_loss
                    best_state = copy.deepcopy(net.state_dict())
                    no_imp = 0
                else:
                    no_imp += 1
                    if no_imp >= patience:
                        break

            net.load_state_dict(best_state)
            net.eval()

            temp = 1.0
            with torch.no_grad():
                va_logits = net(va_tensors).numpy().astype(np.float64)
                if endpoint_type == "binary" and len(np.unique(y_np[va_idx])) == 2:
                    yv = y_np[va_idx].astype(np.float64)
                    best_nll = float("inf")
                    for ct in (0.6, 0.8, 1.0, 1.25, 1.5, 2.0):
                        pc = np.clip(1.0 / (1.0 + np.exp(-np.clip(va_logits / ct, -15.0, 15.0))), 1e-6, 1.0 - 1e-6)
                        nll = float(-np.mean(yv * np.log(pc) + (1.0 - yv) * np.log(1.0 - pc)))
                        if nll < best_nll:
                            best_nll = nll
                            temp = ct

                bt, bh = None, None
                if endpoint_type != "binary" and t_np is not None:
                    full_t = _slice_tensors(clean_arrays, np.arange(len(groups), dtype=np.int64))
                    tr_risk = net(full_t).numpy().astype(np.float64)
                    bt, bh = _fit_breslow(
                        t_np.astype(np.float64),
                        e_np.astype(np.float64),
                        c_np.astype(np.float64) if c_np is not None else None,
                        tr_risk,
                    )

            return {
                "net": net,
                "preps": preps,
                "temp": float(temp),
                "baseline_times": bt,
                "baseline_cumhaz": bh,
                "trainable_parameter_count": int(sum(p.numel() for p in net.parameters() if p.requires_grad)),
            }


        def _logits(model: dict[str, Any], valid_bundle: dict[str, Any], modalities: list[str]) -> np.ndarray:
            arrs = hodos_data.transform_bundle(valid_bundle, modalities, model["preps"], augment=False)
            tensors = {
                m: (
                    torch.from_numpy(arrs[m][0]),
                    torch.from_numpy(arrs[m][1]) if arrs[m][1] is not None else None,
                )
                for m in modalities
            }
            model["net"].eval()
            with torch.no_grad():
                return model["net"](tensors).numpy().astype(np.float64)


        def predict_proba(model: dict[str, Any], valid_bundle: dict[str, Any], modalities: list[str]) -> np.ndarray:
            z = np.clip(_logits(model, valid_bundle, modalities) / max(float(model["temp"]), 1e-4), -15.0, 15.0)
            return 1.0 / (1.0 + np.exp(-z))


        def predict_risk(model: dict[str, Any], valid_bundle: dict[str, Any], modalities: list[str]) -> np.ndarray:
            return _logits(model, valid_bundle, modalities)


        def predict_cif_at(model: dict[str, Any], valid_bundle: dict[str, Any], modalities: list[str], horizons: list[float]) -> np.ndarray:
            risk = np.clip(predict_risk(model, valid_bundle, modalities), -12.0, 12.0)
            bt, bh = model["baseline_times"], model["baseline_cumhaz"]
            exp_r = np.exp(risk)
            cols = []
            for h in horizons:
                idx = int(np.searchsorted(bt, float(h), side="right")) - 1
                h0 = float(bh[idx]) if idx >= 0 else 0.0
                cols.append(np.clip(1.0 - np.exp(-h0 * exp_r), 1e-5, 1.0 - 1e-5))
            return np.column_stack(cols)
        '''
    )


def init_seed_workspace(
    *,
    seed_repo_dir: Path,
    spec: SearchSpec,
    modalities: list[str],
) -> dict[str, Any]:
    """Initialize a clean multi-file git repository as the immutable L3 grinding seed."""
    repo = seed_repo_dir.resolve()
    if (repo / ".git").exists():
        head_sha = _run_git(repo, ["rev-parse", "HEAD"])
        entry_sha = sha256_file(repo / "hodos_entry.py")
        tree_sha, _ = compute_workspace_tree_sha256(repo)
        return {
            "seed_repo": str(repo),
            "head_sha": head_sha,
            "entry_sha256": entry_sha,
            "tree_sha256": tree_sha,
        }

    repo.mkdir(parents=True, exist_ok=True)
    cfg = {
        "study_name": spec.study_name,
        "modalities": list(modalities),
        "endpoint_type": spec.endpoint_type,
        "hidden_dim": 16,
        "dropout": 0.30,
        "weight_decay": 0.04,
        "lr": 0.003,
        "max_epochs": 40,
        "patience": 8,
        "batch_size": 32,
        "ablation_toggles": {
            "use_aug": True,
            "use_attention_pool": True,
            "use_aux_reg": True,
        },
    }
    (repo / "hodos_entry.py").write_text(_render_hodos_entry(modalities, spec.endpoint_type), encoding="utf-8")
    (repo / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    (repo / "dataset.py").write_text(_render_dataset_py(), encoding="utf-8")
    (repo / "model.py").write_text(_render_model_py(), encoding="utf-8")
    (repo / "losses.py").write_text(_render_losses_py(), encoding="utf-8")
    (repo / "train.py").write_text(_render_train_py(), encoding="utf-8")
    (repo / "HYPOTHESIS.md").write_text(
        "# Sprint Hypothesis Card\n\n"
        "- **Mechanism**: Seed baseline multi-file PyTorch architecture\n"
        "- **Target Component**: `model.py` / `losses.py` / `dataset.py`\n"
        "- **Falsifier**: Must beat L1 floor without exceeding `l2_max_train_oof_auroc_gap`\n",
        encoding="utf-8",
    )
    (repo / ".gitignore").write_text("__pycache__/\n*.pyc\n.pytest_cache/\n", encoding="utf-8")

    _run_git(repo, ["init", "-b", "main"])
    _run_git(repo, ["config", "user.name", "Hodos Control Plane"])
    _run_git(repo, ["config", "user.email", "hodos@local"])
    _run_git(repo, ["add", "-A"])
    _run_git(repo, ["commit", "-m", "seed: initialize Hodos L3 multi-file workspace"])

    head_sha = _run_git(repo, ["rev-parse", "HEAD"])
    entry_sha = sha256_file(repo / "hodos_entry.py")
    tree_sha, _ = compute_workspace_tree_sha256(repo)
    return {
        "seed_repo": str(repo),
        "head_sha": head_sha,
        "entry_sha256": entry_sha,
        "tree_sha256": tree_sha,
    }


def create_lane_worktree(seed_repo_dir: Path, lane_dir: Path, lane_id: str) -> Path:
    """Create an isolated git worktree + branch (`hodos/<lane_id>`) for a grinding lane."""
    lane = lane_dir.resolve()
    if lane.exists() and (lane / ".git").exists():
        return lane
    lane.parent.mkdir(parents=True, exist_ok=True)
    branch = f"hodos/{lane_id}"
    # Check if branch already exists
    br_check = subprocess.run(
        ["git", "-C", str(seed_repo_dir.resolve()), "rev-parse", "--verify", branch],
        capture_output=True,
        text=True,
    )
    if br_check.returncode == 0:
        _run_git(seed_repo_dir, ["worktree", "add", str(lane), branch])
    else:
        _run_git(seed_repo_dir, ["worktree", "add", "-b", branch, str(lane), "HEAD"])
    return lane


def commit_lane_snapshot(lane_dir: Path, message: str) -> str:
    """Stage and commit lane modifications cleanly; returns current commit SHA."""
    lane = lane_dir.resolve()
    _run_git(lane, ["add", "-A"])
    status = _run_git(lane, ["status", "--porcelain"])
    if status:
        _run_git(lane, ["commit", "-m", message])
    return _run_git(lane, ["rev-parse", "HEAD"])


def checkout_detached_commit(seed_repo_dir: Path, commit_sha: str, dst_dir: Path) -> Path:
    """Checkout a specific commit into a clean detached worktree for tamper-proof external grading."""
    dst = dst_dir.resolve()
    if dst.exists():
        shutil.rmtree(dst, ignore_errors=True)
    dst.parent.mkdir(parents=True, exist_ok=True)
    _run_git(seed_repo_dir, ["worktree", "add", "--detach", str(dst), commit_sha])
    return dst


def remove_detached_worktree(seed_repo_dir: Path, dst_dir: Path) -> None:
    dst = dst_dir.resolve()
    try:
        _run_git(seed_repo_dir, ["worktree", "remove", "--force", str(dst)])
    except Exception:
        shutil.rmtree(dst, ignore_errors=True)
    try:
        _run_git(seed_repo_dir, ["worktree", "prune"])
    except Exception:
        pass


def verify_immutable_entry(workspace_dir: Path, expected_entry_sha256: str) -> tuple[bool, str]:
    """Fail-closed verification that `hodos_entry.py` is un-tampered and workspace contains zero symlinks."""
    root = workspace_dir.resolve()
    for item in root.rglob("*"):
        if ".git" in item.relative_to(root).parts:
            continue
        if item.is_symlink():
            return False, f"TAMPER_SYMLINK_FORBIDDEN: {item.relative_to(root).as_posix()}"
    entry_path = root / "hodos_entry.py"
    if not entry_path.is_file():
        return False, "TAMPER_ENTRY_MISSING: hodos_entry.py deleted from workspace"
    live_sha = sha256_file(entry_path)
    if live_sha != expected_entry_sha256:
        return (
            False,
            f"TAMPER_IMMUTABLE_ENTRY: hodos_entry.py SHA-256 ({live_sha[:12]}) != sealed seed ({expected_entry_sha256[:12]})",
        )
    return True, "ENTRY_OK"
