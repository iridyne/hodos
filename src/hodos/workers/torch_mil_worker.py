"""Clean-room zero-LLM PyTorch L2 candidate worker (ABMIL, TransMIL-lite, Siamese-Delta-MIL, Multimodal Cross-Attn).

Implements nnU-Net-inspired data-fingerprint adaptive hyperparameters, automatic device selection
(`cuda > mps > cpu` with deterministic fallback), strict nested subject-grouped inner early stopping,
and full support for 2D tabular, 3D slice-bag `(N, S, D)`, and 1D `volume_ref` lazy-loaded imaging tensors
across `binary`, `survival`, and `competing_risk` endpoints.
"""

from __future__ import annotations

import json
import textwrap
from pathlib import Path
from typing import Any

from hodos.spec import SearchSpec
from hodos.workers.base import BaseWorker, CandidateArtifact, NodeBrief

TORCH_L2_ARCHITECTURES = (
    "torch_abmil",
    "torch_transmil_lite",
    "torch_siamese_delta_mil",
    "torch_multimodal_cross_attn",
)


def compute_nn_fingerprint(
    *,
    n_samples: int,
    n_events: int,
    n_modalities: int,
    architecture: str,
) -> dict[str, Any]:
    """Rule-based data fingerprint (nnU-Net philosophy) scaling capacity & regularization to clinical event count."""
    if n_events < 60:
        hidden_dim, dropout, weight_decay, lr, max_epochs, patience = 12, 0.40, 8e-2, 2.5e-3, 45, 7
    elif n_events < 150:
        hidden_dim, dropout, weight_decay, lr, max_epochs, patience = 16, 0.35, 5e-2, 2.5e-3, 55, 8
    else:
        hidden_dim, dropout, weight_decay, lr, max_epochs, patience = 24, 0.30, 3e-2, 2.0e-3, 65, 9

    if architecture == "torch_transmil_lite":
        hidden_dim = max(16, (hidden_dim // 4) * 4)  # divisible by num_heads=2 or 4
        weight_decay = max(weight_decay, 2e-2)
    return {
        "hidden_dim": int(hidden_dim),
        "dropout": float(dropout),
        "weight_decay": float(weight_decay),
        "lr": float(lr),
        "max_epochs": int(max_epochs),
        "patience": int(patience),
        "batch_size": int(min(64, max(16, n_samples // 6))),
        "n_modalities": int(n_modalities),
    }


def render_torch_l2_candidate(
    *,
    modalities: list[str],
    architecture: str,
    endpoint_type: str,
    temporal_pairs: dict[str, str],
    fingerprint: dict[str, Any],
    device_pref: str = "auto",
) -> str:
    """Render a standalone, AST-guard-compliant PyTorch L2 candidate.py script."""
    arch = architecture if architecture in TORCH_L2_ARCHITECTURES else "torch_abmil"
    ep = endpoint_type.strip().lower()
    active_pairs = {fu: base for fu, base in temporal_pairs.items() if fu in modalities and base in modalities}

    return textwrap.dedent(
        f'''\
        """Hodos L2 PyTorch Candidate ({arch}, endpoint={ep})."""
        from __future__ import annotations

        import copy
        import math
        from typing import Any

        import numpy as np
        import torch
        import torch.nn as nn
        import torch.nn.functional as F

        MODALITIES = {json.dumps(list(modalities))}
        ARCHITECTURE = {arch!r}
        ENDPOINT_TYPE = {ep!r}
        TEMPORAL_PAIRS = {json.dumps(active_pairs)}
        FINGERPRINT = {json.dumps(fingerprint)}
        DEVICE_PREF = {device_pref!r}


        def get_spec() -> dict[str, Any]:
            return {{
                "modalities": list(MODALITIES),
                "architecture": ARCHITECTURE,
                "endpoint_type": ENDPOINT_TYPE,
                "execution_tier": "l2",
                "fingerprint": dict(FINGERPRINT),
                "trainable_parameter_count": 1,  # updated dynamically from fitted PyTorch model
            }}


        def _select_device() -> torch.device:
            pref = str(DEVICE_PREF or "auto").lower()
            if pref == "cpu":
                return torch.device("cpu")
            if pref == "cuda" and torch.cuda.is_available():
                return torch.device("cuda")
            if pref == "mps" and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                return torch.device("mps")
            if torch.cuda.is_available():
                return torch.device("cuda")
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                return torch.device("mps")
            return torch.device("cpu")


        def _is_vol_ref(arr: Any) -> bool:
            return isinstance(arr, np.ndarray) and arr.ndim == 1 and arr.dtype.kind in {{"U", "S"}}


        def _extract_volume_slices(bundle: dict[str, Any], mod: str) -> tuple[np.ndarray, np.ndarray]:
            """Convert lazy-loaded 2D/3D/4D volumes via `bundle['load_volume']` into fixed compact slice-bag `(N, S, D)`."""
            refs = bundle[f"X_{{mod}}"]
            loader = bundle.get("load_volume")
            if loader is None:
                raise RuntimeError("volume_ref modality requires `bundle['load_volume']`")
            bags: list[np.ndarray] = []
            masks: list[np.ndarray] = []
            for raw in refs.tolist():
                ref = raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
                vol = np.asarray(loader(ref), dtype=np.float32)
                vol = np.nan_to_num(vol, nan=0.0, posinf=0.0, neginf=0.0)
                if vol.ndim == 1:
                    vol = np.tile(vol[None, :], (8, 1))
                elif vol.ndim == 2:
                    s_pool = min(8, vol.shape[0])
                    chunks = np.array_split(vol, s_pool, axis=0)
                    feats = [
                        np.array([float(c.mean()), float(c.std()), float(np.quantile(c, 0.25)), float(np.quantile(c, 0.75)), float(np.max(c)), float(np.min(c))], dtype=np.float32)
                        for c in chunks
                    ]
                    vol = np.stack(feats, axis=0)
                else:
                    if vol.ndim >= 4:
                        vol = np.mean(vol, axis=0)
                    s_pool = min(8, vol.shape[0])
                    chunks = np.array_split(vol, s_pool, axis=0)
                    feats = []
                    for c in chunks:
                        flat = c.reshape(-1)
                        h, w = c.shape[-2], c.shape[-1]
                        ch0, ch1 = h // 4, max(h // 4 + 1, 3 * h // 4)
                        cw0, cw1 = w // 4, max(w // 4 + 1, 3 * w // 4)
                        center = c[..., ch0:ch1, cw0:cw1].reshape(-1)
                        feats.append(
                            np.array(
                                [
                                    float(flat.mean()),
                                    float(flat.std()),
                                    float(np.quantile(flat, 0.25)),
                                    float(np.quantile(flat, 0.75)),
                                    float(np.max(flat)),
                                    float(center.mean()),
                                    float(center.std()),
                                    float(center.mean() - flat.mean()),
                                ],
                                dtype=np.float32,
                            )
                        )
                    vol = np.stack(feats, axis=0)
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


        def _fit_mod_prep(bundle: dict[str, Any], mod: str) -> dict[str, Any]:
            raw = bundle[f"X_{{mod}}"]
            if _is_vol_ref(raw):
                X, _m = _extract_volume_slices(bundle, mod)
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
                sd = np.std(clean, axis=0).astype(np.float32)
                sd = np.where(sd > 1e-6, sd, 1.0).astype(np.float32)
                has_z = (not _is_vol_ref(raw)) and (f"Z_{{mod}}" in bundle)
                return {{
                    "kind": "bag",
                    "is_vol_ref": _is_vol_ref(raw),
                    "has_z": bool(has_z),
                    "med": med,
                    "mu": mu,
                    "sd": sd,
                    "in_dim": int(X.shape[-1] + (1 if has_z else 0)),
                }}
            else:
                med = np.nanmedian(X, axis=0)
                med = np.where(np.isfinite(med), med, 0.0).astype(np.float32)
                miss_rate = np.mean(np.isnan(X), axis=0)
                mask_cols = np.flatnonzero(miss_rate >= 0.02).astype(np.int64)
                clean = np.where(np.isnan(X), med, X)
                mu = np.mean(clean, axis=0).astype(np.float32)
                sd = np.std(clean, axis=0).astype(np.float32)
                sd = np.where(sd > 1e-6, sd, 1.0).astype(np.float32)
                return {{
                    "kind": "tabular",
                    "is_vol_ref": False,
                    "med": med,
                    "mu": mu,
                    "sd": sd,
                    "mask_cols": mask_cols,
                    "in_dim": int(X.shape[1] + len(mask_cols)),
                }}


        def _transform_mod(bundle: dict[str, Any], mod: str, prep: dict[str, Any]) -> tuple[np.ndarray, np.ndarray | None]:
            if prep["is_vol_ref"]:
                X, mask = _extract_volume_slices(bundle, mod)
                X = np.where(np.isnan(X), prep["med"], X)
                X = np.clip((X - prep["mu"]) / prep["sd"], -6.0, 6.0).astype(np.float32)
                return X, mask
            X = np.asarray(bundle[f"X_{{mod}}"], dtype=np.float32)
            if prep["kind"] == "bag":
                mask_k = f"M_{{mod}}"
                if mask_k in bundle:
                    mask = (np.asarray(bundle[mask_k], dtype=np.float32) > 0.5).astype(np.float32)
                else:
                    mask = (~np.isnan(X)).any(axis=2).astype(np.float32)
                X = np.where(np.isnan(X), prep["med"], X)
                X = np.clip((X - prep["mu"]) / prep["sd"], -6.0, 6.0).astype(np.float32)
                if prep.get("has_z") and f"Z_{{mod}}" in bundle:
                    z_arr = np.asarray(bundle[f"Z_{{mod}}"], dtype=np.float32)
                    z_arr = np.nan_to_num(z_arr, nan=0.0)[..., None]
                    X = np.concatenate([X, z_arr], axis=2)
                return X, mask
            nan_mask = np.isnan(X)
            X_imp = np.where(nan_mask, prep["med"], X)
            X_std = np.clip((X_imp - prep["mu"]) / prep["sd"], -6.0, 6.0).astype(np.float32)
            mc = prep["mask_cols"]
            if len(mc) > 0:
                X_std = np.concatenate([X_std, nan_mask[:, mc].astype(np.float32)], axis=1)
            return X_std, None


        class GatedAttentionBagEncoder(nn.Module):
            def __init__(self, in_dim: int, hidden_dim: int, dropout: float, use_transformer: bool = False) -> None:
                super().__init__()
                # Omit per-slice LayerNorm before pooling so focal-lesion amplitude contrast across slices is preserved!
                self.proj = nn.Sequential(
                    nn.Linear(in_dim, hidden_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                )
                self.use_transformer = use_transformer
                if use_transformer:
                    n_heads = 2 if (hidden_dim % 2 == 0) else 1
                    self.attn = nn.MultiheadAttention(hidden_dim, num_heads=n_heads, dropout=dropout, batch_first=True)
                    self.norm_tr = nn.LayerNorm(hidden_dim)
                self.att_v = nn.Linear(hidden_dim, hidden_dim)
                self.att_u = nn.Linear(hidden_dim, hidden_dim)
                self.att_w = nn.Linear(hidden_dim, 1)
                self.pool_mix = nn.Linear(hidden_dim * 2, hidden_dim)
                self.out_norm = nn.LayerNorm(hidden_dim)

            def encode_slices(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
                h = self.proj(x)
                if self.use_transformer and h.shape[1] > 1:
                    kpm = (mask <= 0.5) if mask is not None else None
                    if kpm is not None and torch.any(kpm.all(dim=1)):
                        kpm = kpm.clone()
                        bad = kpm.all(dim=1)
                        kpm[bad, 0] = False
                    tr_out, _ = self.attn(h, h, h, key_padding_mask=kpm, need_weights=False)
                    h = self.norm_tr(h + tr_out)
                return h

            def pool_slices(self, h: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
                # Bidirectional magnitude-salience gated attention + signed extremum pooling
                gate = torch.tanh(self.att_v(h)) * torch.sigmoid(self.att_u(h))
                logits = self.att_w(gate).squeeze(-1) + 0.5 * torch.norm(h, dim=-1)
                if mask is not None:
                    safe_mask = mask > 0.5
                    all_zero = ~safe_mask.any(dim=1, keepdim=True)
                    safe_mask = torch.where(all_zero, torch.ones_like(safe_mask), safe_mask)
                    logits = logits.masked_fill(~safe_mask, -1e4)
                    abs_h = torch.abs(h).masked_fill(~safe_mask.unsqueeze(-1), -1.0)
                else:
                    abs_h = torch.abs(h)
                alpha = torch.softmax(logits, dim=1)
                att_pool = torch.sum(h * alpha.unsqueeze(-1), dim=1)
                ext_idx = torch.argmax(abs_h, dim=1, keepdim=True)
                signed_ext = torch.gather(h, 1, ext_idx).squeeze(1)
                return self.out_norm(self.pool_mix(torch.cat([att_pool, signed_ext], dim=1)))

            def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
                return self.pool_slices(self.encode_slices(x, mask), mask)


        class TabularEncoder(nn.Module):
            def __init__(self, in_dim: int, hidden_dim: int, dropout: float) -> None:
                super().__init__()
                self.net = nn.Sequential(
                    nn.Linear(in_dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                )

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.net(x)


        class HodosMultimodalTorchNet(nn.Module):
            def __init__(self, mod_specs: dict[str, dict[str, Any]], arch: str, hidden_dim: int, dropout: float) -> None:
                super().__init__()
                self.mod_names = list(MODALITIES)
                self.arch = arch
                self.hidden_dim = hidden_dim
                self.encoders = nn.ModuleDict()
                self.paired_followup: dict[str, str] = {{}}

                # Register shared Siamese encoders for longitudinal pairs
                for fu, base in TEMPORAL_PAIRS.items():
                    if fu in mod_specs and base in mod_specs and mod_specs[fu]["kind"] == mod_specs[base]["kind"] and mod_specs[fu]["in_dim"] == mod_specs[base]["in_dim"]:
                        self.paired_followup[fu] = base

                for m in self.mod_names:
                    if m in self.paired_followup:
                        continue
                    ms = mod_specs[m]
                    if ms["kind"] == "bag":
                        self.encoders[m] = GatedAttentionBagEncoder(
                            ms["in_dim"], hidden_dim, dropout, use_transformer=(arch == "torch_transmil_lite")
                        )
                    else:
                        self.encoders[m] = TabularEncoder(ms["in_dim"], hidden_dim, dropout)

                n_tokens = len(self.mod_names) + len(self.paired_followup)
                self.mod_gates = nn.Parameter(torch.ones(n_tokens, dtype=torch.float32))
                if arch == "torch_multimodal_cross_attn" and n_tokens >= 2:
                    self.cross_attn = nn.MultiheadAttention(hidden_dim, num_heads=2 if hidden_dim % 2 == 0 else 1, dropout=dropout, batch_first=True)
                    self.cross_norm = nn.LayerNorm(hidden_dim)
                else:
                    self.cross_attn = None
                    self.cross_norm = None

                self.head = nn.Sequential(
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim * n_tokens, 1),
                )

            def forward(self, mod_tensors: dict[str, tuple[torch.Tensor, torch.Tensor | None]]) -> torch.Tensor:
                reps: dict[str, torch.Tensor] = {{}}
                slice_reps: dict[str, tuple[torch.Tensor, torch.Tensor | None]] = {{}}
                tokens: list[torch.Tensor] = []
                for m in self.mod_names:
                    x, mask = mod_tensors[m]
                    enc_key = self.paired_followup.get(m, m)
                    enc = self.encoders[enc_key]
                    if isinstance(enc, GatedAttentionBagEncoder):
                        h_s = enc.encode_slices(x, mask)
                        slice_reps[m] = (h_s, mask)
                        r = enc.pool_slices(h_s, mask)
                    else:
                        r = enc(x)
                    reps[m] = r
                    tokens.append(r)

                for fu, base in self.paired_followup.items():
                    enc = self.encoders[base]
                    if (
                        isinstance(enc, GatedAttentionBagEncoder)
                        and fu in slice_reps
                        and base in slice_reps
                        and slice_reps[fu][0].shape == slice_reps[base][0].shape
                    ):
                        # True slice-level Siamese subtraction cancels static anatomy before MIL pooling!
                        h_diff = slice_reps[fu][0] - slice_reps[base][0]
                        m_fu = slice_reps[fu][1]
                        m_base = slice_reps[base][1]
                        m_pair = (m_fu * m_base) if (m_fu is not None and m_base is not None) else (m_fu if m_fu is not None else m_base)
                        delta = enc.pool_slices(h_diff, m_pair)
                    else:
                        delta = reps[fu] - reps[base]
                    tokens.append(delta)

                stacked = torch.stack(tokens, dim=1)  # (B, T, H)
                gates = torch.sigmoid(self.mod_gates).view(1, -1, 1)
                stacked = stacked * gates
                if self.cross_attn is not None and self.cross_norm is not None:
                    ca, _ = self.cross_attn(stacked, stacked, stacked, need_weights=False)
                    stacked = self.cross_norm(stacked + ca)
                flat = stacked.reshape(stacked.shape[0], -1)
                return self.head(flat).squeeze(-1)


        def _group_inner_split(groups: np.ndarray, y_strat: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
            uniq_g = np.unique(groups)
            rng = np.random.default_rng(seed + 1337)
            perm_g = rng.permutation(uniq_g)
            n_val_g = max(2, int(round(0.18 * len(perm_g))))
            if n_val_g >= len(perm_g) - 2:
                n_val_g = max(1, len(perm_g) // 5)
            val_set = set(perm_g[:n_val_g].tolist())
            val_mask = np.isin(groups, list(val_set))
            # Keep fallback strictly subject-grouped so multi-unit subjects never leak across inner train/val
            if int(np.sum(val_mask)) < 4 or int(np.sum(~val_mask)) < 8 or len(np.unique(y_strat[~val_mask])) < 2:
                val_g = uniq_g[::5] if len(uniq_g) >= 5 else uniq_g[:1]
                val_mask = np.isin(groups, val_g.tolist())
            return np.flatnonzero(~val_mask), np.flatnonzero(val_mask)


        def _cox_loss(logits: torch.Tensor, time_t: torch.Tensor, event_t: torch.Tensor, comp_t: torch.Tensor | None) -> torch.Tensor:
            # Negative partial log-likelihood (Fine-Gray subdistribution risk set if comp_t provided)
            order = torch.argsort(time_t, descending=True)
            eta = torch.clamp(logits[order], -15.0, 15.0)
            ev = event_t[order]
            if comp_t is not None:
                # Competing events remain in risk set with IPCW weight approximated by 1.0 inside minibatch
                comp = comp_t[order]
                # Put competing events at end of descending risk set so they stay at risk for all earlier primary events
                exp_eta = torch.exp(eta)
                comp_sum = torch.sum(exp_eta * comp)
                cum_risk = torch.cumsum(exp_eta * (1.0 - comp), dim=0) + comp_sum
            else:
                cum_risk = torch.cumsum(torch.exp(eta), dim=0)
            log_risk = torch.log(torch.clamp(cum_risk, min=1e-8))
            n_ev = torch.sum(ev)
            if float(n_ev.item()) <= 0.0:
                return torch.sum(eta * 0.0)
            return -torch.sum(ev * (eta - log_risk)) / n_ev


        def _fit_breslow(time_arr: np.ndarray, event_arr: np.ndarray, comp_arr: np.ndarray | None, risk_scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            order = np.argsort(time_arr, kind="mergesort")
            t_s = time_arr[order]
            e_s = event_arr[order]
            c_s = comp_arr[order] if comp_arr is not None else np.zeros_like(e_s)
            exp_r = np.exp(np.clip(risk_scores[order], -12.0, 12.0))
            ev_times = np.unique(t_s[e_s == 1])
            if len(ev_times) == 0:
                return np.array([1.0], dtype=np.float64), np.array([0.01], dtype=np.float64)
            cum_h = []
            acc = 0.0
            for t0 in ev_times:
                d_k = float(np.sum((t_s == t0) & (e_s == 1)))
                at_risk = (t_s >= t0) | ((c_s == 1) & (t_s < t0))
                denom = max(float(np.sum(exp_r[at_risk])), 1e-8)
                acc += d_k / denom
                cum_h.append(acc)
            return ev_times.astype(np.float64), np.asarray(cum_h, dtype=np.float64)


        def fit(train_bundle: dict[str, Any], seed: int) -> dict[str, Any]:
            torch.manual_seed(seed)
            np.random.seed(seed % (2**32 - 1))
            device = _select_device()

            groups = np.asarray(train_bundle["groups"])
            if ENDPOINT_TYPE == "binary":
                y_np = np.asarray(train_bundle["y"], dtype=np.float32)
                t_np = None
                e_np = y_np
                c_np = None
            else:
                t_np = np.asarray(train_bundle["time"], dtype=np.float32)
                e_np = np.asarray(train_bundle["event"], dtype=np.float32)
                c_np = (
                    np.asarray(train_bundle["competing_event"], dtype=np.float32)
                    if ENDPOINT_TYPE == "competing_risk" and "competing_event" in train_bundle
                    else None
                )
                y_np = e_np

            tr_idx, va_idx = _group_inner_split(groups, e_np.astype(np.int64), seed)
            tr_sub_bundle = {{
                k: (v[tr_idx] if isinstance(v, np.ndarray) else v) for k, v in train_bundle.items()
            }}
            preps: dict[str, dict[str, Any]] = {{}}
            arrays: dict[str, tuple[np.ndarray, np.ndarray | None]] = {{}}
            for m in MODALITIES:
                preps[m] = _fit_mod_prep(tr_sub_bundle, m)
                arrays[m] = _transform_mod(train_bundle, m, preps[m])

            net = HodosMultimodalTorchNet(
                preps,
                arch=ARCHITECTURE,
                hidden_dim=int(FINGERPRINT["hidden_dim"]),
                dropout=float(FINGERPRINT["dropout"]),
            ).to(device)

            opt = torch.optim.AdamW(
                net.parameters(),
                lr=float(FINGERPRINT["lr"]),
                weight_decay=float(FINGERPRINT["weight_decay"]),
            )
            max_epochs = int(FINGERPRINT["max_epochs"])
            patience = int(FINGERPRINT["patience"])
            batch_size = int(FINGERPRINT["batch_size"])

            def _make_batch(indices: np.ndarray) -> dict[str, tuple[torch.Tensor, torch.Tensor | None]]:
                out: dict[str, tuple[torch.Tensor, torch.Tensor | None]] = {{}}
                for m in MODALITIES:
                    xm, mm = arrays[m]
                    xt = torch.from_numpy(xm[indices]).to(device)
                    mt = torch.from_numpy(mm[indices]).to(device) if mm is not None else None
                    out[m] = (xt, mt)
                return out

            va_batch = _make_batch(va_idx)
            rng = np.random.default_rng(seed + 42)
            best_loss = float("inf")
            best_state = copy.deepcopy({{k: v.detach().cpu() for k, v in net.state_dict().items()}})
            no_imp = 0

            for _ep in range(max_epochs):
                net.train()
                perm = rng.permutation(tr_idx)
                for start in range(0, len(perm), batch_size):
                    b_idx = perm[start : start + batch_size]
                    if len(b_idx) < 4:
                        continue
                    opt.zero_grad(set_to_none=True)
                    logits = net(_make_batch(b_idx))
                    if ENDPOINT_TYPE == "binary":
                        yb = torch.from_numpy(y_np[b_idx]).to(device)
                        yb_smooth = yb * 0.94 + 0.03
                        loss = F.binary_cross_entropy_with_logits(logits, yb_smooth)
                    else:
                        assert t_np is not None
                        tb = torch.from_numpy(t_np[b_idx]).to(device)
                        eb = torch.from_numpy(e_np[b_idx]).to(device)
                        cb = torch.from_numpy(c_np[b_idx]).to(device) if c_np is not None else None
                        loss = _cox_loss(logits, tb, eb, cb)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                    opt.step()

                net.eval()
                with torch.no_grad():
                    v_logits = net(va_batch)
                    if ENDPOINT_TYPE == "binary":
                        yv = torch.from_numpy(y_np[va_idx]).to(device)
                        v_loss = float(F.binary_cross_entropy_with_logits(v_logits, yv).item())
                    else:
                        assert t_np is not None
                        tv = torch.from_numpy(t_np[va_idx]).to(device)
                        ev = torch.from_numpy(e_np[va_idx]).to(device)
                        cv = torch.from_numpy(c_np[va_idx]).to(device) if c_np is not None else None
                        v_loss = float(_cox_loss(v_logits, tv, ev, cv).item())
                if math.isfinite(v_loss) and v_loss < best_loss - 1e-4:
                    best_loss = v_loss
                    best_state = copy.deepcopy({{k: v.detach().cpu() for k, v in net.state_dict().items()}})
                    no_imp = 0
                else:
                    no_imp += 1
                    if no_imp >= patience:
                        break

            # Restore best inner-val checkpoint on CPU for deterministic inference & cross-device stability
            net_cpu = net.to("cpu")
            net_cpu.load_state_dict(best_state)
            net_cpu.eval()

            # Inner-val temperature scaling for well-calibrated binary risk probabilities
            temp = 1.0
            bias_shift = 0.0
            all_idx = np.arange(len(groups), dtype=np.int64)
            with torch.no_grad():
                va_cpu = {{
                    m: (
                        torch.from_numpy(arrays[m][0][va_idx]),
                        torch.from_numpy(arrays[m][1][va_idx]) if arrays[m][1] is not None else None,
                    )
                    for m in MODALITIES
                }}
                va_logits_np = net_cpu(va_cpu).numpy().astype(np.float64)
                if ENDPOINT_TYPE == "binary" and len(np.unique(y_np[va_idx])) == 2:
                    yv_np = y_np[va_idx].astype(np.float64)
                    # Grid-search 1D temperature T in [0.5, 3.0] to prevent neural overconfidence
                    best_nll = float("inf")
                    for cand_t in (0.6, 0.8, 1.0, 1.25, 1.5, 2.0, 2.5):
                        p_c = 1.0 / (1.0 + np.exp(-np.clip(va_logits_np / cand_t, -15.0, 15.0)))
                        p_c = np.clip(p_c, 1e-6, 1.0 - 1e-6)
                        nll = float(-np.mean(yv_np * np.log(p_c) + (1.0 - yv_np) * np.log(1.0 - p_c)))
                        if nll < best_nll:
                            best_nll = nll
                            temp = cand_t

                baseline_times = None
                baseline_cumhaz = None
                if ENDPOINT_TYPE != "binary":
                    assert t_np is not None
                    full_cpu = {{
                        m: (
                            torch.from_numpy(arrays[m][0][all_idx]),
                            torch.from_numpy(arrays[m][1][all_idx]) if arrays[m][1] is not None else None,
                        )
                        for m in MODALITIES
                    }}
                    tr_risk = net_cpu(full_cpu).numpy().astype(np.float64)
                    baseline_times, baseline_cumhaz = _fit_breslow(
                        t_np.astype(np.float64),
                        e_np.astype(np.float64),
                        c_np.astype(np.float64) if c_np is not None else None,
                        tr_risk,
                    )

            n_trainable = sum(int(p.numel()) for p in net_cpu.parameters() if p.requires_grad)
            return {{
                "net": net_cpu,
                "preps": preps,
                "temp": float(temp),
                "bias_shift": float(bias_shift),
                "baseline_times": baseline_times,
                "baseline_cumhaz": baseline_cumhaz,
                "trainable_parameter_count": int(n_trainable),
                "device_used": str(device),
            }}


        def _forward_logits(model: dict[str, Any], valid_bundle: dict[str, Any]) -> np.ndarray:
            net = model["net"]
            net.eval()
            preps = model["preps"]
            tensors: dict[str, tuple[torch.Tensor, torch.Tensor | None]] = {{}}
            for m in MODALITIES:
                xm, mm = _transform_mod(valid_bundle, m, preps[m])
                tensors[m] = (
                    torch.from_numpy(xm),
                    torch.from_numpy(mm) if mm is not None else None,
                )
            with torch.no_grad():
                logits = net(tensors).numpy().astype(np.float64)
            return logits


        def predict_proba(model: dict[str, Any], valid_bundle: dict[str, Any]) -> np.ndarray:
            logits = _forward_logits(model, valid_bundle)
            scaled = np.clip((logits + float(model["bias_shift"])) / max(float(model["temp"]), 1e-4), -15.0, 15.0)
            return 1.0 / (1.0 + np.exp(-scaled))


        def predict_risk(model: dict[str, Any], valid_bundle: dict[str, Any]) -> np.ndarray:
            return _forward_logits(model, valid_bundle)


        def predict_cif_at(model: dict[str, Any], valid_bundle: dict[str, Any], horizons: list[float]) -> np.ndarray:
            risk = np.clip(predict_risk(model, valid_bundle), -12.0, 12.0)
            bt = model["baseline_times"]
            bh = model["baseline_cumhaz"]
            exp_r = np.exp(risk)
            cols = []
            for h in horizons:
                idx = int(np.searchsorted(bt, float(h), side="right")) - 1
                h0 = float(bh[idx]) if idx >= 0 else 0.0
                cif = 1.0 - np.exp(-h0 * exp_r)
                cols.append(np.clip(cif, 1e-5, 1.0 - 1e-5))
            return np.column_stack(cols)
        '''
    )


class TorchMILWorker(BaseWorker):
    """Zero-LLM PyTorch L2 worker generating clean-room MIL / Siamese / Multimodal neural candidates."""

    name = "torch_mil"

    def __init__(self, spec: SearchSpec, n_samples: int = 200, n_events: int = 80) -> None:
        self.spec = spec
        self.n_samples = n_samples
        self.n_events = n_events

    def propose(self, brief: NodeBrief, out_dir: Path) -> CandidateArtifact:
        out_dir.mkdir(parents=True, exist_ok=True)
        arch = brief.backbone_family if brief.backbone_family in TORCH_L2_ARCHITECTURES else "torch_abmil"
        fp = compute_nn_fingerprint(
            n_samples=self.n_samples,
            n_events=self.n_events,
            n_modalities=len(brief.modalities),
            architecture=arch,
        )
        code = render_torch_l2_candidate(
            modalities=brief.modalities,
            architecture=arch,
            endpoint_type=brief.endpoint_type or self.spec.endpoint_type,
            temporal_pairs=brief.temporal_pairs or self.spec.temporal_pairs(),
            fingerprint=fp,
            device_pref=self.spec.gpu_device,
        )
        cand_path = out_dir / "candidate.py"
        cand_path.write_text(code, encoding="utf-8")
        return CandidateArtifact(
            candidate_path=cand_path,
            source_code=code,
            worker_name=self.name,
            notes=f"Clean-room PyTorch L2 {arch} (hidden={fp['hidden_dim']}, wd={fp['weight_decay']}, device={self.spec.gpu_device})",
        )
