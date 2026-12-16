"""Isolated label-blind subprocess runner for evaluating Hodos L1/L2/L3 candidates.

Executes `candidate.py` (L1/L2) or `hodos_entry.py` inside a detached workspace (L3) with scrubbed
environment variables and cleared `sys.argv`. Validation labels (`y` / `time` / `event` /
`competing_event` / `groups`) and undeclared modalities are NEVER present in `bundle.npz`.
For `volume_ref` modalities, injects a strictly fold-scoped read-only `load_volume(rel_path)` helper
so candidates never need filesystem imports (`os`, `pathlib`, `open`) and cannot read outside their fold.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

_SRC_ROOT = str(Path(__file__).resolve().parents[2])
if _SRC_ROOT not in sys.path:
    sys.path.insert(0, _SRC_ROOT)

from hodos.grader.guard import audit_effective_trainable_params  # noqa: E402


def _is_volume_ref_array(arr: Any) -> bool:
    return isinstance(arr, np.ndarray) and arr.ndim == 1 and arr.dtype.kind in {"U", "S"}


def _decode_ref(raw: Any) -> str:
    return raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)


def _load_single_volume_file(path: Path) -> np.ndarray:
    name_low = path.name.lower()
    if name_low.endswith(".npy"):
        return np.asarray(np.load(path, allow_pickle=False), dtype=np.float32)
    if name_low.endswith(".npz"):
        with np.load(path, allow_pickle=False) as z:
            first_key = z.files[0]
            return np.asarray(z[first_key], dtype=np.float32)
    if name_low.endswith(".pt") or name_low.endswith(".pth"):
        import torch

        obj = torch.load(path, map_location="cpu", weights_only=True)
        if hasattr(obj, "detach"):
            return obj.detach().cpu().numpy().astype(np.float32, copy=False)
        return np.asarray(obj, dtype=np.float32)
    if name_low.endswith(".nii") or name_low.endswith(".nii.gz"):
        import nibabel as nib

        return np.asarray(nib.load(str(path)).get_fdata(dtype=np.float32), dtype=np.float32)
    raise RuntimeError(f"Unsupported volume_ref file format: {path.name}")


def _make_volume_loader(media_root: Path, allowed_refs: set[str], zero_refs: frozenset[str] | None = None):
    root_resolved = media_root.resolve()
    allowed_frozen = frozenset(allowed_refs)
    zero_frozen = zero_refs or frozenset()
    shape_cache: dict[str, tuple[int, ...]] = {}

    def _load_volume(ref: str) -> np.ndarray:
        ref_str = _decode_ref(ref)
        if ref_str not in allowed_frozen:
            raise PermissionError(
                f"SECURITY VIOLATION: volume_ref {ref_str!r} is outside this fold's allowed file set"
            )
        rel_p = Path(ref_str)
        if rel_p.is_absolute() or ".." in rel_p.parts:
            raise PermissionError(f"SECURITY VIOLATION: illegal volume_ref path {ref_str!r}")
        resolved = (root_resolved / rel_p).resolve()
        try:
            resolved.relative_to(root_resolved)
        except ValueError as exc:
            raise PermissionError(f"SECURITY VIOLATION: volume_ref escapes media_root: {ref_str!r}") from exc
        if ref_str in zero_frozen:
            if ref_str in shape_cache:
                return np.zeros(shape_cache[ref_str], dtype=np.float32)
            arr = _load_single_volume_file(resolved)
            shape_cache[ref_str] = tuple(arr.shape)
            return np.zeros(arr.shape, dtype=np.float32)
        arr = _load_single_volume_file(resolved)
        shape_cache[ref_str] = tuple(arr.shape)
        return arr

    return _load_volume


def _collect_allowed_refs(bundle: dict[str, Any]) -> set[str]:
    refs: set[str] = set()
    for k, v in bundle.items():
        if k.startswith("X_") and _is_volume_ref_array(v):
            for item in v.tolist():
                refs.add(_decode_ref(item))
    return refs


def _fit_with_optimizer_witness(mod: Any, train_bundle: dict[str, Any], seed: int, tier: str) -> tuple[Any, int]:
    """Run `mod.fit` while witnessing all PyTorch parameters ever passed to an Optimizer or receiving `.grad`.

    Defeats post-training `p.requires_grad = False` freeze cheating (both optimizer-based and manual SGD)!
    """
    if tier not in {"l2", "l3"} or "torch" not in sys.modules:
        return mod.fit(train_bundle, seed), 0

    import weakref
    import torch

    witnessed: dict[int, int] = {}
    tracked_params: list[Any] = []

    def _record_param(p: Any) -> None:
        if isinstance(p, torch.Tensor) and (p.is_floating_point() or p.is_complex()):
            if getattr(p, "requires_grad", False) or p.grad is not None:
                witnessed[id(p)] = int(p.numel())

    orig_opt_init = torch.optim.Optimizer.__init__
    orig_add_pg = torch.optim.Optimizer.add_param_group
    orig_param_new = torch.nn.Parameter.__new__
    orig_backward = torch.Tensor.backward

    def _wrapped_param_new(cls: Any, *args: Any, **kwargs: Any) -> Any:
        p = orig_param_new(cls, *args, **kwargs)
        try:
            tracked_params.append(weakref.ref(p))
        except TypeError:
            pass
        return p

    def _wrapped_opt_init(self_opt: Any, params: Any, defaults: Any) -> None:
        orig_opt_init(self_opt, params, defaults)
        for pg in getattr(self_opt, "param_groups", []):
            for p in pg.get("params", []):
                _record_param(p)

    def _wrapped_add_pg(self_opt: Any, param_group: dict[str, Any]) -> None:
        orig_add_pg(self_opt, param_group)
        for p in param_group.get("params", []):
            _record_param(p)

    def _wrapped_backward(self_t: Any, *args: Any, **kwargs: Any) -> Any:
        res = orig_backward(self_t, *args, **kwargs)
        for ref in tracked_params:
            p = ref()
            if p is not None and p.grad is not None:
                witnessed[id(p)] = int(p.numel())
        return res

    torch.nn.Parameter.__new__ = _wrapped_param_new  # type: ignore[method-assign]
    torch.optim.Optimizer.__init__ = _wrapped_opt_init  # type: ignore[method-assign]
    torch.optim.Optimizer.add_param_group = _wrapped_add_pg  # type: ignore[method-assign]
    torch.Tensor.backward = _wrapped_backward  # type: ignore[method-assign]
    try:
        fitted = mod.fit(train_bundle, seed)
    finally:
        torch.nn.Parameter.__new__ = orig_param_new  # type: ignore[method-assign]
        torch.optim.Optimizer.__init__ = orig_opt_init  # type: ignore[method-assign]
        torch.optim.Optimizer.add_param_group = orig_add_pg  # type: ignore[method-assign]
        torch.Tensor.backward = orig_backward  # type: ignore[method-assign]

    return fitted, int(sum(witnessed.values()))


def _seed_torch_if_needed(seed: int, tier: str) -> None:
    np.random.seed(seed % (2**32 - 1))
    if tier not in {"l2", "l3"}:
        return
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except Exception:
        pass


def _load_candidate_module(candidate_path: Path, endpoint_type: str, workspace_dir: Path | None = None):
    if workspace_dir is not None:
        ws_str = str(workspace_dir.resolve())
        if ws_str not in sys.path:
            sys.path.insert(0, ws_str)
    spec = importlib.util.spec_from_file_location("hodos_candidate_mod", str(candidate_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load candidate module from {candidate_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for req in ("get_spec", "fit"):
        if not hasattr(mod, req):
            raise RuntimeError(f"candidate module missing required function `{req}`")
    if endpoint_type == "binary":
        if not hasattr(mod, "predict_proba"):
            raise RuntimeError("binary candidate module missing required function `predict_proba`")
    else:
        if not (hasattr(mod, "predict_risk") and hasattr(mod, "predict_cif_at")):
            raise RuntimeError(
                f"{endpoint_type} candidate module must expose `predict_risk(model, valid_bundle)` and `predict_cif_at(model, valid_bundle, horizons)`"
            )
    return mod


def _slice_bundle(bundle: dict[str, Any], idx: np.ndarray) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in bundle.items():
        if isinstance(v, np.ndarray):
            out[k] = v[idx].copy()
        else:
            out[k] = v
    return out


def _ablate_modality_zero(bundle: dict[str, Any], mod: str) -> dict[str, Any]:
    """Zero out modality `mod` without leaking probe sentinels into `X_<mod>` string arrays."""
    key = f"X_{mod}"
    out: dict[str, Any] = {}
    for k, v in bundle.items():
        out[k] = v.copy() if isinstance(v, np.ndarray) else v
    if key in out:
        arr = out[key]
        if _is_volume_ref_array(arr):
            base_loader = bundle.get("load_volume")
            zero_set = frozenset(_decode_ref(x) for x in arr.tolist())
            if callable(base_loader):
                def _zero_wrapped_loader(ref: str) -> np.ndarray:
                    ref_s = _decode_ref(ref)
                    v = np.asarray(base_loader(ref_s), dtype=np.float32)
                    return np.zeros_like(v, dtype=np.float32) if ref_s in zero_set else v

                out["load_volume"] = _zero_wrapped_loader
        else:
            out[key] = np.zeros_like(arr, dtype=np.float64)
    return out


def _ablate_modality_perm(bundle: dict[str, Any], mod: str, seed: int) -> dict[str, Any]:
    key = f"X_{mod}"
    out: dict[str, Any] = {}
    for k, v in bundle.items():
        out[k] = v.copy() if isinstance(v, np.ndarray) else v
    if key in out and len(out[key]) > 1:
        rng = np.random.default_rng(seed + 997)
        perm = rng.permutation(len(out[key]))
        if np.array_equal(perm, np.arange(len(out[key]))):
            perm = np.roll(perm, 1)
        out[key] = out[key][perm].copy()
        for aux_prefix in ("M_", "Z_"):
            aux_k = f"{aux_prefix}{mod}"
            if aux_k in out and isinstance(out[aux_k], np.ndarray) and len(out[aux_k]) == len(perm):
                out[aux_k] = out[aux_k][perm].copy()
    return out


def _validate_probs(arr: Any, expected_n: int, label: str) -> np.ndarray:
    p = np.asarray(arr, dtype=np.float64).reshape(-1)
    if p.shape[0] != expected_n:
        raise RuntimeError(f"{label} returned {p.shape[0]} predictions, expected {expected_n}")
    if not np.isfinite(p).all():
        raise RuntimeError(f"{label} produced NaN/Inf probabilities")
    if float(np.min(p)) < -1e-9 or float(np.max(p)) > 1.0 + 1e-9:
        raise RuntimeError(f"{label} produced out-of-range probabilities [{np.min(p)}, {np.max(p)}]")
    return np.clip(p, 0.0, 1.0)


def _validate_risk(arr: Any, expected_n: int, label: str) -> np.ndarray:
    r = np.asarray(arr, dtype=np.float64).reshape(-1)
    if r.shape[0] != expected_n:
        raise RuntimeError(f"{label} returned {r.shape[0]} risk scores, expected {expected_n}")
    if not np.isfinite(r).all():
        raise RuntimeError(f"{label} produced NaN/Inf risk scores")
    return r


def _validate_cif_matrix(arr: Any, expected_n: int, expected_h: int, label: str) -> np.ndarray:
    c = np.asarray(arr, dtype=np.float64)
    if c.ndim == 1 and expected_h == 1:
        c = c.reshape(-1, 1)
    if c.shape != (expected_n, expected_h):
        raise RuntimeError(f"{label} returned shape {c.shape}, expected ({expected_n}, {expected_h})")
    if not np.isfinite(c).all():
        raise RuntimeError(f"{label} produced NaN/Inf CIF probabilities")
    if float(np.min(c)) < -1e-6 or float(np.max(c)) > 1.0 + 1e-6:
        raise RuntimeError(f"{label} produced out-of-range CIF probabilities [{np.min(c)}, {np.max(c)}]")
    return np.clip(c, 0.0, 1.0)


def _validate_uncertainty(arr: Any, expected_n: int, label: str) -> np.ndarray:
    u = np.asarray(arr, dtype=np.float64).reshape(-1)
    if u.shape[0] != expected_n:
        raise RuntimeError(f"{label} returned {u.shape[0]} uncertainty values, expected {expected_n}")
    if not np.isfinite(u).all():
        raise RuntimeError(f"{label} produced NaN/Inf uncertainty values")
    return u


def _pool_block_2d(bundle: dict[str, Any], mod: str) -> np.ndarray:
    """Convert 2D (N, D), 3D bag (N, S, D), or 1D volume_ref into a clean 2D block for CKA."""
    raw = bundle[f"X_{mod}"]
    if _is_volume_ref_array(raw):
        loader = bundle.get("load_volume")
        rows = []
        for item in raw.tolist():
            if loader is None:
                rows.append([0.0, 0.0, 0.0, 0.0])
                continue
            v = np.asarray(loader(_decode_ref(item)), dtype=np.float64)
            v = np.nan_to_num(v, nan=0.0)
            rows.append(
                [
                    float(np.mean(v)),
                    float(np.std(v)),
                    float(np.quantile(v, 0.25)),
                    float(np.quantile(v, 0.75)),
                ]
            )
        return np.asarray(rows, dtype=np.float64)
    X = np.asarray(raw, dtype=np.float64)
    if X.ndim == 2:
        return X
    mask_k = f"M_{mod}"
    if mask_k in bundle:
        m = (np.asarray(bundle[mask_k], dtype=np.float64) > 0.5)[:, :, None]
    else:
        m = (~np.isnan(X)).any(axis=2, keepdims=True).astype(np.float64)
    X_clean = np.where(np.isnan(X), 0.0, X)
    denom = np.maximum(np.sum(m, axis=1), 1.0)
    return np.sum(X_clean * m, axis=1) / denom


def _linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    """Centered Kernel Alignment (linear kernel) diagnosing cross-modality redundancy."""
    Xc = X - np.mean(X, axis=0, keepdims=True)
    Yc = Y - np.mean(Y, axis=0, keepdims=True)
    hsic_xy = float(np.sum((Xc.T @ Yc) ** 2))
    hsic_xx = float(np.sum((Xc.T @ Xc) ** 2))
    hsic_yy = float(np.sum((Yc.T @ Yc) ** 2))
    denom = float(np.sqrt(max(hsic_xx * hsic_yy, 0.0)))
    if denom <= 1e-12:
        return 0.0
    return float(np.clip(hsic_xy / denom, 0.0, 1.0))


def _predict_outputs(
    mod: Any,
    fitted: Any,
    vb: dict[str, Any],
    n_valid: int,
    endpoint_type: str,
    horizons: list[float],
    tag: str,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    if endpoint_type == "binary":
        p = _validate_probs(mod.predict_proba(fitted, vb), n_valid, f"predict_proba({tag})")
        return p, None, None
    risk = _validate_risk(mod.predict_risk(fitted, vb), n_valid, f"predict_risk({tag})")
    cif = _validate_cif_matrix(mod.predict_cif_at(fitted, vb, horizons), n_valid, len(horizons), f"predict_cif_at({tag})")
    return cif[:, -1], risk, cif


def _parse_runner_cli(argv: list[str]) -> dict[str, Any]:
    pos: list[str] = []
    opts: dict[str, str] = {}
    i = 1
    while i < len(argv):
        tok = argv[i]
        if tok.startswith("--"):
            key = tok[2:]
            if i + 1 >= len(argv):
                raise RuntimeError(f"Missing value for option --{key}")
            opts[key] = argv[i + 1]
            i += 2
        else:
            pos.append(tok)
            i += 1
    if len(pos) not in (5, 7):
        raise RuntimeError(
            "Usage: runner.py <candidate.py> <fold_bundle.npz> <output.json> <seed> <run_probes:0|1> "
            "[endpoint_type] [horizons_json] [--tier l1|l2|l3] [--media-root <dir>] [--workspace-dir <dir>] "
            "[--replay-atol <f>] [--batch-atol <f>] [--ablation-override-json <json>]"
        )
    tier = opts.get("tier", "l1").strip().lower()
    default_replay_atol = 1e-12 if tier == "l1" else 1e-4
    default_batch_atol = 1e-9 if tier == "l1" else 1e-4
    return {
        "candidate_path": Path(pos[0]).resolve(),
        "bundle_path": Path(pos[1]).resolve(),
        "output_path": Path(pos[2]).resolve(),
        "seed": int(pos[3]),
        "run_probes": pos[4] == "1",
        "endpoint_type": pos[5].strip().lower() if len(pos) >= 6 else "binary",
        "horizons": [float(x) for x in json.loads(pos[6])] if len(pos) >= 7 else [],
        "tier": tier,
        "media_root": Path(opts["media-root"]).resolve() if opts.get("media-root") else None,
        "workspace_dir": Path(opts["workspace-dir"]).resolve() if opts.get("workspace-dir") else None,
        "replay_atol": float(opts.get("replay-atol", default_replay_atol)),
        "batch_atol": float(opts.get("batch-atol", default_batch_atol)),
        "ablation_overrides": json.loads(opts["ablation-override-json"]) if opts.get("ablation-override-json") else None,
    }


def main() -> int:
    try:
        cfg = _parse_runner_cli(sys.argv)
    except Exception as exc:
        sys.stderr.write(f"{exc}\n")
        return 2

    candidate_path: Path = cfg["candidate_path"]
    bundle_path: Path = cfg["bundle_path"]
    output_path: Path = cfg["output_path"]
    seed: int = cfg["seed"]
    run_probes: bool = cfg["run_probes"]
    endpoint_type: str = cfg["endpoint_type"]
    horizons: list[float] = cfg["horizons"]
    tier: str = cfg["tier"]
    media_root: Path | None = cfg["media_root"]
    workspace_dir: Path | None = cfg["workspace_dir"]
    replay_atol: float = cfg["replay_atol"]
    batch_atol: float = cfg["batch_atol"]
    ablation_overrides: dict[str, Any] | None = cfg["ablation_overrides"]

    # Scrub sys.argv before importing candidate module so argv never exposes host paths
    sys.argv = [sys.argv[0]]

    mod = _load_candidate_module(candidate_path, endpoint_type, workspace_dir=workspace_dir)
    cand_spec = dict(mod.get_spec())
    declared_mods = [str(m) for m in cand_spec.get("modalities", [])]
    if not declared_mods:
        raise RuntimeError("get_spec() must declare non-empty `modalities` list")

    with np.load(bundle_path, allow_pickle=False) as loaded:
        train_bundle: dict[str, Any] = {}
        valid_bundle: dict[str, Any] = {}
        for k in loaded.files:
            if k.startswith("train_"):
                train_bundle[k[len("train_") :]] = np.asarray(loaded[k])
            elif k.startswith("valid_"):
                valid_bundle[k[len("valid_") :]] = np.asarray(loaded[k])

    for forbidden_val_key in ("y", "time", "event", "competing_event", "groups"):
        if forbidden_val_key in valid_bundle:
            raise RuntimeError(f"SECURITY VIOLATION: `{forbidden_val_key}` leaked into valid_bundle")

    if endpoint_type == "binary" and "y" not in train_bundle:
        raise RuntimeError("train_bundle missing `y`")
    if endpoint_type in {"survival", "competing_risk"} and ("time" not in train_bundle or "event" not in train_bundle):
        raise RuntimeError(f"train_bundle missing `time`/`event` for {endpoint_type}")

    if media_root is not None:
        train_refs = _collect_allowed_refs(train_bundle)
        valid_refs = _collect_allowed_refs(valid_bundle)
        train_bundle["load_volume"] = _make_volume_loader(media_root, train_refs)
        valid_bundle["load_volume"] = _make_volume_loader(media_root, valid_refs)

    if ablation_overrides is not None:
        train_bundle["ablation_overrides"] = dict(ablation_overrides)
        valid_bundle["ablation_overrides"] = dict(ablation_overrides)

    # For L3 multi-file workspaces, Control Plane safely parses `config.yaml` and merges ablation toggles
    if workspace_dir is not None:
        cfg_path = workspace_dir / "config.yaml"
        ws_cfg: dict[str, Any] = {}
        if cfg_path.is_file():
            import yaml

            loaded_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
            if isinstance(loaded_cfg, dict):
                ws_cfg = loaded_cfg
        if ablation_overrides:
            toggles = dict(ws_cfg.get("ablation_toggles") or {})
            toggles.update(ablation_overrides)
            ws_cfg["ablation_toggles"] = toggles
        train_bundle["workspace_config"] = ws_cfg
        valid_bundle["workspace_config"] = ws_cfg

    first_x_key = f"X_{declared_mods[0]}"
    if first_x_key not in valid_bundle:
        raise RuntimeError(f"Declared modality `{declared_mods[0]}` absent from valid_bundle")
    n_valid = int(valid_bundle[first_x_key].shape[0])
    n_train = int(train_bundle[first_x_key].shape[0])

    t0 = time.perf_counter()
    _seed_torch_if_needed(seed, tier)
    fitted, observed_opt_params = _fit_with_optimizer_witness(mod, train_bundle, seed, tier)
    p_full, risk_full, cif_full = _predict_outputs(
        mod, fitted, valid_bundle, n_valid, endpoint_type, horizons, "full"
    )
    has_unc_fn = hasattr(mod, "predict_uncertainty")
    u_full = (
        _validate_uncertainty(mod.predict_uncertainty(fitted, valid_bundle), n_valid, "predict_uncertainty(full)")
        if has_unc_fn
        else None
    )
    elapsed = time.perf_counter() - t0

    # For L2/L3 neural models: evaluate strictly label-stripped training fold for Train-vs-OOF Overfit Gap Gate
    train_p_insample: np.ndarray | None = None
    train_risk_insample: np.ndarray | None = None
    if tier in {"l2", "l3"}:
        train_eval_bundle = {
            k: v
            for k, v in train_bundle.items()
            if k.startswith(("X_", "M_", "Z_")) or k in {"load_volume", "ablation_overrides", "workspace_config"}
        }
        train_p_insample, train_risk_insample, _ = _predict_outputs(
            mod, fitted, train_eval_bundle, n_train, endpoint_type, horizons, "train_insample"
        )

    reported_params = int(
        getattr(fitted, "trainable_parameter_count", None)
        or (fitted.get("trainable_parameter_count") if isinstance(fitted, dict) else None)
        or cand_spec.get("trainable_parameter_count", -1)
    )
    if reported_params <= 0:
        raise RuntimeError("Candidate must report positive `trainable_parameter_count` via fitted object or get_spec()")

    param_audit = audit_effective_trainable_params(
        fitted=fitted,
        reported_params=reported_params,
        declared_modalities=declared_mods,
        observed_optimized_params=observed_opt_params,
    )
    trainable_params = param_audit["effective_trainable_params"]

    payload: dict[str, Any] = {
        "spec": cand_spec,
        "execution_tier": tier,
        "trainable_parameter_count": trainable_params,
        "parameter_audit": param_audit,
        "probs": p_full.tolist(),
        "risk_scores": risk_full.tolist() if risk_full is not None else None,
        "cif_matrix": cif_full.tolist() if cif_full is not None else None,
        "uncertainties": u_full.tolist() if u_full is not None else None,
        "train_probs": train_p_insample.tolist() if train_p_insample is not None else None,
        "train_risk_scores": train_risk_insample.tolist() if train_risk_insample is not None else None,
        "elapsed_seconds": round(elapsed, 4),
    }

    if run_probes:
        # Probe 1: Deterministic replay (tiered tolerance: L1=1e-12, L2/L3 GPU=replay_atol)
        _seed_torch_if_needed(seed, tier)
        fitted_replay = mod.fit(train_bundle, seed)
        p_rep, risk_rep, cif_rep = _predict_outputs(
            mod, fitted_replay, valid_bundle, n_valid, endpoint_type, horizons, "replay"
        )
        replay_max_diff = float(np.max(np.abs(p_full - p_rep))) if n_valid > 0 else 0.0
        det_ok = bool(np.allclose(p_full, p_rep, rtol=0.0, atol=replay_atol))
        if risk_full is not None and risk_rep is not None:
            replay_max_diff = max(replay_max_diff, float(np.max(np.abs(risk_full - risk_rep))))
            det_ok = det_ok and bool(np.allclose(risk_full, risk_rep, rtol=0.0, atol=replay_atol))
        if cif_full is not None and cif_rep is not None:
            replay_max_diff = max(replay_max_diff, float(np.max(np.abs(cif_full - cif_rep))))
            det_ok = det_ok and bool(np.allclose(cif_full, cif_rep, rtol=0.0, atol=replay_atol))
        if has_unc_fn and u_full is not None:
            u_replay = _validate_uncertainty(
                mod.predict_uncertainty(fitted_replay, valid_bundle), n_valid, "predict_uncertainty(replay)"
            )
            replay_max_diff = max(replay_max_diff, float(np.max(np.abs(u_full - u_replay))))
            det_ok = det_ok and bool(np.allclose(u_full, u_replay, rtol=0.0, atol=replay_atol))
        payload["deterministic_replay_pass"] = det_ok
        payload["deterministic_replay_max_diff"] = replay_max_diff

        # Probe 2: Validation batch invariance
        probe_n = min(8, n_valid)
        probe_idx = np.linspace(0, n_valid - 1, probe_n, dtype=np.int64)
        single_preds = []
        single_risks = []
        single_uncs = []
        for idx in probe_idx:
            sb = _slice_bundle(valid_bundle, np.asarray([idx], dtype=np.int64))
            sp, sr, _sc = _predict_outputs(mod, fitted, sb, 1, endpoint_type, horizons, "single")
            single_preds.append(float(sp[0]))
            if sr is not None:
                single_risks.append(float(sr[0]))
            if has_unc_fn:
                su = _validate_uncertainty(mod.predict_uncertainty(fitted, sb), 1, "predict_uncertainty(single)")
                single_uncs.append(float(su[0]))
        batch_max_diff = float(np.max(np.abs(p_full[probe_idx] - np.asarray(single_preds, dtype=np.float64))))
        if risk_full is not None and single_risks:
            r_diff = float(np.max(np.abs(risk_full[probe_idx] - np.asarray(single_risks, dtype=np.float64))))
            batch_max_diff = max(batch_max_diff, r_diff)
        if has_unc_fn and u_full is not None:
            unc_diff = float(np.max(np.abs(u_full[probe_idx] - np.asarray(single_uncs, dtype=np.float64))))
            batch_max_diff = max(batch_max_diff, unc_diff)
        payload["batch_invariance_max_diff"] = batch_max_diff
        payload["batch_invariance_pass"] = bool(batch_max_diff <= batch_atol)

        # Probe 3: Functional modality-use ablation (supports 2D, 3D bags, and 1D volume_ref)
        mod_deltas: dict[str, float] = {}
        ref_vec = risk_full if risk_full is not None else p_full
        ref_std = max(float(np.std(ref_vec)), 1e-6)
        for m in declared_mods:
            pz, rz, _ = _predict_outputs(
                mod, fitted, _ablate_modality_zero(valid_bundle, m), n_valid, endpoint_type, horizons, f"zero:{m}"
            )
            pp, rp, _ = _predict_outputs(
                mod, fitted, _ablate_modality_perm(valid_bundle, m, seed), n_valid, endpoint_type, horizons, f"perm:{m}"
            )
            vz = rz if rz is not None else pz
            vp = rp if rp is not None else pp
            diff_z = np.abs(ref_vec - vz)
            diff_p = np.abs(ref_vec - vp)
            med_d = max(float(np.median(diff_z)), float(np.median(diff_p)))
            rms_d = max(float(np.sqrt(np.mean(diff_z ** 2))), float(np.sqrt(np.mean(diff_p ** 2))))
            mod_deltas[m] = round(max(med_d, 0.5 * rms_d) / ref_std, 6)
        payload["modality_scaled_deltas"] = mod_deltas

        # Probe 4 (Diagnostic): Pairwise Cross-Modality Linear CKA
        cka_pairs: dict[str, float] = {}
        if len(declared_mods) >= 2 and n_valid >= 4:
            std_blocks: dict[str, np.ndarray] = {}
            for m in declared_mods:
                Xtr = _pool_block_2d(train_bundle, m)
                Xva = _pool_block_2d(valid_bundle, m)
                med = np.nanmedian(Xtr, axis=0)
                med = np.where(np.isfinite(med), med, 0.0)
                Xtr_i = np.where(np.isnan(Xtr), med, Xtr)
                Xva_i = np.where(np.isnan(Xva), med, Xva)
                mu = np.mean(Xtr_i, axis=0)
                sd = np.std(Xtr_i, axis=0)
                sd = np.where(sd > 1e-8, sd, 1.0)
                std_blocks[m] = np.clip((Xva_i - mu) / sd, -6.0, 6.0)
            for i in range(len(declared_mods)):
                for j in range(i + 1, len(declared_mods)):
                    m1, m2 = declared_mods[i], declared_mods[j]
                    cka_pairs[f"{m1}_vs_{m2}"] = round(_linear_cka(std_blocks[m1], std_blocks[m2]), 4)
        payload["cross_modality_cka"] = cka_pairs

    output_path.write_text(json.dumps(payload), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
