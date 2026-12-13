"""Isolated label-blind subprocess runner for evaluating Hodos candidates.

Executes `candidate.py` inside a clean subprocess with scrubbed environment variables.
Validation labels (`y`) are NEVER present in the fold bundle file read by this runner.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np


def _load_candidate_module(candidate_path: Path):
    spec = importlib.util.spec_from_file_location("hodos_candidate_mod", str(candidate_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load candidate module from {candidate_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for req in ("get_spec", "fit", "predict_proba"):
        if not hasattr(mod, req):
            raise RuntimeError(f"candidate.py missing required function `{req}`")
    return mod


def _slice_bundle(bundle: dict[str, np.ndarray], idx: np.ndarray) -> dict[str, np.ndarray]:
    return {k: np.asarray(v)[idx].copy() for k, v in bundle.items()}


def _ablate_modality_zero(bundle: dict[str, np.ndarray], mod: str) -> dict[str, np.ndarray]:
    key = f"X_{mod}"
    out = {k: np.asarray(v).copy() for k, v in bundle.items()}
    if key in out:
        out[key] = np.zeros_like(out[key], dtype=np.float64)
    return out


def _ablate_modality_perm(bundle: dict[str, np.ndarray], mod: str, seed: int) -> dict[str, np.ndarray]:
    key = f"X_{mod}"
    out = {k: np.asarray(v).copy() for k, v in bundle.items()}
    if key in out and len(out[key]) > 1:
        rng = np.random.default_rng(seed + 997)
        perm = rng.permutation(len(out[key]))
        # Ensure permutation actually moves rows even for small n
        if np.array_equal(perm, np.arange(len(out[key]))):
            perm = np.roll(perm, 1)
        out[key] = out[key][perm].copy()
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


def main() -> int:
    if len(sys.argv) != 6:
        sys.stderr.write("Usage: runner.py <candidate.py> <fold_bundle.npz> <output.json> <seed> <run_probes:0|1>\n")
        return 2

    candidate_path = Path(sys.argv[1]).resolve()
    bundle_path = Path(sys.argv[2]).resolve()
    output_path = Path(sys.argv[3]).resolve()
    seed = int(sys.argv[4])
    run_probes = sys.argv[5] == "1"

    mod = _load_candidate_module(candidate_path)
    cand_spec = dict(mod.get_spec())
    declared_mods = [str(m) for m in cand_spec.get("modalities", [])]
    if not declared_mods:
        raise RuntimeError("get_spec() must declare non-empty `modalities` list")

    with np.load(bundle_path, allow_pickle=False) as loaded:
        train_bundle: dict[str, np.ndarray] = {}
        valid_bundle: dict[str, np.ndarray] = {}
        for k in loaded.files:
            if k.startswith("train_"):
                train_bundle[k[len("train_") :]] = np.asarray(loaded[k])
            elif k.startswith("valid_"):
                valid_bundle[k[len("valid_") :]] = np.asarray(loaded[k])

    if "y" not in train_bundle:
        raise RuntimeError("train_bundle missing `y`")
    if "y" in valid_bundle:
        raise RuntimeError("SECURITY VIOLATION: validation labels leaked into valid_bundle")

    # Infer valid sample count from first modality matrix
    first_x_key = f"X_{declared_mods[0]}"
    if first_x_key not in valid_bundle:
        raise RuntimeError(f"Declared modality `{declared_mods[0]}` absent from valid_bundle")
    n_valid = int(valid_bundle[first_x_key].shape[0])

    t0 = time.perf_counter()
    fitted = mod.fit(train_bundle, seed)
    p_full = _validate_probs(mod.predict_proba(fitted, valid_bundle), n_valid, "predict_proba(full)")
    elapsed = time.perf_counter() - t0

    # Dynamic trainable parameter count if attached to fitted object or spec
    trainable_params = int(
        getattr(fitted, "trainable_parameter_count", None)
        or (fitted.get("trainable_parameter_count") if isinstance(fitted, dict) else None)
        or cand_spec.get("trainable_parameter_count", -1)
    )
    if trainable_params <= 0:
        raise RuntimeError("Candidate must report positive `trainable_parameter_count` via fitted object or get_spec()")

    payload: dict[str, Any] = {
        "spec": cand_spec,
        "trainable_parameter_count": trainable_params,
        "probs": p_full.tolist(),
        "elapsed_seconds": round(elapsed, 4),
    }

    if run_probes:
        # Probe 1: Deterministic replay (fit + predict twice with identical seed)
        fitted_replay = mod.fit(train_bundle, seed)
        p_replay = _validate_probs(mod.predict_proba(fitted_replay, valid_bundle), n_valid, "predict_proba(replay)")
        payload["deterministic_replay_pass"] = bool(np.allclose(p_full, p_replay, rtol=0.0, atol=1e-12))

        # Probe 2: Validation batch invariance (single-sample inference vs full-batch inference)
        probe_n = min(8, n_valid)
        probe_idx = np.linspace(0, n_valid - 1, probe_n, dtype=np.int64)
        single_preds = []
        for idx in probe_idx:
            sb = _slice_bundle(valid_bundle, np.asarray([idx], dtype=np.int64))
            sp = _validate_probs(mod.predict_proba(fitted, sb), 1, "predict_proba(single)")
            single_preds.append(float(sp[0]))
        batch_max_diff = float(np.max(np.abs(p_full[probe_idx] - np.asarray(single_preds, dtype=np.float64))))
        payload["batch_invariance_max_diff"] = batch_max_diff
        payload["batch_invariance_pass"] = bool(batch_max_diff <= 1e-9)

        # Probe 3: Functional modality-use ablation for EVERY declared modality
        mod_deltas: dict[str, float] = {}
        p_std = max(float(np.std(p_full)), 1e-6)
        for m in declared_mods:
            p_zero = _validate_probs(
                mod.predict_proba(fitted, _ablate_modality_zero(valid_bundle, m)),
                n_valid,
                f"predict_proba(zero:{m})",
            )
            p_perm = _validate_probs(
                mod.predict_proba(fitted, _ablate_modality_perm(valid_bundle, m, seed)),
                n_valid,
                f"predict_proba(perm:{m})",
            )
            med_zero = float(np.median(np.abs(p_full - p_zero)))
            med_perm = float(np.median(np.abs(p_full - p_perm)))
            mod_deltas[m] = round(max(med_zero, med_perm) / p_std, 6)
        payload["modality_scaled_deltas"] = mod_deltas

    output_path.write_text(json.dumps(payload), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
