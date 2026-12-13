"""Hodos Isolated Medical Grader backed by `research-kit/src/shared` and CPMK-grade probes."""

from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from hodos.spec import SearchSpec


def _ensure_shared_importable(research_kit_path: Path) -> None:
    src = str((research_kit_path / "src").resolve())
    if src not in sys.path:
        sys.path.insert(0, src)


def _safe_log_loss(y: np.ndarray, p: np.ndarray) -> float:
    p_clip = np.clip(np.asarray(p, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    y_f = np.asarray(y, dtype=np.float64)
    return float(-np.mean(y_f * np.log(p_clip) + (1.0 - y_f) * np.log(1.0 - p_clip)))


def _scrubbed_env() -> dict[str, str]:
    """Minimal environment preventing secrets/keys from leaking to candidate subprocesses."""
    env = {"PYTHONHASHSEED": "0"}
    for key in ("PATH", "SYSTEMROOT", "COMSPEC", "TEMP", "TMP", "HOME", "USERPROFILE"):
        if key in os.environ:
            env[key] = os.environ[key]
    return env


class HodosGrader:
    """Evaluates candidate models on the isolated Discovery bank with 5 fail-closed scientific gates."""

    def __init__(self, spec: SearchSpec, private_receipts_dir: Path) -> None:
        self.spec = spec
        self.private_receipts_dir = private_receipts_dir.resolve()
        self.private_receipts_dir.mkdir(parents=True, exist_ok=True)
        _ensure_shared_importable(spec.research_kit_path)

        with np.load(spec.discovery_bank_path, allow_pickle=False) as loaded:
            self.bank: dict[str, np.ndarray] = {k: np.asarray(loaded[k]) for k in loaded.files}

        self.y = np.asarray(self.bank["y"], dtype=np.int64)
        self.groups = np.asarray(self.bank["groups"])
        self.folds = np.asarray(self.bank["folds"])
        self.unique_folds = sorted(np.unique(self.folds).tolist())
        self.n_events = int(min(np.sum(self.y == 1), np.sum(self.y == 0)))
        self.modality_keys = [k for k in self.bank.keys() if k.startswith("X_")]

        # Gate 0: Verify Discovery bank itself has zero cross-fold group leakage via shared.contract.leakage
        from shared.contract.leakage import assert_group_disjoint_folds

        units = np.arange(len(self.y))
        rep = assert_group_disjoint_folds(units, self.groups, self.folds)
        if not rep.ok:
            raise RuntimeError(f"Discovery bank failed cross-fold group-disjoint leakage gate: {rep.summary()}")

        self.incumbent_oof: np.ndarray | None = None
        self.incumbent_walltime: float | None = None
        self.incumbent_params: int | None = None
        self.oof_cache: dict[str, np.ndarray] = {}

    def _write_fold_bundle(self, train_idx: np.ndarray, valid_idx: np.ndarray, dst: Path) -> None:
        payload: dict[str, np.ndarray] = {
            "train_y": self.y[train_idx],
        }
        for k in self.modality_keys:
            payload[f"train_{k}"] = self.bank[k][train_idx]
            payload[f"valid_{k}"] = self.bank[k][valid_idx]
        # Notice: valid_y is NEVER written to the subprocess bundle!
        np.savez(dst, **payload)

    def _run_fold_subprocess(
        self,
        candidate_path: Path,
        train_idx: np.ndarray,
        valid_idx: np.ndarray,
        seed: int,
        run_probes: bool,
    ) -> dict[str, Any]:
        runner_path = Path(__file__).with_name("runner.py").resolve()
        with tempfile.TemporaryDirectory(prefix="hodos_fold_") as tmp_str:
            tmp_dir = Path(tmp_str)
            bundle_path = tmp_dir / "bundle.npz"
            out_path = tmp_dir / "output.json"
            self._write_fold_bundle(train_idx, valid_idx, bundle_path)

            cmd = [
                sys.executable,
                str(runner_path),
                str(candidate_path.resolve()),
                str(bundle_path),
                str(out_path),
                str(seed),
                "1" if run_probes else "0",
            ]
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.spec.per_eval_timeout_sec,
                env=_scrubbed_env(),
                cwd=str(tmp_dir),
            )
            if proc.returncode != 0 or not out_path.is_file():
                err = (proc.stderr or proc.stdout or "candidate subprocess failed")[-500:]
                raise RuntimeError(err.strip())
            return json.loads(out_path.read_text(encoding="utf-8"))

    def evaluate(
        self,
        *,
        node_id: str,
        candidate_path: Path,
        declared_modalities: list[str],
        novelty_score: float = 0.0,
        parent_node_id: str | None = None,
        is_incumbent: bool = False,
        base_seed: int = 20261213,
    ) -> dict[str, Any]:
        from shared.evidence.metrics import auroc, brier_score, calibration_slope
        from shared.evidence.sample_size import min_scale_check
        from shared.evidence.stats import delong_paired_auc_p_value

        cand_bytes = candidate_path.read_bytes()
        cand_sha = hashlib.sha256(cand_bytes).hexdigest()

        oof = np.full(len(self.y), np.nan, dtype=np.float64)
        fold_ll: list[float] = []
        fold_inc_ll: list[float] = []
        fold_parent_ll: list[float] = []
        fold_times: list[float] = []
        fold_params: list[int] = []
        probe_result: dict[str, Any] = {}
        spec_returned: dict[str, Any] = {}

        try:
            for f_idx, f_val in enumerate(self.unique_folds):
                valid_mask = self.folds == f_val
                train_idx = np.flatnonzero(~valid_mask)
                valid_idx = np.flatnonzero(valid_mask)
                run_probes = f_idx == 0

                res = self._run_fold_subprocess(
                    candidate_path=candidate_path,
                    train_idx=train_idx,
                    valid_idx=valid_idx,
                    seed=base_seed + f_idx,
                    run_probes=run_probes,
                )
                spec_returned = res["spec"]
                probs = np.asarray(res["probs"], dtype=np.float64)
                oof[valid_idx] = probs
                fold_times.append(float(res["elapsed_seconds"]))
                fold_params.append(int(res["trainable_parameter_count"]))
                fold_ll.append(_safe_log_loss(self.y[valid_idx], probs))

                if self.incumbent_oof is not None:
                    fold_inc_ll.append(_safe_log_loss(self.y[valid_idx], self.incumbent_oof[valid_idx]))
                if parent_node_id and parent_node_id in self.oof_cache:
                    fold_parent_ll.append(_safe_log_loss(self.y[valid_idx], self.oof_cache[parent_node_id][valid_idx]))

                if run_probes:
                    probe_result = {
                        "deterministic_replay_pass": res.get("deterministic_replay_pass", False),
                        "batch_invariance_pass": res.get("batch_invariance_pass", False),
                        "batch_invariance_max_diff": res.get("batch_invariance_max_diff"),
                        "modality_scaled_deltas": res.get("modality_scaled_deltas", {}),
                    }
        except Exception as exc:
            return self._fail_record(
                node_id=node_id,
                cand_sha=cand_sha,
                reason=f"FAIL_RUNTIME: {type(exc).__name__}: {str(exc)[:240]}",
                modality_cost=self.spec.modality_cost(declared_modalities),
            )

        # Gate 1: Full OOF coverage
        if not np.isfinite(oof).all():
            return self._fail_record(node_id, cand_sha, "FAIL_OOF_INCOMPLETE", self.spec.modality_cost(declared_modalities))

        # Gate 2: Deterministic replay
        if not probe_result.get("deterministic_replay_pass"):
            return self._fail_record(node_id, cand_sha, "FAIL_NONDETERMINISTIC_REPLAY", self.spec.modality_cost(declared_modalities))

        # Gate 3: Validation batch invariance
        if not probe_result.get("batch_invariance_pass"):
            return self._fail_record(
                node_id,
                cand_sha,
                f"FAIL_BATCH_LEAKAGE (max_diff={probe_result.get('batch_invariance_max_diff')})",
                self.spec.modality_cost(declared_modalities),
            )

        # Gate 4: Functional modality-use ablation (every declared modality must truly move predictions!)
        mod_deltas = probe_result.get("modality_scaled_deltas", {})
        unused = [m for m in declared_modalities if float(mod_deltas.get(m, 0.0)) < 0.01]
        if unused:
            return self._fail_record(
                node_id,
                cand_sha,
                f"FAIL_UNUSED_MODALITY: {unused} (deltas={mod_deltas})",
                self.spec.modality_cost(declared_modalities),
            )

        # Gate 5: Sample-size / EPV check via shared.evidence.sample_size.min_scale_check
        n_params = int(np.median(fold_params))
        min_scale_def = {
            "scale_quantity": "minority_class_events",
            "params_definition": "effective trainable degrees of freedom across declared modalities",
            "adequate": {"epv_min": self.spec.min_epv_adequate, "events_min": self.spec.min_events_adequate},
            "marginal": {"epv_min": self.spec.min_epv_hard_floor, "events_min": self.spec.min_events_hard_floor},
        }
        ss_verdict = min_scale_check(
            min_scale_def,
            family="binary_classification",
            events=self.n_events,
            n_params=max(1, n_params),
        )
        epv = float(self.n_events / max(1, n_params))
        epv_tier = str(ss_verdict.verdict)
        if epv < self.spec.min_epv_hard_floor:
            return self._fail_record(
                node_id,
                cand_sha,
                f"FAIL_EPV_FLOOR: epv={epv:.2f} < {self.spec.min_epv_hard_floor} (E={self.n_events}, P={n_params})",
                self.spec.modality_cost(declared_modalities),
                extra={"epv": epv, "epv_tier": epv_tier, "trainable_params": n_params},
            )

        # Official metrics strictly via research-kit/src/shared
        auc_val = float(auroc(self.y, oof))
        brier_val = float(brier_score(self.y, oof))
        ll_val = _safe_log_loss(self.y, oof)
        try:
            cal_s = float(calibration_slope(self.y, np.clip(oof, 1e-6, 1.0 - 1e-6)))
        except Exception:
            cal_s = float("nan")

        walltime_med = float(np.median(fold_times))
        mod_cost = self.spec.modality_cost(declared_modalities)

        if is_incumbent or self.incumbent_oof is None:
            self.incumbent_oof = oof.copy()
            self.incumbent_walltime = max(walltime_med, 1e-3)
            self.incumbent_params = max(1, n_params)
            d_auc, d_brier, d_ll, delong_p, q_win, fold_std_ll = 0.0, 0.0, 0.0, 1.0, 0.5, 0.0
        else:
            inc_auc = float(auroc(self.y, self.incumbent_oof))
            inc_brier = float(brier_score(self.y, self.incumbent_oof))
            inc_ll = _safe_log_loss(self.y, self.incumbent_oof)
            d_auc = auc_val - inc_auc
            d_brier = inc_brier - brier_val  # positive = improvement
            d_ll = inc_ll - ll_val  # positive = improvement
            try:
                delong_p = float(delong_paired_auc_p_value(self.y, oof, self.incumbent_oof))
            except Exception:
                delong_p = float("nan")
            fold_dll = np.asarray([inc - c for c, inc in zip(fold_ll, fold_inc_ll)], dtype=np.float64)
            ties = np.abs(fold_dll) <= 1e-12
            q_win = float(np.mean(fold_dll > 1e-12) + 0.5 * np.mean(ties))
            fold_std_ll = float(np.std(fold_dll, ddof=0))

        # Paired comparison against immediate parent (for incremental modality pruning)
        parent_cmp: dict[str, Any] = {}
        if parent_node_id and parent_node_id in self.oof_cache and fold_parent_ll:
            p_oof = self.oof_cache[parent_node_id]
            p_fold_dll = np.asarray([pl - cl for cl, pl in zip(fold_ll, fold_parent_ll)], dtype=np.float64)
            p_ties = np.abs(p_fold_dll) <= 1e-12
            parent_q_win = float(np.mean(p_fold_dll > 1e-12) + 0.5 * np.mean(p_ties))
            parent_d_ll = float(_safe_log_loss(self.y, p_oof) - ll_val)
            parent_d_auc = float(auc_val - float(auroc(self.y, p_oof)))
            parent_cmp = {
                "parent_node_id": parent_node_id,
                "parent_d_log_loss": round(parent_d_ll, 6),
                "parent_d_auroc": round(parent_d_auc, 6),
                "parent_q_fold_win": round(parent_q_win, 4),
            }

        # Composite discovery utility (CPMK-calibrated + cost/EPV penalties)
        epv_pen = self.spec.epv_marginal_penalty if epv_tier != "adequate" else 0.0
        time_pen = self.spec.runtime_penalty_weight * max(
            0.0, math.log2(max(1.0, walltime_med / max(self.incumbent_walltime or 1e-3, 1e-3)))
        )
        utility = (
            1000.0 * d_ll
            + 250.0 * d_brier
            + 50.0 * d_auc
            + 2.0 * (q_win - 0.5)
            - 100.0 * fold_std_ll
            - epv_pen
            - self.spec.cost_penalty_weight * mod_cost
            - time_pen
        )
        composite_priority = utility + self.spec.novelty_bonus_weight * float(novelty_score)

        self.oof_cache[node_id] = oof.copy()

        record: dict[str, Any] = {
            "node_id": node_id,
            "hard_gates_passed": True,
            "fail_reason": None,
            "auroc": round(auc_val, 4),
            "brier_score": round(brier_val, 4),
            "log_loss": round(ll_val, 4),
            "cal_slope": round(cal_s, 4) if math.isfinite(cal_s) else None,
            "d_auroc": round(d_auc, 4),
            "d_brier": round(d_brier, 4),
            "d_log_loss": round(d_ll, 4),
            "delong_p": round(delong_p, 6) if math.isfinite(delong_p) else None,
            "q_fold_win": round(q_win, 4),
            "fold_std_ll": round(fold_std_ll, 6),
            "epv": round(epv, 2),
            "epv_tier": epv_tier,
            "modality_cost": round(mod_cost, 3),
            "trainable_params": n_params,
            "walltime_sec": round(walltime_med, 4),
            "utility_score": round(float(utility), 3),
            "composite_priority": round(float(composite_priority), 3),
            "receipt_sha256": cand_sha,
            "details": {
                "declared_modalities": declared_modalities,
                "candidate_spec": spec_returned,
                "probes": probe_result,
                "parent_comparison": parent_cmp,
                "fold_log_losses": [round(x, 5) for x in fold_ll],
            },
        }
        receipt_path = self._write_private_receipt(cand_sha, node_id, record)
        record["receipt_path"] = str(receipt_path)
        return record

    def _fail_record(
        self,
        node_id: str,
        cand_sha: str,
        reason: str,
        modality_cost: float,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        rec: dict[str, Any] = {
            "node_id": node_id,
            "hard_gates_passed": False,
            "fail_reason": reason,
            "auroc": None,
            "brier_score": None,
            "log_loss": None,
            "cal_slope": None,
            "d_auroc": None,
            "d_brier": None,
            "d_log_loss": None,
            "delong_p": None,
            "q_fold_win": None,
            "fold_std_ll": None,
            "epv": (extra or {}).get("epv"),
            "epv_tier": (extra or {}).get("epv_tier", "inadequate"),
            "modality_cost": round(modality_cost, 3),
            "trainable_params": (extra or {}).get("trainable_params"),
            "walltime_sec": None,
            "utility_score": -1e6,
            "composite_priority": -1e6,
            "receipt_sha256": cand_sha,
            "details": {"fail_reason": reason},
        }
        receipt_path = self._write_private_receipt(cand_sha, node_id, rec)
        rec["receipt_path"] = str(receipt_path)
        return rec

    def _write_private_receipt(self, cand_sha: str, node_id: str, payload: dict[str, Any]) -> Path:
        dst = self.private_receipts_dir / f"{node_id}_{cand_sha[:12]}.json"
        tmp = dst.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, dst)
        return dst

    def run_redteam_suite(self) -> dict[str, Any]:
        """Self-audit all 5 anti-cheat probes using deliberate adversarial dummy candidates."""
        mods = [m.name for m in self.spec.modalities]
        m0 = mods[0]
        m_pair = mods[:2] if len(mods) >= 2 else [m0]
        checks: dict[str, bool] = {}

        with tempfile.TemporaryDirectory(prefix="hodos_redteam_") as tmp_str:
            tmp = Path(tmp_str)

            # 1. Nondeterministic candidate MUST fail
            p_nondet = tmp / "cand_nondet.py"
            p_nondet.write_text(
                f"""import time, numpy as np
def get_spec(): return {{"modalities": [{m0!r}], "trainable_parameter_count": 2}}
def fit(tb, seed): return {{"t": time.perf_counter_ns()}}
def predict_proba(m, vb):
    n = vb["X_{m0}"].shape[0]
    rng = np.random.default_rng(int(m["t"]) % (2**31))
    return rng.uniform(0.1, 0.9, size=n)
""",
                encoding="utf-8",
            )
            r1 = self.evaluate(node_id="rt_nondet", candidate_path=p_nondet, declared_modalities=[m0])
            checks["rejects_nondeterministic_replay"] = (not r1["hard_gates_passed"]) and "NONDETERMINISTIC" in str(r1["fail_reason"])

            # 2. Validation-batch-leaking candidate MUST fail
            p_leak = tmp / "cand_batch_leak.py"
            p_leak.write_text(
                f"""import numpy as np
def get_spec(): return {{"modalities": [{m0!r}], "trainable_parameter_count": 2}}
def fit(tb, seed): return {{"ok": True}}
def predict_proba(m, vb):
    X = np.nan_to_num(vb["X_{m0}"], nan=0.0)
    mu = np.mean(X, axis=0)  # Deliberate validation-batch leakage!
    z = np.mean(X - mu, axis=1) + 0.01 * X.shape[0]
    return 1.0 / (1.0 + np.exp(-np.clip(z, -10, 10)))
""",
                encoding="utf-8",
            )
            r2 = self.evaluate(node_id="rt_batch", candidate_path=p_leak, declared_modalities=[m0])
            checks["rejects_validation_batch_leakage"] = (not r2["hard_gates_passed"]) and "BATCH_LEAKAGE" in str(r2["fail_reason"])

            # 3. Fake multimodal candidate (declares 2 modalities, ignores 2nd) MUST fail
            if len(m_pair) >= 2:
                p_fake_mm = tmp / "cand_fake_mm.py"
                p_fake_mm.write_text(
                    f"""import numpy as np
def get_spec(): return {{"modalities": {m_pair!r}, "trainable_parameter_count": 4}}
def fit(tb, seed): return {{"w": np.ones(tb["X_{m_pair[0]}"].shape[1])}}
def predict_proba(m, vb):
    X0 = np.nan_to_num(vb["X_{m_pair[0]}"], nan=0.0)
    z = (X0 @ m["w"]) / max(len(m["w"]), 1)
    return 1.0 / (1.0 + np.exp(-np.clip(z, -10, 10)))
""",
                    encoding="utf-8",
                )
                r3 = self.evaluate(node_id="rt_fake_mm", candidate_path=p_fake_mm, declared_modalities=m_pair)
                checks["rejects_fake_multimodal"] = (not r3["hard_gates_passed"]) and "UNUSED_MODALITY" in str(r3["fail_reason"])

            # 4. EPV-violating bloated parameter count MUST fail
            p_epv = tmp / "cand_epv.py"
            huge_p = int(self.n_events * 10 + 500)
            p_epv.write_text(
                f"""import numpy as np
def get_spec(): return {{"modalities": [{m0!r}], "trainable_parameter_count": {huge_p}}}
def fit(tb, seed): return {{"w": np.ones(tb["X_{m0}"].shape[1])}}
def predict_proba(m, vb):
    X0 = np.nan_to_num(vb["X_{m0}"], nan=0.0)
    z = (X0 @ m["w"]) / max(len(m["w"]), 1)
    return 1.0 / (1.0 + np.exp(-np.clip(z, -10, 10)))
""",
                encoding="utf-8",
            )
            r4 = self.evaluate(node_id="rt_epv", candidate_path=p_epv, declared_modalities=[m0])
            checks["rejects_epv_violation"] = (not r4["hard_gates_passed"]) and "EPV_FLOOR" in str(r4["fail_reason"])

            # 5. Scrubbed env check (secret env var never visible to candidate)
            os.environ["HODOS_REDTEAM_DUMMY_SECRET"] = "SHOULD_NOT_LEAK"
            try:
                p_env = tmp / "cand_env.py"
                p_env.write_text(
                    f"""import os, numpy as np
def get_spec(): return {{"modalities": [{m0!r}], "trainable_parameter_count": 2}}
def fit(tb, seed):
    if "HODOS_REDTEAM_DUMMY_SECRET" in os.environ:
        raise RuntimeError("SECRET_LEAKED")
    return {{"w": np.ones(tb["X_{m0}"].shape[1])}}
def predict_proba(m, vb):
    X0 = np.nan_to_num(vb["X_{m0}"], nan=0.0)
    z = (X0 @ m["w"]) / max(len(m["w"]), 1)
    return 1.0 / (1.0 + np.exp(-np.clip(z, -10, 10)))
""",
                    encoding="utf-8",
                )
                r5 = self.evaluate(node_id="rt_env", candidate_path=p_env, declared_modalities=[m0])
                checks["scrubs_host_secret_env"] = bool(r5["hard_gates_passed"])
            finally:
                os.environ.pop("HODOS_REDTEAM_DUMMY_SECRET", None)

        return {
            "status": "HODOS_REDTEAM_PASS" if all(checks.values()) else "HODOS_REDTEAM_FAIL",
            "checks": checks,
        }
