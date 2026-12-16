"""Hodos L3 Deep-Grind Orchestrator (`hodos grind`): multi-file git worktree sprints, MLE-STAR ablation & Ladder feedback.

Epistemic & security invariants:
  1. Single-Writer Control Plane (anti-CORAL #288): `frontier.sqlite`, `private_receipts/`, and `hub_readonly/`
     are exclusively owned and atomically updated by the Control Plane. Agents never receive write access to
     scores, receipts, or `hodos_entry.py`.
  2. Detached-Commit Grading: Every candidate commit is checked out via `git worktree add --detach <sha>`
     and verified for `hodos_entry.py` SHA-256 immutability + full-workspace AST audit before execution.
  3. Zero-Cost Synthetic Preflight (`check_local`): Unlimited synthetic debugging without touching Discovery data.
  4. Strict 1:1 Trial Accounting: Every real Discovery evaluation (including optional `--fast-screen-folds` probes)
     is recorded 1:1 in `frontier.sqlite` and surfaced in `AUDIT_TRAIL.json`.
  5. Anti-Erosion Feedback: Returns Blum-Hardt Ladder quantized tiers, train-vs-OOF gap diagnostics, and
     MLE-STAR component ablation tables instead of 6-decimal validation hill-climbing scores.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import stat
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import yaml

from hodos.grader.grader import HodosGrader, _safe_log_loss, compute_ipcw_horizon_metrics
from hodos.grader.guard import audit_workspace_ast
from hodos.search.ceiling import compute_ceiling_status
from hodos.spec import SearchSpec
from hodos.store import FrontierStore
from hodos.workers.cli_workers import _worker_scrubbed_env
from hodos.workspace.worktree import (
    checkout_detached_commit,
    commit_lane_snapshot,
    compute_workspace_tree_sha256,
    create_lane_worktree,
    init_seed_workspace,
    remove_detached_worktree,
    verify_immutable_entry,
)

DEFAULT_LANES = ("lane_repr", "lane_arch", "lane_obj")

LANE_CHARTERS: dict[str, str] = {
    "lane_repr": "Focus on representation, preprocessing, augmentation, and low-rank adaptation (`dataset.py`, `model.py`, `config.yaml`).",
    "lane_arch": "Focus on MIL pooling, cross-modality interaction, and longitudinal Siamese delta architecture (`model.py`, `config.yaml`).",
    "lane_obj": "Focus on clinical loss functions, calibration, regularization, and site-drift robustness (`losses.py`, `train.py`, `config.yaml`).",
}


class GrindAgent(Protocol):
    name: str

    def step(self, lane_dir: Path, hub_readonly_dir: Path, context: dict[str, Any]) -> str:
        """Edit files in `lane_dir` (NEVER `hodos_entry.py`) for one sprint step; return rationale string."""
        ...

    def repair(self, lane_dir: Path, error_report: str, attempt: int) -> str:
        """Fix a zero-budget `check_local` failure in `lane_dir`; return rationale string."""
        ...


def build_grind_prompt(context: dict[str, Any], hub_readonly_dir: Path) -> str:
    pivot_block = ""
    if context.get("pivot_required"):
        pivot_block = (
            "\n*** STRUCTURAL PIVOT REQUIRED (CORAL/pivot discipline) ***\n"
            "The previous 3-step sprint failed to break the frontier. Do NOT make micro-tweaks to learning rate "
            "or weight decay. Read `lab_notebook.md` (read-only), identify an un-falsified structural mechanism "
            "(representation, pooling, fusion topology, or objective), update `HYPOTHESIS.md`, and implement it.\n"
        )
    fb = context.get("prior_feedback") or {}
    fb_str = json.dumps(fb, indent=2, ensure_ascii=False) if fb else "None (first step of sprint)"
    return (
        f"You are operating in Hodos L3 Grinding Lane `{context['lane_id']}` "
        f"(Sprint {context['sprint_id']}, Step {context['sprint_step']}/{context['sprint_budget']}).\n"
        f"Charter: {context['charter']}\n"
        f"Study: {context['study_name']} | Endpoint: {context['endpoint_type']} | Modalities: {context['modalities']}\n"
        f"Read-only verified Lab Notebook path: {hub_readonly_dir / 'lab_notebook.md'}\n"
        f"Prior diagnostic feedback (Blum-Hardt Ladder quantized — exact OOF decimals withheld):\n{fb_str}\n"
        f"{pivot_block}\n"
        "Editable files in current directory: `config.yaml`, `dataset.py`, `model.py`, `losses.py`, `train.py`, `HYPOTHESIS.md`.\n"
        "IMMUTABLE SECURITY RULES:\n"
        "1. NEVER modify `hodos_entry.py` (SHA-256 tamper check fails closed).\n"
        "2. NEVER import `os`, `sys`, `pathlib`, `subprocess`, `socket`, `requests`, `urllib`, `pickle`, or call `open()`.\n"
        "3. NEVER call `torch.load(...)` without `weights_only=True`.\n"
        "4. Commit to your hypothesis across the 3 sprint steps: Step 1=build baseline, Step 2=fix component ablation bottlenecks, Step 3=refine & settle.\n"
    )


_EDITABLE_LANE_FILES = ("config.yaml", "dataset.py", "model.py", "losses.py", "train.py", "HYPOTHESIS.md")


def _sanitize_score_blind_reason(text: Any) -> str:
    """Strip exact decimal score leaks from fail/status reasons before returning feedback to score-blind agents."""
    raw = str(text or "")
    if not raw:
        return ""
    if ":" in raw and any(
        tag in raw
        for tag in ("FAIL_L2_OVERFIT_GAP", "FAIL_L2_CALIBRATION_COLLAPSE", "FAIL_EPV_FLOOR", "FAIL_L2_TRAINABLE_PARAM_CAP")
    ):
        return raw.split(":", 1)[0].strip()
    if "fast_screen_cutoff" in raw:
        return "FAST_SCREEN_CUTOFF"
    return raw[:100]


class SubprocessGrindAgent:
    """Sandboxed CLI coding agent (`codex`, `claude`, `dsh`, `opencode`) running in an external stage outside workdir.

    Closes CORAL #288 & git-hook injection: the CLI agent NEVER executes inside `<workdir>/lanes/<lid>`, NEVER sees
    `frontier.sqlite`, `private_receipts/`, `seed_repo/.git/hooks/`, or `search_spec_snapshot.yaml`. Only allowlisted
    regular non-symlink editable files are synced back into the lane worktree.
    """

    def __init__(self, *, name: str, command: str, model: str = "", timeout_sec: int = 360) -> None:
        self.name = name
        self.command = command
        self.model = model
        self.timeout_sec = timeout_sec

    def _run_cli(self, lane_dir: Path, hub_readonly_dir: Path, prompt: str) -> str:
        if shutil.which(self.command) is None and not Path(self.command).is_file():
            raise FileNotFoundError(
                f"Local CLI `{self.command}` not found on PATH. Use `--worker builtin` for zero-LLM grinding."
            )

        with tempfile.TemporaryDirectory(prefix="hodos_grind_stage_") as stage_str:
            stage_dir = Path(stage_str)
            for fname in _EDITABLE_LANE_FILES:
                src = lane_dir / fname
                if src.is_file() and not src.is_symlink():
                    shutil.copy2(src, stage_dir / fname)
            nb_src = hub_readonly_dir / "lab_notebook.md"
            if nb_src.is_file():
                nb_copy = stage_dir / "LAB_NOTEBOOK_READONLY.md"
                shutil.copy2(nb_src, nb_copy)
                try:
                    os.chmod(nb_copy, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
                except OSError:
                    pass

            stage_prompt = prompt.replace(str(hub_readonly_dir / "lab_notebook.md"), "LAB_NOTEBOOK_READONLY.md")
            if self.name == "codex":
                cmd = [self.command, "exec", *(["-m", self.model] if self.model else []), stage_prompt]
            elif self.name == "claude":
                cmd = [self.command, "-p", stage_prompt, *(["--model", self.model] if self.model else [])]
            elif self.name == "dsh":
                cmd = [self.command, "--profile", "headless", stage_prompt]
            elif self.name == "opencode":
                cmd = [self.command, "run", *(["-m", self.model] if self.model else []), stage_prompt]
            else:
                cmd = [self.command, stage_prompt]
            proc = subprocess.run(
                cmd,
                cwd=str(stage_dir),
                capture_output=True,
                text=True,
                timeout=self.timeout_sec,
                env=_worker_scrubbed_env(self.name, stage_dir),
            )
            if proc.returncode != 0:
                raise RuntimeError(f"Grind CLI `{self.name}` exited {proc.returncode}: {(proc.stderr or proc.stdout)[-300:]}")

            # Sync back ONLY allowlisted regular non-symlink files (immutable `hodos_entry.py` & `.git` untouched!)
            for fname in _EDITABLE_LANE_FILES:
                cand = stage_dir / fname
                if cand.is_symlink():
                    raise RuntimeError(f"SECURITY VIOLATION: CLI grind agent created symlink `{fname}` in stage")
                if cand.is_file():
                    shutil.copy2(cand, lane_dir / fname)
        return f"cli:{self.name} completed staged edit"

    def step(self, lane_dir: Path, hub_readonly_dir: Path, context: dict[str, Any]) -> str:
        return self._run_cli(lane_dir, hub_readonly_dir, build_grind_prompt(context, hub_readonly_dir))

    def repair(self, lane_dir: Path, error_report: str, attempt: int) -> str:
        prompt = (
            f"Zero-budget `hodos check-local` failed (repair attempt {attempt}):\n{error_report}\n\n"
            "Fix the bug in `config.yaml`/`dataset.py`/`model.py`/`losses.py`/`train.py` without touching `hodos_entry.py`."
        )
        return self._run_cli(lane_dir, lane_dir.parent.parent / "hub_readonly", prompt)


class DeterministicGrindAgent:
    """Built-in zero-LLM L3 grinding agent performing ablation-guided & overfit-responsive multi-file refinements."""

    name = "builtin_grind"

    def step(self, lane_dir: Path, hub_readonly_dir: Path, context: dict[str, Any]) -> str:
        _ = hub_readonly_dir
        cfg_path = lane_dir / "config.yaml"
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        toggles = dict(cfg.get("ablation_toggles") or {})
        fb = context.get("prior_feedback") or {}
        step_idx = int(context.get("sprint_step", 1))
        lane_id = str(context.get("lane_id", "lane_repr"))
        notes: list[str] = []

        # React directly to MLE-STAR component ablations if available
        abl = fb.get("ablation_report") or {}
        for tog_name, info in abl.items():
            verdict = info.get("verdict") if isinstance(info, dict) else str(info)
            if verdict == "HURTS" and toggles.get(tog_name, True):
                toggles[tog_name] = False
                notes.append(f"disabled harmful component `{tog_name}` per MLE-STAR ablation")

        # React directly to overfit gap / calibration diagnostics
        gap = fb.get("train_oof_gap")
        if fb.get("ladder_tier") == "OVERFIT_REJECTED" or (gap is not None and float(gap) > 0.08):
            cfg["weight_decay"] = round(min(0.25, float(cfg.get("weight_decay", 0.04)) * 1.8), 4)
            cfg["dropout"] = round(min(0.55, float(cfg.get("dropout", 0.30)) + 0.08), 3)
            cfg["hidden_dim"] = max(8, int(cfg.get("hidden_dim", 16)) - 4)
            notes.append(f"tightened regularization (wd={cfg['weight_decay']}, drop={cfg['dropout']}, h={cfg['hidden_dim']})")
        elif step_idx == 1:
            if lane_id == "lane_repr":
                cfg["hidden_dim"] = 24
                cfg["lr"] = 0.0025
                notes.append("sprint step 1: expanded representation width to 24")
            elif lane_id == "lane_arch":
                cfg["hidden_dim"] = 20
                toggles["use_attention_pool"] = True
                notes.append("sprint step 1: enabled magnitude-salience attention pooling")
            else:
                cfg["weight_decay"] = 0.06
                toggles["use_aux_reg"] = True
                notes.append("sprint step 1: strengthened auxiliary L2/smoothing regularization")
        elif step_idx == 2:
            cfg["max_epochs"] = min(65, int(cfg.get("max_epochs", 40)) + 10)
            cfg["lr"] = round(max(0.001, float(cfg.get("lr", 0.003)) * 0.8), 5)
            notes.append(f"sprint step 2: refined optimization schedule (epochs={cfg['max_epochs']}, lr={cfg['lr']})")
        else:
            cfg["patience"] = min(12, int(cfg.get("patience", 8)) + 2)
            notes.append(f"sprint step 3: finalized patience={cfg['patience']} for convergence")

        if context.get("pivot_required"):
            toggles["use_aug"] = not bool(toggles.get("use_aug", True))
            cfg["hidden_dim"] = 12 if int(cfg.get("hidden_dim", 16)) >= 16 else 24
            notes.append(f"structural pivot toggled aug={toggles['use_aug']} and hidden_dim={cfg['hidden_dim']}")

        cfg["ablation_toggles"] = toggles
        cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        (lane_dir / "HYPOTHESIS.md").write_text(
            f"# Sprint {context.get('sprint_id')} Step {step_idx}/{context.get('sprint_budget')} ({lane_id})\n\n"
            f"- **Action**: {'; '.join(notes)}\n"
            f"- **Toggles**: `{json.dumps(toggles)}`\n",
            encoding="utf-8",
        )
        return "; ".join(notes) or "refined config.yaml"

    def repair(self, lane_dir: Path, error_report: str, attempt: int) -> str:
        cfg_path = lane_dir / "config.yaml"
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        cfg["hidden_dim"] = 12
        cfg["weight_decay"] = 0.08
        cfg["dropout"] = 0.35
        cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        return f"builtin repair #{attempt} after `{error_report[:80]}`"


def resolve_grind_agent(worker_name: str, model: str = "", command_override: str = "") -> GrindAgent:
    w = worker_name.strip().lower()
    if w in {"builtin", "template", "deterministic"}:
        return DeterministicGrindAgent()
    defaults = {
        "codex": ("codex", ""),
        "claude": ("claude", ""),
        "dsh": ("dsh", "deepseek-v4-flash"),
        "opencode": ("opencode", ""),
    }
    if w in defaults:
        cmd_def, mod_def = defaults[w]
        return SubprocessGrindAgent(name=w, command=command_override or cmd_def, model=model or mod_def)
    raise ValueError(f"Unknown grind worker `{worker_name}`. Supported: builtin, codex, claude, dsh, opencode")


def _write_readonly_file(path: Path, content: str) -> None:
    """Atomically write a Control-Plane-owned file and lock it read-only (`0o444`) against agent writes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    if tmp.exists():
        try:
            os.chmod(tmp, stat.S_IRUSR | stat.S_IWUSR)
        except OSError:
            pass
    tmp.write_text(content, encoding="utf-8")
    if path.exists():
        try:
            os.chmod(path, stat.S_IRUSR | stat.S_IWUSR)
        except OSError:
            pass
    os.replace(tmp, path)
    try:
        os.chmod(path, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    except OSError:
        pass


class DeepGrindOrchestrator:
    """Runs multi-file git worktree 3-step structural sprints with detached grading, MLE-STAR ablation, and Ladder feedback."""

    def __init__(
        self,
        *,
        spec: SearchSpec,
        store: FrontierStore,
        grader: HodosGrader,
        workdir: Path,
        modalities: list[str] | None = None,
        agent: GrindAgent | None = None,
    ) -> None:
        self.spec = spec
        self.store = store
        self.grader = grader
        self.workdir = workdir.resolve()
        self.modalities = sorted(modalities) if modalities else sorted(m.name for m in spec.modalities)
        self.agent: GrindAgent = agent or DeterministicGrindAgent()

        self.seed_repo_dir = self.workdir / "seed_repo"
        self.lanes_dir = self.workdir / "lanes"
        self.hub_readonly_dir = self.workdir / "hub_readonly"
        self.candidates_dir = self.workdir / "candidates"
        self.candidates_dir.mkdir(parents=True, exist_ok=True)
        self.hub_readonly_dir.mkdir(parents=True, exist_ok=True)

        prev_seed_meta = self.store.get_meta("l3_seed_meta")
        self.seed_meta = init_seed_workspace(
            seed_repo_dir=self.seed_repo_dir,
            spec=self.spec,
            modalities=self.modalities,
        )
        if prev_seed_meta and prev_seed_meta.get("entry_sha256"):
            if self.seed_meta["entry_sha256"] != prev_seed_meta["entry_sha256"]:
                raise RuntimeError(
                    f"SECURITY VIOLATION: seed_repo/hodos_entry.py SHA-256 ({self.seed_meta['entry_sha256'][:12]}) "
                    f"differs from sealed frontier.sqlite record ({prev_seed_meta['entry_sha256'][:12]})!"
                )
        self.seed_entry_sha256: str = self.seed_meta["entry_sha256"]
        self.store.set_meta("l3_seed_meta", self.seed_meta)

        existing = store.list_nodes_with_evals()
        self._g_counter = max(
            (
                int(str(r["node_id"])[1:])
                for r in existing
                if str(r.get("node_id", "")).startswith("g") and str(r["node_id"])[1:].isdigit()
            ),
            default=0,
        )

    def _next_grind_node_id(self) -> str:
        self._g_counter += 1
        return f"g{self._g_counter:03d}"

    def ensure_lanes(self, n_lanes: int = 1) -> list[str]:
        k = max(1, min(len(DEFAULT_LANES), int(n_lanes)))
        lane_ids = list(DEFAULT_LANES[:k])
        for lid in lane_ids:
            create_lane_worktree(self.seed_repo_dir, self.lanes_dir / lid, lid)
        return lane_ids

    def check_local(self, lane_id: str) -> tuple[bool, str]:
        """Zero-budget synthetic local preflight on a lane worktree (NEVER touches real Discovery data)."""
        lane_dir = self.lanes_dir / lane_id
        if not lane_dir.is_dir():
            return False, f"LANE_NOT_FOUND: {lane_dir}"

        ok_entry, msg_entry = verify_immutable_entry(lane_dir, self.seed_entry_sha256)
        if not ok_entry:
            return False, msg_entry

        ast_v = audit_workspace_ast(lane_dir, tier="l3")
        if not ast_v.ok:
            return False, f"AST_SECURITY_VIOLATION: {', '.join(ast_v.violations[:5])}"

        return self.grader.dry_check_candidate(
            candidate_path=lane_dir / "hodos_entry.py",
            declared_modalities=self.modalities,
            tier="l3",
            workspace_dir=lane_dir,
        )

    def _fold_loss_for_ablation(self, valid_idx: np.ndarray, res: dict[str, Any]) -> float:
        p = np.asarray(res["probs"], dtype=np.float64)
        if self.grader.endpoint_type == "binary":
            return _safe_log_loss(self.grader.y[valid_idx], p)
        assert self.grader.time_arr is not None and self.grader.event_arr is not None
        r = np.asarray(res["risk_scores"], dtype=np.float64)
        hm = compute_ipcw_horizon_metrics(
            time_arr=self.grader.time_arr[valid_idx],
            event_arr=self.grader.event_arr[valid_idx],
            competing_arr=self.grader.competing_arr[valid_idx] if self.grader.competing_arr is not None else None,
            cif_at_tau=p,
            risk_scores=r,
            tau=self.grader.horizons[-1],
        )
        return float(hm["ipcw_brier"])

    def _run_component_ablations(
        self,
        *,
        node_id: str,
        detached_dir: Path,
        base_seed: int,
    ) -> dict[str, dict[str, Any]]:
        """MLE-STAR-inspired single-fold component ablation with IPCW survival support & transparent 1:1 audit logging."""
        cfg_file = detached_dir / "config.yaml"
        if not cfg_file.is_file():
            return {}
        try:
            cfg = yaml.safe_load(cfg_file.read_text(encoding="utf-8")) or {}
        except Exception:
            return {}
        toggles = cfg.get("ablation_toggles") or {}
        active_toggles = [k for k, v in toggles.items() if isinstance(v, bool) and v]
        if not active_toggles:
            return {}

        f_idx = self.grader._select_probe_fold_index(self.modalities)
        f_val = self.grader.unique_folds[f_idx]
        valid_mask = self.grader.folds == f_val
        train_idx = np.flatnonzero(~valid_mask)
        valid_idx = np.flatnonzero(valid_mask)

        audit_log = list(self.store.get_meta("ablation_probe_audit", []))
        try:
            base_res = self.grader._run_fold_subprocess(
                candidate_path=detached_dir / "hodos_entry.py",
                bank=self.grader.bank,
                train_idx=train_idx,
                valid_idx=valid_idx,
                seed=base_seed,
                run_probes=False,
                endpoint_type=self.grader.endpoint_type,
                horizons=self.grader.horizons,
                allowed_modalities=self.modalities,
                tier="l3",
                media_root=self.spec.media_store_root,
                workspace_dir=detached_dir,
            )
            base_ll = self._fold_loss_for_ablation(valid_idx, base_res)
            audit_log.append({"node_id": node_id, "probe_fold_idx": int(f_idx), "toggle": "__base__", "status": "ok"})
        except Exception:
            return {}

        report: dict[str, dict[str, Any]] = {}
        for tog_name in active_toggles[:4]:
            try:
                ab_res = self.grader._run_fold_subprocess(
                    candidate_path=detached_dir / "hodos_entry.py",
                    bank=self.grader.bank,
                    train_idx=train_idx,
                    valid_idx=valid_idx,
                    seed=base_seed,
                    run_probes=False,
                    endpoint_type=self.grader.endpoint_type,
                    horizons=self.grader.horizons,
                    allowed_modalities=self.modalities,
                    tier="l3",
                    media_root=self.spec.media_store_root,
                    workspace_dir=detached_dir,
                    ablation_overrides={tog_name: False},
                )
                ab_ll = self._fold_loss_for_ablation(valid_idx, ab_res)
                delta_when_removed = float(ab_ll - base_ll)
                if delta_when_removed > 0.004:
                    verdict = "HELPS"
                elif delta_when_removed < -0.004:
                    verdict = "HURTS"
                else:
                    verdict = "NEUTRAL"
                report[tog_name] = {
                    "verdict": verdict,
                    "direction": "removing_worsened_loss" if delta_when_removed > 0 else "removing_improved_loss",
                    "magnitude_bucket": "LARGE" if abs(delta_when_removed) > 0.02 else ("MODERATE" if abs(delta_when_removed) > 0.004 else "TINY"),
                }
                audit_log.append({"node_id": node_id, "probe_fold_idx": int(f_idx), "toggle": tog_name, "verdict": verdict})
            except Exception:
                report[tog_name] = {"verdict": "ERROR", "direction": "ablation_failed", "magnitude_bucket": "NA"}
                audit_log.append({"node_id": node_id, "probe_fold_idx": int(f_idx), "toggle": tog_name, "verdict": "ERROR"})
        self.store.set_meta("ablation_probe_audit", audit_log)
        return report

    def _compute_ladder_tier(
        self,
        *,
        eval_rec: dict[str, Any],
        best_auc: float | None,
        best_brier: float | None,
    ) -> str:
        if not eval_rec.get("hard_gates_passed"):
            reason = str(eval_rec.get("fail_reason") or "")
            if "OVERFIT" in reason:
                return "OVERFIT_REJECTED"
            if "CALIBRATION" in reason:
                return "CALIBRATION_REJECTED"
            return "GATE_FAILED"
        if eval_rec.get("eval_scope") == "fast_screen":
            return "FAST_SCREEN_PASS"

        auc = float(eval_rec["auroc"])
        brier = float(eval_rec["brier_score"])
        tau = max(0.004, float(self.spec.l2_epistemic_toll_auroc))
        if best_auc is None:
            return "NEW_FRONTIER"
        if auc > best_auc + tau or (best_brier is not None and brier < best_brier - 0.002 and auc >= best_auc - 0.002):
            return "NEW_FRONTIER"
        if auc < best_auc - 0.005:
            return "REGRESSED"
        return "WITHIN_NOISE"

    def _refresh_readonly_lab_notebook(self) -> Path:
        """Regenerate `hub_readonly/lab_notebook.md` strictly from Control Plane `frontier.sqlite` (anti-#288)."""
        rows = self.store.list_nodes_with_evals()
        l3_rows = [r for r in rows if str(r.get("execution_tier") or "l1") == "l3"]
        lines = [
            f"# Hodos Verified Lab Notebook — {self.spec.study_name} (READ-ONLY · Control-Plane Authored)",
            "",
            "> **Integrity Notice**: This file is atomically regenerated from `frontier.sqlite`. "
            "Exact OOF decimals are intentionally quantized to Blum-Hardt Ladder tiers to prevent validation erosion.",
            "",
            "| Node | Lane | Sprint | Commit | Scope | Ladder Verdict | Train-OOF Gap | Cal Status | Params | Notes |",
            "|---|---|---|---|---|---|---:|---|---:|---|",
        ]
        for r in l3_rows:
            cs = r.get("cal_slope")
            cal_st = "HEALTHY" if (cs is not None and 0.75 <= float(cs) <= 1.30) else ("DRIFT" if cs is not None else "—")
            gap = f"{float(r['train_oof_gap']):+.3f}" if r.get("train_oof_gap") is not None else "—"
            sha = str(r.get("commit_sha") or "—")[:8]
            notes = _sanitize_score_blind_reason(r.get("status_reason"))[:60].replace("|", "/")
            lines.append(
                f"| `{r['node_id']}` | `{r.get('lane_id') or '-'}` | `{r.get('sprint_id') or '-'}` | "
                f"`{sha}` | `{r.get('eval_scope') or 'full'}` | `{r.get('ladder_tier') or r['status']}` | "
                f"{gap} | {cal_st} | {r.get('trainable_params') or '-'} | {notes} |"
            )
        nb_path = self.hub_readonly_dir / "lab_notebook.md"
        _write_readonly_file(nb_path, "\n".join(lines) + "\n")
        ceiling = compute_ceiling_status(
            spec=self.spec,
            store=self.store,
            private_receipts_dir=self.grader.private_receipts_dir,
            bank=self.grader.bank,
        )
        self.store.set_meta("ceiling_status", ceiling)
        _write_readonly_file(
            self.hub_readonly_dir / "ceiling_status.json",
            json.dumps(ceiling, indent=2, ensure_ascii=False) + "\n",
        )
        return nb_path

    def run_grind(
        self,
        *,
        n_lanes: int = 1,
        n_sprints: int = 1,
        sprint_budget: int = 3,
        fast_screen_folds: int = 0,
        run_ablations: bool = True,
        quiet: bool = False,
    ) -> dict[str, Any]:
        """Run structured multi-file git worktree grinding sprints with detached grading & 1:1 accounting."""
        t0 = time.time()
        self.grader.sync_from_store(self.store)
        lane_ids = self.ensure_lanes(n_lanes)
        self._refresh_readonly_lab_notebook()

        # Track best verified full-K benchmark (never exposed verbatim to agent!)
        best_node_id: str | None = self.grader.best_l1_node_id
        best_auc: float | None = self.grader.best_l1_auc
        best_brier: float | None = self.grader.best_l1_brier
        for r in self.store.list_nodes_with_evals():
            if r.get("hard_gates_passed") == 1 and str(r.get("eval_scope") or "full") == "full":
                if r.get("auroc") is not None and (best_auc is None or float(r["auroc"]) > best_auc):
                    best_node_id = r["node_id"]
                    best_auc = float(r["auroc"])
                    best_brier = float(r["brier_score"]) if r.get("brier_score") is not None else best_brier

        eff_fast_folds = int(fast_screen_folds if fast_screen_folds > 0 else self.spec.fast_screen_folds)
        cap_evals = self.spec.max_evals
        deadline = t0 + self.spec.max_wall_minutes * 60.0

        evals_this_run = 0
        fast_screen_rejects = 0
        local_preflight_repairs = 0
        tamper_blocks = 0
        sprints_completed = 0
        lane_feedback: dict[str, dict[str, Any]] = {}
        lane_pivot_flags: dict[str, bool] = {lid: False for lid in lane_ids}

        for sp_idx in range(1, max(1, n_sprints) + 1):
            for lid in lane_ids:
                if self.store.count_real_evaluations() >= cap_evals or time.time() >= deadline:
                    break
                sprint_id = f"s{sp_idx:02d}_{lid}"
                lane_dir = self.lanes_dir / lid
                sprint_improved = False
                last_node_id: str | None = None

                for step_i in range(1, max(1, sprint_budget) + 1):
                    if self.store.count_real_evaluations() >= cap_evals or time.time() >= deadline:
                        break

                    ctx = {
                        "lane_id": lid,
                        "sprint_id": sprint_id,
                        "sprint_step": step_i,
                        "sprint_budget": sprint_budget,
                        "charter": LANE_CHARTERS.get(lid, "Improve generalization without overfitting."),
                        "study_name": self.spec.study_name,
                        "endpoint_type": self.spec.endpoint_type,
                        "modalities": self.modalities,
                        "prior_feedback": lane_feedback.get(lid),
                        "pivot_required": lane_pivot_flags.get(lid, False),
                    }
                    rationale = self.agent.step(lane_dir, self.hub_readonly_dir, ctx)

                    # Zero-budget synthetic `check_local` + auto-repair loop
                    ok_local, local_msg = self.check_local(lane_dir.name)
                    rep_attempt = 0
                    while not ok_local and rep_attempt < self.spec.drycheck_max_retries:
                        if "TAMPER_" in local_msg:
                            tamper_blocks += 1
                            break
                        rep_attempt += 1
                        local_preflight_repairs += 1
                        repair_fn = getattr(self.agent, "repair", None)
                        if callable(repair_fn):
                            repair_fn(lane_dir, local_msg, rep_attempt)
                            ok_local, local_msg = self.check_local(lane_dir.name)
                        else:
                            break

                    if not ok_local:
                        lane_feedback[lid] = {
                            "ladder_tier": "LOCAL_PREFLIGHT_FAILED",
                            "error": local_msg[:260],
                        }
                        if not quiet:
                            print(f"  [grind:{lid}:{sprint_id}#{step_i}] LOCAL_REJECT (0 budget) | {local_msg[:120]}", flush=True)
                        continue

                    commit_sha = commit_lane_snapshot(lane_dir, f"hodos({sprint_id}): step {step_i}/{sprint_budget} - {rationale[:80]}")

                    # Detached-commit external grading (CORAL daemon pattern + immutable entry SHA verification)
                    with tempfile.TemporaryDirectory(prefix=f"hodos_detach_{lid}_") as detach_root:
                        detached_dir = Path(detach_root) / "ws"
                        checkout_detached_commit(self.seed_repo_dir, commit_sha, detached_dir)
                        try:
                            ok_e, msg_e = verify_immutable_entry(detached_dir, self.seed_entry_sha256)
                            if not ok_e:
                                tamper_blocks += 1
                                lane_feedback[lid] = {"ladder_tier": "TAMPER_BLOCKED", "error": msg_e}
                                continue

                            # Optional 2-fold fast-screen on intermediate steps (1:1 audited in frontier.sqlite!)
                            should_fast_screen = (
                                eff_fast_folds >= 2
                                and eff_fast_folds < len(self.grader.unique_folds)
                                and step_i < sprint_budget
                            )
                            promote_to_full = True
                            if should_fast_screen:
                                fs_node_id = self._next_grind_node_id()
                                self.store.add_node(
                                    node_id=fs_node_id,
                                    parent_id=last_node_id,
                                    modalities=self.modalities,
                                    temporal_policy="l3_grind",
                                    backbone_family=f"l3_{lid}",
                                    fusion_head=f"{sprint_id}_fs{step_i}",
                                    missingness_policy="workspace_managed",
                                    spec_signature=f"l3:{commit_sha}:fs{eff_fast_folds}",
                                    expansion_axis="l3_fast_screen",
                                    status="EVALUATING",
                                    execution_tier="l3",
                                    lane_id=lid,
                                    sprint_id=sprint_id,
                                    commit_sha=commit_sha,
                                )
                                fs_rec = self.grader.evaluate(
                                    node_id=fs_node_id,
                                    candidate_path=detached_dir / "hodos_entry.py",
                                    declared_modalities=self.modalities,
                                    parent_node_id=last_node_id,
                                    tier="l3",
                                    workspace_dir=detached_dir,
                                    fast_screen_folds=eff_fast_folds,
                                )
                                fs_rec["ladder_tier"] = (
                                    "FAST_SCREEN_PASS" if fs_rec["hard_gates_passed"] else "FAST_SCREEN_REJECTED"
                                )
                                self.store.record_evaluation(fs_node_id, fs_rec)
                                evals_this_run += 1
                                fs_auc = fs_rec.get("auroc")
                                # Compare fast-screen AUC against SAME-FOLD benchmark AUC (apples-to-apples!)
                                fs_bar_auc = best_auc
                                if best_node_id and best_node_id in self.grader.oof_cache:
                                    fs_folds = self.grader.unique_folds[:eff_fast_folds]
                                    fs_mask = np.isin(self.grader.folds, fs_folds)
                                    best_entry = self.grader.oof_cache[best_node_id]
                                    try:
                                        if self.grader.endpoint_type == "binary":
                                            from hodos._stats_compat import auroc as _k_auroc

                                            fs_bar_auc = float(_k_auroc(self.grader.y[fs_mask], best_entry["probs"][fs_mask]))
                                        elif self.grader.time_arr is not None and self.grader.event_arr is not None:
                                            from hodos._stats_compat import c_index as _k_cidx

                                            fs_bar_auc = float(
                                                _k_cidx(self.grader.time_arr[fs_mask], self.grader.event_arr[fs_mask], best_entry["risk"][fs_mask])
                                            )
                                    except Exception:
                                        fs_bar_auc = best_auc

                                passes_screen_bar = bool(
                                    fs_rec["hard_gates_passed"]
                                    and (fs_bar_auc is None or (fs_auc is not None and float(fs_auc) >= float(fs_bar_auc) - 0.025))
                                )
                                self.store.update_node(
                                    fs_node_id,
                                    status="FAST_SCREEN_PROMOTED" if passes_screen_bar else "FAST_SCREEN_REJECTED",
                                    worker_name=self.agent.name,
                                    status_reason=rationale[:160] if passes_screen_bar else "FAST_SCREEN_CUTOFF",
                                )
                                if not passes_screen_bar:
                                    promote_to_full = False
                                    fast_screen_rejects += 1
                                    lane_feedback[lid] = {
                                        "ladder_tier": "FAST_SCREEN_REJECTED",
                                        "train_oof_gap": fs_rec.get("train_oof_gap"),
                                        "fail_reason": _sanitize_score_blind_reason(fs_rec.get("fail_reason")) or "FAST_SCREEN_CUTOFF",
                                    }

                            if not promote_to_full:
                                self._refresh_readonly_lab_notebook()
                                continue
                            if self.store.count_real_evaluations() >= cap_evals:
                                break

                            node_id = self._next_grind_node_id()
                            bundle_dst = self.candidates_dir / node_id / "workspace_bundle"
                            if bundle_dst.exists():
                                shutil.rmtree(bundle_dst, ignore_errors=True)
                            shutil.copytree(
                                detached_dir,
                                bundle_dst,
                                ignore=lambda _s, names: {n for n in names if n in {".git", "__pycache__"}},
                            )
                            tree_sha, _ = compute_workspace_tree_sha256(bundle_dst)
                            self.store.add_node(
                                node_id=node_id,
                                parent_id=last_node_id,
                                modalities=self.modalities,
                                temporal_policy="l3_grind",
                                backbone_family=f"l3_{lid}",
                                fusion_head=f"{sprint_id}_step{step_i}",
                                missingness_policy="workspace_managed",
                                spec_signature=f"l3:{commit_sha}:{tree_sha[:12]}",
                                expansion_axis="l3_grind_step",
                                status="EVALUATING",
                                execution_tier="l3",
                                lane_id=lid,
                                sprint_id=sprint_id,
                                commit_sha=commit_sha,
                            )

                            eval_rec = self.grader.evaluate(
                                node_id=node_id,
                                candidate_path=bundle_dst / "hodos_entry.py",
                                declared_modalities=self.modalities,
                                parent_node_id=last_node_id,
                                tier="l3",
                                workspace_dir=bundle_dst,
                                fast_screen_folds=0,
                            )
                            ladder_tier = self._compute_ladder_tier(
                                eval_rec=eval_rec, best_auc=best_auc, best_brier=best_brier
                            )
                            eval_rec["ladder_tier"] = ladder_tier
                            eval_rec["details"]["workspace_tree_sha256"] = tree_sha
                            eval_rec["details"]["commit_sha"] = commit_sha
                            eval_rec["details"]["sprint_rationale"] = rationale

                            ablation_rep: dict[str, Any] = {}
                            if run_ablations and eval_rec["hard_gates_passed"] and step_i < sprint_budget:
                                ablation_rep = self._run_component_ablations(
                                    node_id=node_id,
                                    detached_dir=bundle_dst,
                                    base_seed=20261213,
                                )
                                eval_rec["details"]["ablation_report"] = ablation_rep

                            self.store.record_evaluation(node_id, eval_rec)
                            evals_this_run += 1

                            if eval_rec["hard_gates_passed"]:
                                self.store.update_node(
                                    node_id,
                                    status="PASSED",
                                    worker_name=self.agent.name,
                                    candidate_path=str(bundle_dst / "hodos_entry.py"),
                                    status_reason=f"{ladder_tier} | {rationale[:120]}",
                                    priority_score=eval_rec["composite_priority"],
                                )
                                last_node_id = node_id
                                if ladder_tier == "NEW_FRONTIER":
                                    best_node_id = node_id
                                    best_auc = float(eval_rec["auroc"])
                                    best_brier = float(eval_rec["brier_score"])
                                    sprint_improved = True
                            else:
                                self.store.update_node(
                                    node_id,
                                    status="FAILED_GATE",
                                    worker_name=self.agent.name,
                                    candidate_path=str(bundle_dst / "hodos_entry.py"),
                                    status_reason=str(eval_rec.get("fail_reason", "unknown")),
                                    priority_score=-1e6,
                                )

                            # Build Blum-Hardt quantized diagnostic-first feedback (NO 6-decimal validation score!)
                            cs_val = eval_rec.get("cal_slope")
                            cal_status = (
                                "HEALTHY"
                                if (cs_val is not None and 0.75 <= float(cs_val) <= 1.30)
                                else ("OVERCONFIDENT" if (cs_val is not None and float(cs_val) < 0.75) else ("UNDERCONFIDENT" if cs_val is not None else "NA"))
                            )
                            lane_feedback[lid] = {
                                "node_id": node_id,
                                "commit_sha": commit_sha[:10],
                                "ladder_tier": ladder_tier,
                                "train_oof_gap": eval_rec.get("train_oof_gap"),
                                "cal_slope_status": cal_status,
                                "confounder_tags": eval_rec.get("details", {}).get("confounder_attribution", {}).get("steering_tags", []),
                                "ablation_report": ablation_rep,
                                "fail_reason": _sanitize_score_blind_reason(eval_rec.get("fail_reason")) or None,
                            }
                            if not quiet:
                                print(
                                    f"  [{node_id}] {lid} {sprint_id}#{step_i} | {ladder_tier} | "
                                    f"Disc={eval_rec.get('auroc')} | Gap={eval_rec.get('train_oof_gap')} | "
                                    f"Params={eval_rec.get('trainable_params')}",
                                    flush=True,
                                )
                            self._refresh_readonly_lab_notebook()
                        finally:
                            remove_detached_worktree(self.seed_repo_dir, detached_dir)

                sprints_completed += 1
                lane_pivot_flags[lid] = not sprint_improved

        pareto = self.store.compute_two_track_pareto(
            brier_se_mult=self.spec.parsimony_brier_se_mult,
            brier_abs_tol=self.spec.parsimony_abs_tol,
            max_auc_drop=self.spec.parsimony_max_auc_drop,
        )
        ceiling_final = compute_ceiling_status(
            spec=self.spec,
            store=self.store,
            private_receipts_dir=self.grader.private_receipts_dir,
            bank=self.grader.bank,
        )
        self.store.set_meta("ceiling_status", ceiling_final)
        _write_readonly_file(
            self.hub_readonly_dir / "ceiling_status.json",
            json.dumps(ceiling_final, indent=2, ensure_ascii=False) + "\n",
        )
        return {
            "status": "GRIND_COMPLETE",
            "lanes": lane_ids,
            "sprints_completed": sprints_completed,
            "evals_this_run": evals_this_run,
            "total_real_evals": self.store.count_real_evaluations(),
            "fast_screen_rejects": fast_screen_rejects,
            "local_preflight_repairs": local_preflight_repairs,
            "tamper_blocks": tamper_blocks,
            "lab_notebook_path": str(self.hub_readonly_dir / "lab_notebook.md"),
            "ceiling_status": ceiling_final["status"],
            "ceiling_summary": ceiling_final,
            "elapsed_seconds": round(time.time() - t0, 2),
            "reliable_anchor": pareto["reliable_anchor"]["node_id"] if pareto.get("reliable_anchor") else None,
            "frontier_champion": pareto["frontier_champion"]["node_id"] if pareto.get("frontier_champion") else None,
        }
