"""Sandboxed thin subprocess CLI adapters for local coding agents (`dsh`, `codex`, `claude`, `opencode`).

Hodos v0.2 Security & Epistemic Hardening:
  1. Staged Outside-Workdir Execution: Agents run in an isolated `/tmp/hodos_stage_*` directory
     physically disconnected from `workdir`, `search_spec.yaml`, `private_receipts/`, and `.npz` banks.
  2. Scrubbed Environment: Host secrets are stripped; only minimal OS paths and the selected
     CLI's required provider credential/config variables are forwarded.
  3. Score-Blind `agent_view` Prompting: By default, omits exact 4-decimal validation scores to prevent
     adaptive leaderboard overfitting, providing coarse tier status + aggregate confounder tags instead.
  4. Zero-Budget Dry-Check Auto-Repair (`repair()`): Fixes syntax/contract/AST-guard errors on synthetic
     fixtures before consuming real Discovery evaluation budget.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from hodos.workers.base import CandidateArtifact, NodeBrief

_PROVIDER_ENV_ALLOWLIST: dict[str, tuple[str, ...]] = {
    "dsh": ("DEEPSEEK_API_KEY", "DEEPSEEK_BASE_URL", "DSH_CONFIG_DIR", "XDG_CONFIG_HOME"),
    "codex": ("OPENAI_API_KEY", "OPENAI_BASE_URL", "CODEX_HOME", "XDG_CONFIG_HOME"),
    "claude": ("ANTHROPIC_API_KEY", "ANTHROPIC_BASE_URL", "ANTHROPIC_AUTH_TOKEN", "CLAUDE_CONFIG_DIR", "XDG_CONFIG_HOME"),
    "opencode": ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "DEEPSEEK_API_KEY", "XDG_CONFIG_HOME"),
}


def _worker_scrubbed_env(worker_name: str, stage_dir: Path) -> dict[str, str]:
    """Construct minimal environment for CLI coding agent without leaking unrelated host secrets."""
    env: dict[str, str] = {
        "PYTHONHASHSEED": "0",
        "TMPDIR": str(stage_dir),
        "TEMP": str(stage_dir),
        "TMP": str(stage_dir),
    }
    for base_key in ("PATH", "HOME", "USERPROFILE", "SYSTEMROOT", "COMSPEC", "LANG", "LC_ALL", "SSL_CERT_FILE"):
        if base_key in os.environ:
            env[base_key] = os.environ[base_key]
    for k in _PROVIDER_ENV_ALLOWLIST.get(worker_name, ()):
        if k in os.environ:
            env[k] = os.environ[k]
    return env


def _format_score_blind_parent_view(brief: NodeBrief) -> str:
    """Project parent summary into coarse ladder buckets (`agent_view`) when `score_blind=True`."""
    if not brief.parent_summary:
        return ""
    if not brief.score_blind:
        return f"Parent discovery summary: {json.dumps(brief.parent_summary, ensure_ascii=False)}\n"

    tier = brief.parent_summary.get("ladder_tier", "VALIDATED_PARENT")
    epv_tier = brief.parent_summary.get("epv_tier", "unknown")
    view = {
        "parent_node_id": brief.parent_id,
        "ladder_status": tier,
        "epv_tier": epv_tier,
        "aggregate_confounder_signals": brief.confounder_tags,
    }
    return f"Parent coarse status (exact scores withheld to prevent validation overfitting): {json.dumps(view, ensure_ascii=False)}\n"


def build_agent_prompt(brief: NodeBrief, cand_name: str = "candidate.py") -> str:
    parent_hint = ""
    if brief.parent_candidate_path and brief.parent_candidate_path.is_file():
        parent_hint = (
            f"\nParent baseline code is copied to `{cand_name}` as your starting point.\n"
            + _format_score_blind_parent_view(brief)
        )
    conf_hint = ""
    if brief.confounder_tags:
        conf_hint = (
            f"Aggregate Discovery failure/confounder diagnostics to address: {brief.confounder_tags}\n"
        )
    shape_hint = ""
    if brief.modality_shapes:
        # Omit sample count N so agent only sees per-sample feature/bag dimensions (e.g. [D] or [S, D])
        per_unit_shapes = {k: v[1:] for k, v in brief.modality_shapes.items()}
        shape_hint = f"Per-sample modality tensor shapes (2D=[D], 3D bag=[S, D]): {json.dumps(per_unit_shapes)}\n"

    ep = brief.endpoint_type.strip().lower()
    if ep == "binary":
        pred_contract = (
            "3. Expose `predict_proba(model: dict, valid_bundle: dict) -> np.ndarray` returning finite 1D probabilities in [0, 1] "
            "(and optional `predict_uncertainty(model, valid_bundle) -> np.ndarray`).\n"
        )
        train_keys = "`train_bundle['y']` (binary {0,1}) and optional `train_bundle['groups']` (subject cluster IDs)"
    else:
        pred_contract = (
            f"3. Endpoint is `{ep}` (horizons={brief.eval_horizons}): expose `predict_risk(model: dict, valid_bundle: dict) -> np.ndarray` "
            "(higher = higher hazard) AND `predict_cif_at(model: dict, valid_bundle: dict, horizons: list[float]) -> np.ndarray` "
            "returning cumulative incidence probabilities shape `(N, len(horizons))` in [0, 1].\n"
        )
        train_keys = "`train_bundle['time']` (>0), `train_bundle['event']` ({0,1}), optional `competing_event` ({0,1}), and `groups`"

    return (
        f"You are proposing candidate `{brief.node_id}` for clinical study `{brief.study_name}`.\n"
        f"Clinical question: {brief.clinical_question}\n"
        f"Primary endpoint: {brief.primary_endpoint} (type={ep})\n"
        f"Target modalities (MUST actively use ALL of them): {sorted(brief.modalities)}\n"
        f"Anchor modality: {brief.anchor_modality}\n"
        f"{shape_hint}"
        f"Target backbone family: {brief.backbone_family} | Fusion head: {brief.fusion_head} | "
        f"Missingness policy: {brief.missingness_policy} | Temporal policy: {brief.temporal_policy}\n"
        f"{conf_hint}{parent_hint}\n"
        f"Edit ONLY `{cand_name}` in the current working directory.\n"
        "Strict isolated API & security contract:\n"
        "1. Expose `get_spec() -> dict` returning `modalities` (exact list above).\n"
        f"2. Expose `fit(train_bundle: dict, seed: int) -> dict` using {train_keys}, returning a dict with accurate positive int `trainable_parameter_count` (cross-audited objectively against fitted model weights).\n"
        f"{pred_contract}"
        "4. All preprocessing/imputation/scaling MUST be fit on `train_bundle` only (100% validation-batch invariant & bit-deterministic for given `seed`).\n"
        "5. SECURITY GUARD: Do NOT import `os`, `sys`, `pathlib`, `subprocess`, `socket`, `pickle`, or call `open()` / `np.load()`. Operate purely in-memory on `train_bundle` and `valid_bundle`.\n"
    )


def build_repair_prompt(brief: NodeBrief, error_report: str, cand_name: str = "candidate.py") -> str:
    return (
        f"Your previous `{cand_name}` for node `{brief.node_id}` failed Hodos's zero-budget synthetic dry-check:\n"
        f"ERROR: {error_report}\n\n"
        f"Fix `{cand_name}` in the current working directory while preserving all declared modalities {sorted(brief.modalities)} "
        "and obeying the in-memory AST security guard (no `os`, `sys`, `pathlib`, `open`, `subprocess`, `socket`, or `np.load`) "
        "and strict train-only batch invariance."
    )


class SubprocessCliWorker:
    """Sandboxed thin adapter calling a local coding agent CLI (`dsh`, `codex`, `claude`, `opencode`)."""

    def __init__(
        self,
        *,
        name: str,
        command: str,
        model: str = "",
        timeout_sec: int = 300,
        extra_args: list[str] | None = None,
    ) -> None:
        self.name = name
        self.command = command
        self.model = model
        self.timeout_sec = timeout_sec
        self.extra_args = extra_args or []

    def _build_cmd(self, stage_dir: Path, prompt: str) -> tuple[list[str], Path | None]:
        patch_path: Path | None = None
        if self.name == "dsh":
            cmd = [self.command, "--profile", "headless"]
            if self.model:
                patch_path = stage_dir / ".hodos_dsh_model.patch.yml"
                patch_path.write_text(
                    "- id: agent-default-model\n"
                    "  config:\n"
                    f"    model: {json.dumps(self.model)}\n",
                    encoding="utf-8",
                )
                cmd.extend(["--patch", str(patch_path)])
            cmd.extend(self.extra_args)
            cmd.append(prompt)
            return cmd, patch_path
        if self.name == "codex":
            cmd = [self.command, "exec"]
            if self.model:
                cmd.extend(["-m", self.model])
            cmd.extend(self.extra_args)
            cmd.append(prompt)
            return cmd, None
        if self.name == "claude":
            cmd = [self.command, "-p", prompt]
            if self.model:
                cmd.extend(["--model", self.model])
            cmd.extend(self.extra_args)
            return cmd, None
        if self.name == "opencode":
            cmd = [self.command, "run"]
            if self.model:
                cmd.extend(["-m", self.model])
            cmd.extend(self.extra_args)
            cmd.append(prompt)
            return cmd, None
        return [self.command, *self.extra_args, prompt], None

    def _invoke_in_stage(
        self,
        *,
        brief: NodeBrief,
        prompt: str,
        out_dir: Path,
        seed_code_path: Path | None,
        log_suffix: str,
    ) -> CandidateArtifact:
        if shutil.which(self.command) is None and not Path(self.command).is_file():
            raise FileNotFoundError(
                f"Local CLI `{self.command}` not found on PATH. "
                "Install it on this host or run with `--worker template`."
            )
        out_dir.mkdir(parents=True, exist_ok=True)

        # Isolated staging directory outside `workdir` so `../../` never reaches specs, receipts, or banks!
        with tempfile.TemporaryDirectory(prefix="hodos_agent_stage_") as stage_str:
            stage_dir = Path(stage_str)
            staged_cand = stage_dir / "candidate.py"
            if seed_code_path and seed_code_path.is_file():
                shutil.copy2(seed_code_path, staged_cand)

            schema_stub = {
                "node_id": brief.node_id,
                "endpoint_type": brief.endpoint_type,
                "modalities": sorted(brief.modalities),
                "per_unit_shapes": {k: v[1:] for k, v in brief.modality_shapes.items()},
                "eval_horizons": brief.eval_horizons,
            }
            (stage_dir / "schema_stub.json").write_text(
                json.dumps(schema_stub, indent=2, ensure_ascii=False), encoding="utf-8"
            )

            cmd, patch_path = self._build_cmd(stage_dir, prompt)
            proc = subprocess.run(
                cmd,
                cwd=str(stage_dir),
                capture_output=True,
                text=True,
                timeout=self.timeout_sec,
                env=_worker_scrubbed_env(self.name, stage_dir),
            )
            if patch_path and patch_path.is_file():
                shutil.copy2(patch_path, out_dir / patch_path.name)

            (out_dir / f"{self.name}_{log_suffix}.log").write_text(
                f"CMD: {cmd}\nRC: {proc.returncode}\n--- STDOUT ---\n{proc.stdout}\n--- STDERR ---\n{proc.stderr}\n",
                encoding="utf-8",
            )
            if proc.returncode != 0 or not staged_cand.is_file():
                raise RuntimeError(
                    f"Worker `{self.name}` failed (rc={proc.returncode}): {(proc.stderr or proc.stdout)[-300:]}"
                )
            final_cand = out_dir / "candidate.py"
            shutil.copy2(staged_cand, final_cand)

        code = final_cand.read_text(encoding="utf-8")
        return CandidateArtifact(
            candidate_path=final_cand,
            source_code=code,
            worker_name=self.name,
            notes=f"authored by {self.name} ({log_suffix})",
        )

    def propose(self, brief: NodeBrief, out_dir: Path) -> CandidateArtifact:
        prompt = build_agent_prompt(brief, "candidate.py")
        return self._invoke_in_stage(
            brief=brief,
            prompt=prompt,
            out_dir=out_dir,
            seed_code_path=brief.parent_candidate_path,
            log_suffix="worker",
        )

    def repair(self, brief: NodeBrief, failing_cand_path: Path, error_report: str, out_dir: Path, attempt: int) -> CandidateArtifact:
        prompt = build_repair_prompt(brief, error_report, "candidate.py")
        return self._invoke_in_stage(
            brief=brief,
            prompt=prompt,
            out_dir=out_dir,
            seed_code_path=failing_cand_path,
            log_suffix=f"repair_{attempt}",
        )


def resolve_worker(
    worker_name: str,
    model: str = "",
    command_override: str = "",
    *,
    spec: Any | None = None,
    n_samples: int = 200,
    n_events: int = 80,
) -> Any:
    from hodos.workers.template_worker import DeterministicTemplateWorker

    w = worker_name.strip().lower()
    if w == "template":
        return DeterministicTemplateWorker()
    if w in {"torch_mil", "torch", "l2_torch"}:
        from hodos.workers.torch_mil_worker import TorchMILWorker

        if spec is None:
            raise ValueError("`torch_mil` worker requires a loaded SearchSpec")
        return TorchMILWorker(spec=spec, n_samples=n_samples, n_events=n_events)
    defaults = {
        "dsh": ("dsh", "deepseek-v4-flash"),
        "codex": ("codex", ""),
        "claude": ("claude", ""),
        "opencode": ("opencode", ""),
    }
    if w in defaults:
        cmd_def, model_def = defaults[w]
        return SubprocessCliWorker(
            name=w,
            command=command_override or cmd_def,
            model=model or model_def,
        )
    raise ValueError(f"Unknown worker `{worker_name}`. Supported: template, torch_mil, dsh, codex, claude, opencode")
