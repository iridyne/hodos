"""Thin subprocess CLI adapters for local coding agents (`dsh`, `codex`, `claude`, `opencode`).

Zero proxy server, zero OS-specific sandbox lock-in — invokes the user's installed local
agent CLI inside an isolated per-node directory to author/refine `candidate.py`, then
hands `candidate.py` back to `HodosGrader` (the sole trusted evaluator).
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

from hodos.workers.base import CandidateArtifact, NodeBrief


def build_agent_prompt(brief: NodeBrief, cand_path: Path) -> str:
    parent_hint = ""
    if brief.parent_candidate_path and brief.parent_candidate_path.is_file():
        parent_hint = (
            f"\nParent baseline code is copied to `{cand_path.name}` as your starting point.\n"
            f"Parent discovery summary: {json.dumps(brief.parent_summary, ensure_ascii=False)}\n"
        )
    return (
        f"You are proposing candidate `{brief.node_id}` for clinical study `{brief.study_name}`.\n"
        f"Clinical question: {brief.clinical_question}\n"
        f"Primary endpoint: {brief.primary_endpoint}\n"
        f"Target modalities (MUST actively use ALL of them): {sorted(brief.modalities)}\n"
        f"Anchor modality: {brief.anchor_modality}\n"
        f"Target backbone family: {brief.backbone_family} | Fusion head: {brief.fusion_head} | "
        f"Missingness policy: {brief.missingness_policy} | Temporal policy: {brief.temporal_policy}\n"
        f"{parent_hint}\n"
        f"Edit ONLY `{cand_path.name}` in the current working directory.\n"
        "Strict API contract:\n"
        "1. Expose `get_spec() -> dict` returning `modalities` (exact list above).\n"
        "2. Expose `fit(train_bundle: dict, seed: int) -> dict` returning a dict with positive int `trainable_parameter_count`.\n"
        "3. Expose `predict_proba(model: dict, valid_bundle: dict) -> np.ndarray` returning finite probabilities in [0, 1].\n"
        "4. All preprocessing/imputation/scaling MUST be fit on `train_bundle` only (validation-batch invariant & deterministic).\n"
        "5. Do NOT access parent directories, network, or private data files.\n"
    )


class SubprocessCliWorker:
    """Generic thin adapter calling a local coding agent CLI (`dsh`, `codex`, `claude`, `opencode`)."""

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

    def _build_cmd(self, workdir: Path, prompt: str) -> list[str]:
        if self.name == "dsh":
            cmd = [self.command, "--profile", "headless"]
            if self.model:
                patch_path = workdir / ".hodos_dsh_model.patch.yml"
                patch_path.write_text(
                    "- id: agent-default-model\n"
                    "  config:\n"
                    f"    model: {json.dumps(self.model)}\n",
                    encoding="utf-8",
                )
                cmd.extend(["--patch", str(patch_path)])
            cmd.extend(self.extra_args)
            cmd.append(prompt)
            return cmd
        if self.name == "codex":
            cmd = [self.command, "exec"]
            if self.model:
                cmd.extend(["-m", self.model])
            cmd.extend(self.extra_args)
            cmd.append(prompt)
            return cmd
        if self.name == "claude":
            cmd = [self.command, "-p", prompt]
            if self.model:
                cmd.extend(["--model", self.model])
            cmd.extend(self.extra_args)
            return cmd
        if self.name == "opencode":
            cmd = [self.command, "run"]
            if self.model:
                cmd.extend(["-m", self.model])
            cmd.extend(self.extra_args)
            cmd.append(prompt)
            return cmd
        return [self.command, *self.extra_args, prompt]

    def propose(self, brief: NodeBrief, out_dir: Path) -> CandidateArtifact:
        if shutil.which(self.command) is None:
            raise FileNotFoundError(
                f"Local CLI `{self.command}` not found on PATH. "
                "Install it on this host or run with `--worker template`."
            )
        out_dir.mkdir(parents=True, exist_ok=True)
        cand_path = out_dir / "candidate.py"
        if brief.parent_candidate_path and brief.parent_candidate_path.is_file():
            shutil.copy2(brief.parent_candidate_path, cand_path)

        prompt = build_agent_prompt(brief, cand_path)
        cmd = self._build_cmd(out_dir, prompt)
        proc = subprocess.run(
            cmd,
            cwd=str(out_dir),
            capture_output=True,
            text=True,
            timeout=self.timeout_sec,
        )
        (out_dir / f"{self.name}_worker.log").write_text(
            f"CMD: {cmd}\nRC: {proc.returncode}\n--- STDOUT ---\n{proc.stdout}\n--- STDERR ---\n{proc.stderr}\n",
            encoding="utf-8",
        )
        if proc.returncode != 0 or not cand_path.is_file():
            raise RuntimeError(
                f"Worker `{self.name}` failed (rc={proc.returncode}): {(proc.stderr or proc.stdout)[-300:]}"
            )
        code = cand_path.read_text(encoding="utf-8")
        return CandidateArtifact(
            candidate_path=cand_path,
            source_code=code,
            worker_name=self.name,
            notes=f"authored by {self.name}",
        )


def resolve_worker(worker_name: str, model: str = "", command_override: str = "") -> Any:
    from hodos.workers.template_worker import DeterministicTemplateWorker

    w = worker_name.strip().lower()
    if w == "template":
        return DeterministicTemplateWorker()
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
    raise ValueError(f"Unknown worker `{worker_name}`. Supported: template, dsh, codex, claude, opencode")
