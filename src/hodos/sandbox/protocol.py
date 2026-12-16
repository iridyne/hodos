"""Unified 30-line SandboxProvider protocol separating Hodos Control Plane from candidate execution."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol


@dataclass(frozen=True)
class SandboxRunResult:
    ok: bool
    returncode: int
    stdout: str
    stderr: str
    provider_name: str
    command: list[str] = field(default_factory=list)


class SandboxProvider(Protocol):
    name: str

    def validate(self) -> tuple[bool, str]:
        """Verify runtime prerequisites on the current host before launching fold execution."""
        ...

    def run_fold(
        self,
        *,
        code_dir: Path,
        entry_filename: str,
        bundle_path: Path,
        media_root: Path | None,
        out_path: Path,
        runner_args: list[str],
        timeout_sec: int,
        gpu_device: str = "auto",
    ) -> SandboxRunResult:
        """Execute `runner.py` on read-only code/bundle/media mounts with a single writable output path."""
        ...
