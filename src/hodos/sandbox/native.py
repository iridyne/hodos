"""Native subprocess SandboxProvider supporting macOS Apple Silicon (MPS), Windows (CUDA), and Linux zero-Docker."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from hodos.sandbox.protocol import SandboxRunResult


def _native_scrubbed_env(tmp_dir: Path, gpu_device: str = "auto") -> dict[str, str]:
    env: dict[str, str] = {
        "PYTHONHASHSEED": "0",
        "HOME": str(tmp_dir),
        "USERPROFILE": str(tmp_dir),
        "TMPDIR": str(tmp_dir),
        "TEMP": str(tmp_dir),
        "TMP": str(tmp_dir),
    }
    for key in ("PATH", "SYSTEMROOT", "COMSPEC", "LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH", "HODOS_PRETRAINED_CACHE"):
        if key in os.environ:
            env[key] = os.environ[key]
    dev = str(gpu_device or "auto").strip().lower()
    if dev == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    elif dev.isdigit() or "," in dev:
        env["CUDA_VISIBLE_DEVICES"] = dev
    elif "CUDA_VISIBLE_DEVICES" in os.environ:
        env["CUDA_VISIBLE_DEVICES"] = os.environ["CUDA_VISIBLE_DEVICES"]
    return env


def build_macos_seatbelt_profile(
    *,
    writable_dirs: list[Path],
    deny_network: bool = True,
) -> str:
    """Build a minimal macOS `sandbox-exec` SBPL policy restricting writes and optionally blocking all network."""
    lines = [
        "(version 1)",
        "(allow default)",
        "(deny file-write*)",
    ]
    if deny_network:
        lines.append("(deny network*)")
    for wd in writable_dirs:
        w_str = str(wd.resolve()).replace("\\", "\\\\").replace('"', '\\"')
        lines.append(f'(allow file-write* (subpath "{w_str}"))')
    return "\n".join(lines) + "\n"


class NativeSandboxProvider:
    """Cross-platform zero-Docker sandbox for Mac MPS, Windows 4090D CUDA, and Linux hosts."""

    name = "native"

    def __init__(self, *, use_macos_seatbelt: bool = False) -> None:
        self.use_macos_seatbelt = bool(use_macos_seatbelt)

    def validate(self) -> tuple[bool, str]:
        if self.use_macos_seatbelt and sys.platform == "darwin":
            if shutil.which("sandbox-exec") is None:
                return False, "macOS `sandbox-exec` binary not found on PATH"
        return True, f"NativeSandboxProvider ready (platform={sys.platform}, seatbelt={self.use_macos_seatbelt})"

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
        _ = media_root  # already forwarded via runner_args (`--media-root`)
        runner_path = (Path(__file__).resolve().parents[1] / "grader" / "runner.py").resolve()
        staged_cand = code_dir.resolve() / entry_filename

        with tempfile.TemporaryDirectory(prefix="hodos_native_sb_") as sb_tmp:
            tmp_dir = Path(sb_tmp).resolve()
            py_cmd = [
                sys.executable,
                str(runner_path),
                str(staged_cand),
                str(bundle_path.resolve()),
                str(out_path.resolve()),
                *runner_args,
            ]
            if self.use_macos_seatbelt and sys.platform == "darwin" and shutil.which("sandbox-exec"):
                profile = build_macos_seatbelt_profile(
                    writable_dirs=[tmp_dir, out_path.resolve().parent],
                    deny_network=True,
                )
                cmd = ["sandbox-exec", "-p", profile, *py_cmd]
            else:
                cmd = py_cmd

            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                env=_native_scrubbed_env(tmp_dir, gpu_device=gpu_device),
                cwd=str(tmp_dir),
            )
            return SandboxRunResult(
                ok=(proc.returncode == 0 and out_path.is_file()),
                returncode=int(proc.returncode),
                stdout=proc.stdout,
                stderr=proc.stderr,
                provider_name=self.name,
                command=cmd,
            )
