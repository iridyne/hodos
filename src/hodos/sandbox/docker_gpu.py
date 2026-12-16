"""Hardened Linux/WSL2 GPU Docker SandboxProvider (`--network=none --read-only --cap-drop=ALL --gpus`)."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

from hodos.sandbox.protocol import SandboxRunResult


class DockerGpuSandboxProvider:
    """Kernel-isolated container sandbox for Linux GPU servers & Windows WSL2 Docker hosts.

    Explicitly detects macOS where Docker runs inside a Linux VM without Apple Silicon MPS passthrough.
    """

    name = "docker_gpu"

    def __init__(
        self,
        *,
        image: str = "hodos-deep:latest",
        memory_limit: str = "16g",
        pids_limit: int = 256,
        tmpfs_size: str = "2g",
    ) -> None:
        self.image = image
        self.memory_limit = memory_limit
        self.pids_limit = int(pids_limit)
        self.tmpfs_size = tmpfs_size

    def validate(self) -> tuple[bool, str]:
        if sys.platform == "darwin":
            return (
                False,
                "macOS Docker runs inside a Linux VM and cannot pass through Apple Silicon MPS GPU; "
                "use NativeSandboxProvider on macOS.",
            )
        if shutil.which("docker") is None:
            return False, "`docker` CLI not found on PATH; install Docker + NVIDIA Container Toolkit or use `--sandbox native`."
        try:
            proc = subprocess.run(["docker", "info"], capture_output=True, text=True, timeout=10)
            if proc.returncode != 0:
                return False, f"`docker info` failed: {(proc.stderr or proc.stdout).strip()[:200]}"
        except Exception as exc:
            return False, f"Docker daemon unreachable: {exc}"
        return True, f"DockerGpuSandboxProvider ready (image={self.image})"

    def build_docker_cmd(
        self,
        *,
        code_dir: Path,
        entry_filename: str,
        bundle_path: Path,
        media_root: Path | None,
        out_path: Path,
        runner_args: list[str],
        gpu_device: str = "auto",
        container_name: str | None = None,
    ) -> list[str]:
        """Construct the hardened read-only, network-disabled `docker run` invocation (fail-closed mount separation)."""
        hodos_src = Path(__file__).resolve().parents[2]
        code_res = code_dir.resolve()
        bundle_dir = bundle_path.resolve().parent
        out_dir = out_path.resolve().parent

        # Fail closed if writable `out_dir` overlaps any read-only mount (blocks :rw shadow bypass!)
        ro_dirs = [hodos_src, code_res, bundle_dir]
        if media_root is not None:
            ro_dirs.append(media_root.resolve())
        for ro in ro_dirs:
            if out_dir == ro or out_dir in ro.parents or ro in out_dir.parents:
                raise ValueError(
                    f"SECURITY VIOLATION: writable Docker output dir `{out_dir}` overlaps read-only dir `{ro}`"
                )

        cmd: list[str] = [
            "docker",
            "run",
            "--rm",
            "--network=none",
            "--read-only",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            f"--pids-limit={self.pids_limit}",
            f"--memory={self.memory_limit}",
            f"--tmpfs=/tmp:rw,noexec,nosuid,size={self.tmpfs_size}",
        ]
        if container_name:
            cmd.extend(["--name", container_name])
        if hasattr(os, "getuid") and hasattr(os, "getgid"):
            cmd.extend(["--user", f"{os.getuid()}:{os.getgid()}"])

        cmd.extend(
            [
                "-e",
                "PYTHONHASHSEED=0",
                "-e",
                "PYTHONPATH=/hodos_src",
                "-e",
                "HOME=/tmp",
                "-e",
                "TMPDIR=/tmp",
                "-v",
                f"{hodos_src}:/hodos_src:ro",
                "-v",
                f"{code_res}:/code:ro",
                "-v",
                f"{bundle_dir}:/input:ro",
                "-v",
                f"{out_dir}:/output:rw",
            ]
        )
        if media_root is not None:
            cmd.extend(["-v", f"{media_root.resolve()}:/media:ro"])

        cache_env = os.environ.get("HODOS_PRETRAINED_CACHE")
        if cache_env and Path(cache_env).is_dir():
            cmd.extend(
                [
                    "-v",
                    f"{Path(cache_env).resolve()}:/pretrained_cache:ro",
                    "-e",
                    "HODOS_PRETRAINED_CACHE=/pretrained_cache",
                ]
            )

        dev = str(gpu_device or "auto").strip().lower()
        if dev not in {"cpu", "mps"}:
            if dev in {"auto", "cuda", "all"}:
                cmd.extend(["--gpus", "all"])
            else:
                cmd.extend(["--gpus", f"device={dev}"])

        # Rewrite host paths inside runner_args to container mount points
        container_args: list[str] = []
        i = 0
        while i < len(runner_args):
            tok = runner_args[i]
            if tok == "--media-root" and i + 1 < len(runner_args):
                container_args.extend(["--media-root", "/media"])
                i += 2
            elif tok == "--workspace-dir" and i + 1 < len(runner_args):
                container_args.extend(["--workspace-dir", "/code"])
                i += 2
            else:
                container_args.append(tok)
                i += 1

        cmd.extend(
            [
                self.image,
                "python",
                "/hodos_src/hodos/grader/runner.py",
                f"/code/{entry_filename}",
                f"/input/{bundle_path.name}",
                f"/output/{out_path.name}",
                *container_args,
            ]
        )
        return cmd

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
        ok_val, msg_val = self.validate()
        if not ok_val:
            return SandboxRunResult(
                ok=False,
                returncode=125,
                stdout="",
                stderr=msg_val,
                provider_name=self.name,
                command=[],
            )
        cname = f"hodos_{uuid.uuid4().hex[:12]}"
        cmd = self.build_docker_cmd(
            code_dir=code_dir,
            entry_filename=entry_filename,
            bundle_path=bundle_path,
            media_root=media_root,
            out_path=out_path,
            runner_args=runner_args,
            gpu_device=gpu_device,
            container_name=cname,
        )
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec)
        except subprocess.TimeoutExpired:
            # Kill leaked GPU container immediately on timeout
            subprocess.run(["docker", "rm", "-f", cname], capture_output=True, text=True, timeout=15)
            raise
        return SandboxRunResult(
            ok=(proc.returncode == 0 and out_path.is_file()),
            returncode=int(proc.returncode),
            stdout=proc.stdout,
            stderr=proc.stderr,
            provider_name=self.name,
            command=cmd,
        )
