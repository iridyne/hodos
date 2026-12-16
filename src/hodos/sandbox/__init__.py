"""Pluggable SandboxProvider registry (`NativeSandboxProvider` + `DockerGpuSandboxProvider`)."""

from __future__ import annotations

import warnings

from hodos.sandbox.docker_gpu import DockerGpuSandboxProvider
from hodos.sandbox.native import NativeSandboxProvider
from hodos.sandbox.protocol import SandboxProvider, SandboxRunResult


def resolve_sandbox_provider(
    mode: str = "auto",
    *,
    docker_image: str = "hodos-deep:latest",
    use_macos_seatbelt: bool = False,
    allow_fallback: bool = True,
) -> SandboxProvider:
    """Resolve platform-appropriate SandboxProvider (Mac MPS & Win 4090D native; Linux/WSL2 optional GPU Docker)."""
    m = str(mode or "auto").strip().lower()
    if m in {"auto", "native"}:
        return NativeSandboxProvider(use_macos_seatbelt=use_macos_seatbelt)
    if m in {"docker", "docker_gpu"}:
        prov = DockerGpuSandboxProvider(image=docker_image)
        ok, msg = prov.validate()
        if ok:
            return prov
        if allow_fallback:
            warnings.warn(f"DockerGpuSandboxProvider unavailable ({msg}); falling back to NativeSandboxProvider.", RuntimeWarning)
            return NativeSandboxProvider(use_macos_seatbelt=use_macos_seatbelt)
        raise RuntimeError(msg)
    raise ValueError(f"Unknown sandbox_mode `{mode}`. Expected: auto | native | docker")


__all__ = [
    "DockerGpuSandboxProvider",
    "NativeSandboxProvider",
    "SandboxProvider",
    "SandboxRunResult",
    "resolve_sandbox_provider",
]
