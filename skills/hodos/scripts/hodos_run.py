#!/usr/bin/env python3
"""Self-locating Hodos runner for Agent Skills (stdlib-only launcher, zero PYTHONPATH needed)."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def _bootstrap_hodos_src() -> None:
    bundled = Path(__file__).resolve().parent / "src"
    if (bundled / "hodos" / "cli.py").is_file():
        sys.path.insert(0, str(bundled))
        return

    env_src = os.environ.get("HODOS_SRC", "").strip()
    candidates: list[Path] = []
    if env_src:
        candidates.append(Path(env_src).expanduser())

    here = Path(__file__).resolve()
    # In repo checkout or DSH plugin install: <root>/skills/hodos/scripts/hodos_run.py -> <root>/src
    for ancestor in here.parents:
        src_candidate = ancestor / "src"
        if (src_candidate / "hodos" / "cli.py").is_file():
            candidates.append(src_candidate)
            break

    candidates.extend(
        [
            Path.home() / "Projects" / "hodos" / "src",
            Path.home() / "hodos" / "src",
        ]
    )

    for cand in candidates:
        if (cand / "hodos" / "cli.py").is_file():
            sys.path.insert(0, str(cand))
            return

    try:
        import hodos.cli  # noqa: F401

        return
    except ImportError:
        pass

    sys.stderr.write(
        "Hodos package not found. Install once with:\n"
        "  pip install git+https://github.com/iridyne/hodos.git\n"
    )
    raise SystemExit(2)


def main() -> int:
    _bootstrap_hodos_src()
    try:
        from hodos.cli import main as hodos_main
    except ImportError as exc:
        sys.stderr.write(
            f"Missing Python runtime dependency for Hodos ({exc}). Install core deps with:\n"
            "  pip install numpy scipy scikit-learn pyyaml\n"
            "For L2/L3 GPU deep grinding, optionally install:\n"
            '  pip install "hodos[deep] @ git+https://github.com/iridyne/hodos.git"\n'
        )
        return 2

    return hodos_main(sys.argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
