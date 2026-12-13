"""Hodos CLI: init / redteam / run / tree / freeze."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from hodos.freeze.exporter import export_frozen_contract
from hodos.grader.grader import HodosGrader
from hodos.search.explorer import MultiPathExplorer
from hodos.spec import load_search_spec, validate_discovery_bank_and_interlock
from hodos.store import FrontierStore
from hodos.workers.cli_workers import resolve_worker

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        try:
            _s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def _store_path(workdir: Path) -> Path:
    return workdir.resolve() / "frontier.sqlite"


def _spec_copy_path(workdir: Path) -> Path:
    return workdir.resolve() / "search_spec_path.txt"


def _load_workdir_spec(workdir: Path):
    p = _spec_copy_path(workdir)
    if not p.is_file():
        raise FileNotFoundError(f"Workdir not initialized (missing {p}). Run `hodos init` first.")
    return load_search_spec(p.read_text(encoding="utf-8").strip())


def cmd_init(args: argparse.Namespace) -> int:
    spec = load_search_spec(args.spec)
    interlock = validate_discovery_bank_and_interlock(spec)
    workdir = Path(args.workdir).resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    _spec_copy_path(workdir).write_text(str(Path(args.spec).resolve()), encoding="utf-8")

    store = FrontierStore(_store_path(workdir))
    store.set_meta("study_name", spec.study_name)
    store.set_meta("interlock", interlock)

    print(json.dumps({"status": "INITIALIZED", "workdir": str(workdir), "interlock": interlock}, indent=2, ensure_ascii=False))
    return 0


def cmd_redteam(args: argparse.Namespace) -> int:
    workdir = Path(args.workdir).resolve()
    spec = _load_workdir_spec(workdir)
    grader = HodosGrader(spec, workdir / "private_receipts" / "redteam")
    report = grader.run_redteam_suite()
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["status"] == "HODOS_REDTEAM_PASS" else 2


def cmd_run(args: argparse.Namespace) -> int:
    workdir = Path(args.workdir).resolve()
    spec = _load_workdir_spec(workdir)
    validate_discovery_bank_and_interlock(spec)
    store = FrontierStore(_store_path(workdir))
    grader = HodosGrader(spec, workdir / "private_receipts")
    worker = resolve_worker(args.worker, model=args.model or "", command_override=args.worker_cmd or "")
    explorer = MultiPathExplorer(spec=spec, store=store, grader=grader, worker=worker, workdir=workdir)

    if not args.quiet:
        print(
            f"[Hodos] Study={spec.study_name} | worker={worker.name} | max_evals={min(args.max_evals or spec.max_evals, spec.max_evals)}",
            flush=True,
        )
    summary = explorer.run(max_evals=args.max_evals, quiet=args.quiet)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def cmd_tree(args: argparse.Namespace) -> int:
    workdir = Path(args.workdir).resolve()
    store = FrontierStore(_store_path(workdir))
    rows = store.list_nodes_with_evals()
    pareto = store.compute_two_track_pareto()

    print(f"=== Hodos Frontier Summary ({store.get_meta('study_name')}) ===")
    print(f"Total nodes: {len(rows)} | Real evaluations: {store.count_real_evaluations()}\n")
    hdr = f"{'Node':5s} {'Parent':6s} {'Status':26s} {'Modalities':28s} {'Model':34s} {'AUC':7s} {'Brier':7s} {'EPV':6s} {'Cost':5s} {'Nov':5s} {'Utility':8s}"
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        mods = "+".join(r["modalities"])
        model = f"{r['backbone_family']}+{r['fusion_head']}"
        auc = f"{r['auroc']:.4f}" if r.get("auroc") is not None else "  -   "
        brier = f"{r['brier_score']:.4f}" if r.get("brier_score") is not None else "  -   "
        epv = f"{r['epv']:.1f}" if r.get("epv") is not None else "  - "
        cost = f"{r['modality_cost']:.2f}" if r.get("modality_cost") is not None else "  - "
        nov = f"{r['novelty_score']:.2f}" if r.get("novelty_score") is not None else "  - "
        util = f"{r['utility_score']:+.2f}" if r.get("utility_score") is not None and r.get("hard_gates_passed") else "   -   "
        print(
            f"{r['node_id']:5s} {(r['parent_id'] or 'root'):6s} {r['status'][:26]:26s} "
            f"{mods[:28]:28s} {model[:34]:34s} {auc:7s} {brier:7s} {epv:6s} {cost:5s} {nov:5s} {util:8s}"
        )

    print("\n=== Two-Track Pareto Champions (Human Selection Required Before Freeze) ===")
    t1 = pareto.get("reliable_anchor")
    t2 = pareto.get("frontier_champion")
    if t1:
        print(
            f"  [Track 1 · Most-Reliable Anchor]   {t1['node_id']} | {'+'.join(t1['modalities'])} | "
            f"{t1['backbone_family']}+{t1['fusion_head']} | AUC={t1['auroc']:.4f}, Brier={t1['brier_score']:.4f}, "
            f"CalSlope={t1['cal_slope']}, EPV={t1['epv']} ({t1['epv_tier']}), Cost={t1['modality_cost']}"
        )
    if t2:
        print(
            f"  [Track 2 · High-Novelty Frontier]  {t2['node_id']} | {'+'.join(t2['modalities'])} | "
            f"{t2['backbone_family']}+{t2['fusion_head']} | AUC={t2['auroc']:.4f} (dAUC={t2['d_auroc']:+.4f}), "
            f"Brier={t2['brier_score']:.4f}, EPV={t2['epv']} ({t2['epv_tier']}), Nov={t2['novelty_score']}"
        )
    return 0


def cmd_freeze(args: argparse.Namespace) -> int:
    workdir = Path(args.workdir).resolve()
    spec = _load_workdir_spec(workdir)
    store = FrontierStore(_store_path(workdir))
    res = export_frozen_contract(
        spec=spec,
        store=store,
        node_id=args.node,
        out_container_dir=Path(args.out),
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="hodos", description="Hodos: Evidence-gated multimodal discovery harness")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init", help="Initialize workspace and validate Discovery/Confirmation interlock")
    p_init.add_argument("--spec", required=True, help="Path to search_spec.yaml")
    p_init.add_argument("--workdir", required=True, help="Run output directory")
    p_init.set_defaults(func=cmd_init)

    p_rt = sub.add_parser("redteam", help="Run 5 adversarial anti-cheat & isolation probes")
    p_rt.add_argument("--workdir", required=True)
    p_rt.set_defaults(func=cmd_redteam)

    p_run = sub.add_parser("run", help="Run bounded multi-path exploration on Discovery bank")
    p_run.add_argument("--workdir", required=True)
    p_run.add_argument("--worker", default="template", help="template | dsh | codex | claude | opencode")
    p_run.add_argument("--model", default="", help="Optional model override for CLI worker")
    p_run.add_argument("--worker-cmd", default="", help="Optional executable path override for CLI worker")
    p_run.add_argument("--max-evals", type=int, default=None, help="Override max real evaluations (capped by E regime)")
    p_run.add_argument("--quiet", action="store_true")
    p_run.set_defaults(func=cmd_run)

    p_tree = sub.add_parser("tree", help="Print exploration table and Two-Track Pareto Champions")
    p_tree.add_argument("--workdir", required=True)
    p_tree.set_defaults(func=cmd_tree)

    p_frz = sub.add_parser("freeze", help="Export selected node to research-kit frozen CONTRACT.json container")
    p_frz.add_argument("--workdir", required=True)
    p_frz.add_argument("--node", required=True, help="Selected node_id (e.g. n005)")
    p_frz.add_argument("--out", required=True, help="Target experiment container directory")
    p_frz.set_defaults(func=cmd_freeze)

    args = ap.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
