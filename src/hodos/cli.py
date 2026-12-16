"""Hodos v1.0 CLI: init / redteam / run / grind / check-local / tree / freeze / confirm."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from hodos.confirm.verifier import run_single_reveal_confirmation
from hodos.freeze.exporter import export_frozen_contract
from hodos.grader.grader import HodosGrader
from hodos.sandbox import resolve_sandbox_provider
from hodos.search.ceiling import compute_ceiling_status
from hodos.search.explorer import MultiPathExplorer
from hodos.search.grinder import DeepGrindOrchestrator, resolve_grind_agent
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


def _spec_ptr_path(workdir: Path) -> Path:
    return workdir.resolve() / "search_spec_path.txt"


def _spec_snapshot_path(workdir: Path) -> Path:
    return workdir.resolve() / "search_spec_snapshot.yaml"


def _load_workdir_spec(workdir: Path):
    ptr = _spec_ptr_path(workdir)
    snap = _spec_snapshot_path(workdir)
    if ptr.is_file():
        target = Path(ptr.read_text(encoding="utf-8").strip())
        if target.is_file():
            return load_search_spec(target)
    if snap.is_file():
        return load_search_spec(snap)
    raise FileNotFoundError(f"Workdir not initialized (missing {ptr}). Run `hodos init` first.")


def cmd_init(args: argparse.Namespace) -> int:
    spec_src = Path(args.spec).resolve()
    spec = load_search_spec(spec_src)
    interlock = validate_discovery_bank_and_interlock(spec)
    workdir = Path(args.workdir).resolve()
    db_file = _store_path(workdir)

    if db_file.is_file() and not getattr(args, "force", False):
        existing_store = FrontierStore(db_file)
        existing_study = existing_store.get_meta("study_name")
        if existing_store.list_nodes_with_evals() and existing_study and existing_study != spec.study_name:
            raise RuntimeError(
                f"Workdir `{workdir}` already contains nodes for study `{existing_study}`. "
                "Use a fresh workdir or pass `--force`."
            )

    workdir.mkdir(parents=True, exist_ok=True)
    _spec_ptr_path(workdir).write_text(str(spec_src), encoding="utf-8")
    shutil.copy2(spec_src, _spec_snapshot_path(workdir))

    store = FrontierStore(db_file)
    store.set_meta("study_name", spec.study_name)
    store.set_meta("interlock", interlock)

    print(json.dumps({"status": "INITIALIZED", "workdir": str(workdir), "interlock": interlock}, indent=2, ensure_ascii=False))
    return 0


def cmd_redteam(args: argparse.Namespace) -> int:
    workdir = Path(args.workdir).resolve()
    spec = _load_workdir_spec(workdir)
    validate_discovery_bank_and_interlock(spec)
    grader = HodosGrader(spec, workdir / "private_receipts" / "redteam")
    report = grader.run_redteam_suite()
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["status"] == "HODOS_REDTEAM_PASS" else 2


def cmd_run(args: argparse.Namespace) -> int:
    workdir = Path(args.workdir).resolve()
    spec = _load_workdir_spec(workdir)
    validate_discovery_bank_and_interlock(spec)
    store = FrontierStore(_store_path(workdir))
    sb_mode = getattr(args, "sandbox", "") or spec.sandbox_mode
    sandbox = resolve_sandbox_provider(sb_mode, docker_image=spec.docker_image)
    grader = HodosGrader(spec, workdir / "private_receipts", sandbox_provider=sandbox)
    worker = resolve_worker(
        args.worker,
        model=args.model or "",
        command_override=args.worker_cmd or "",
        spec=spec,
        n_samples=grader.n_samples,
        n_events=grader.n_events,
    )
    explorer = MultiPathExplorer(spec=spec, store=store, grader=grader, worker=worker, workdir=workdir)

    if not args.quiet:
        print(
            f"[Hodos] Study={spec.study_name} | endpoint={spec.endpoint_type} | tier={spec.execution_tier} "
            f"| sandbox={sandbox.name} | worker={worker.name} "
            f"| max_evals={min(args.max_evals or spec.max_evals, spec.max_evals)}",
            flush=True,
        )
    summary = explorer.run(max_evals=args.max_evals, quiet=args.quiet)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def cmd_grind(args: argparse.Namespace) -> int:
    workdir = Path(args.workdir).resolve()
    spec = _load_workdir_spec(workdir)
    validate_discovery_bank_and_interlock(spec)
    store = FrontierStore(_store_path(workdir))
    sb_mode = getattr(args, "sandbox", "") or spec.sandbox_mode
    sandbox = resolve_sandbox_provider(sb_mode, docker_image=spec.docker_image)
    grader = HodosGrader(spec, workdir / "private_receipts", sandbox_provider=sandbox)
    agent = resolve_grind_agent(args.worker, model=args.model or "", command_override=args.worker_cmd or "")
    mods = [m.strip() for m in args.modalities.split(",") if m.strip()] if args.modalities else None
    orch = DeepGrindOrchestrator(spec=spec, store=store, grader=grader, workdir=workdir, modalities=mods, agent=agent)
    res = orch.run_grind(
        n_lanes=int(args.lanes),
        n_sprints=int(args.sprints),
        sprint_budget=int(args.sprint_budget),
        fast_screen_folds=int(args.fast_screen_folds),
        run_ablations=not bool(args.no_ablations),
        quiet=bool(args.quiet),
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


def cmd_check_local(args: argparse.Namespace) -> int:
    workdir = Path(args.workdir).resolve()
    spec = _load_workdir_spec(workdir)
    validate_discovery_bank_and_interlock(spec)
    store = FrontierStore(_store_path(workdir))
    sb_mode = getattr(args, "sandbox", "") or spec.sandbox_mode
    sandbox = resolve_sandbox_provider(sb_mode, docker_image=spec.docker_image)
    grader = HodosGrader(spec, workdir / "private_receipts", sandbox_provider=sandbox)
    mods = [m.strip() for m in args.modalities.split(",") if m.strip()] if args.modalities else None
    orch = DeepGrindOrchestrator(spec=spec, store=store, grader=grader, workdir=workdir, modalities=mods)
    from hodos.workspace.worktree import create_lane_worktree

    create_lane_worktree(orch.seed_repo_dir, orch.lanes_dir / args.lane, args.lane)
    ok, msg = orch.check_local(args.lane)
    print(json.dumps({"ok": ok, "lane": args.lane, "message": msg, "real_budget_spent": 0}, indent=2, ensure_ascii=False))
    return 0 if ok else 2


def cmd_tree(args: argparse.Namespace) -> int:
    workdir = Path(args.workdir).resolve()
    db_file = _store_path(workdir)
    if not db_file.is_file():
        raise FileNotFoundError(f"No initialized Hodos frontier database at {db_file}. Run `hodos init` first.")

    try:
        spec = _load_workdir_spec(workdir)
    except FileNotFoundError:
        spec = None

    store = FrontierStore(db_file)
    rows = store.list_nodes_with_evals()
    pareto = store.compute_two_track_pareto(
        brier_se_mult=spec.parsimony_brier_se_mult if spec else 1.0,
        brier_abs_tol=spec.parsimony_abs_tol if spec else 0.0018,
        max_auc_drop=spec.parsimony_max_auc_drop if spec else 0.015,
    )

    disc_col = "AUC" if (spec is None or spec.endpoint_type == "binary") else "C-idx"
    print(f"=== Hodos Frontier Summary ({store.get_meta('study_name')}) ===")
    print(f"Total nodes: {len(rows)} | Real evaluations: {store.count_real_evaluations()} | 1-SE Brier tol: {pareto.get('brier_non_inferiority_tol')}\n")
    hdr = f"{'Node':5s} {'Tier':4s} {'Parent':6s} {'Axis':16s} {'Status':24s} {'Modalities':24s} {'Model':32s} {disc_col:7s} {'Brier':7s} {'EPV':6s} {'Cost':5s} {'Nov':5s} {'Utility':8s}"
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        mods = "+".join(r["modalities"])
        model = f"{r['backbone_family']}+{r['fusion_head']}"
        tier = str(r.get("execution_tier") or "l1").upper()
        axis = str(r.get("expansion_axis") or "seed")
        auc = f"{r['auroc']:.4f}" if r.get("auroc") is not None else "  -   "
        brier = f"{r['brier_score']:.4f}" if r.get("brier_score") is not None else "  -   "
        epv = f"{r['epv']:.1f}" if r.get("epv") is not None else "  - "
        cost = f"{r['modality_cost']:.2f}" if r.get("modality_cost") is not None else "  - "
        nov = f"{r['novelty_score']:.2f}" if r.get("novelty_score") is not None else "  - "
        util = f"{r['utility_score']:+.2f}" if r.get("utility_score") is not None and r.get("hard_gates_passed") else "   -   "
        print(
            f"{r['node_id']:5s} {tier:4s} {(r['parent_id'] or 'root'):6s} {axis[:16]:16s} {r['status'][:24]:24s} "
            f"{mods[:24]:24s} {model[:32]:32s} {auc:7s} {brier:7s} {epv:6s} {cost:5s} {nov:5s} {util:8s}"
        )

    print("\n=== Two-Track Pareto Champions (Human Selection Required Before Freeze) ===")
    t1 = pareto.get("reliable_anchor")
    t2 = pareto.get("frontier_champion")
    if t1:
        t1_auc = f"{t1['auroc']:.4f}" if t1.get("auroc") is not None else "-"
        t1_brier = f"{t1['brier_score']:.4f}" if t1.get("brier_score") is not None else "-"
        print(
            f"  [Track 1 · Parsimonious Anchor]    {t1['node_id']} | {'+'.join(t1['modalities'])} | "
            f"{t1['backbone_family']}+{t1['fusion_head']} | {disc_col}={t1_auc}, Brier={t1_brier}, "
            f"CalSlope={t1.get('cal_slope')}, EPV={t1.get('epv')} ({t1.get('epv_tier')}), Cost={t1.get('modality_cost')}"
        )
    if t2:
        t2_auc = f"{t2['auroc']:.4f}" if t2.get("auroc") is not None else "-"
        t2_dauc = f"{t2['d_auroc']:+.4f}" if t2.get("d_auroc") is not None else "-"
        t2_brier = f"{t2['brier_score']:.4f}" if t2.get("brier_score") is not None else "-"
        print(
            f"  [Track 2 · High-Novelty Frontier]  {t2['node_id']} | {'+'.join(t2['modalities'])} | "
            f"{t2['backbone_family']}+{t2['fusion_head']} | {disc_col}={t2_auc} (d={t2_dauc}), "
            f"Brier={t2_brier}, EPV={t2.get('epv')} ({t2.get('epv_tier')}), Cost={t2.get('modality_cost')}, Nov={t2.get('novelty_score')}"
        )

    ceiling = store.get_meta("ceiling_status")
    if ceiling is None and spec is not None:
        ceiling = compute_ceiling_status(spec=spec, store=store, private_receipts_dir=workdir / "private_receipts")
    if ceiling:
        cf = ceiling.get("cross_family_convergence") or {}
        knn = ceiling.get("knn_ber_audit") or {}
        print("\n=== Data Ceiling & Stopping Monitor ===")
        print(
            f"  [{ceiling.get('status')}] Δ_MDE(80% power)={ceiling.get('delta_mde_80pct_power')} | "
            f"Families={cf.get('n_distinct_families')} (min_rho={cf.get('min_spearman_corr')}, ens_gain={cf.get('ensemble_residual_gain')}) | "
            f"kNN_BER_floor={knn.get('knn_ber_lower_bound')}"
        )
        print(f"  Recommendation: {ceiling.get('reason')}")
    return 0


def cmd_freeze(args: argparse.Namespace) -> int:
    workdir = Path(args.workdir).resolve()
    spec = _load_workdir_spec(workdir)
    validate_discovery_bank_and_interlock(spec)
    store = FrontierStore(_store_path(workdir))
    res = export_frozen_contract(
        spec=spec,
        store=store,
        node_id=args.node,
        out_container_dir=Path(args.out),
        require_clean_git=bool(args.require_clean_git),
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


def cmd_confirm(args: argparse.Namespace) -> int:
    workdir = Path(args.workdir).resolve()
    spec = _load_workdir_spec(workdir)
    validate_discovery_bank_and_interlock(spec)
    store = FrontierStore(_store_path(workdir))
    sb_mode = getattr(args, "sandbox", "") or spec.sandbox_mode
    sandbox = resolve_sandbox_provider(sb_mode, docker_image=spec.docker_image)
    res = run_single_reveal_confirmation(
        spec=spec,
        store=store,
        workdir=workdir,
        container_dir=Path(args.container),
        n_boot=int(args.n_boot),
        seed=int(args.seed),
        sandbox_provider=sandbox,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="hodos", description="Hodos v1.0: Evidence-gated multimodal discovery, deep grinding & single-reveal confirmation harness")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init", help="Initialize workspace and validate Discovery/Confirmation interlock")
    p_init.add_argument("--spec", required=True, help="Path to search_spec.yaml")
    p_init.add_argument("--workdir", required=True, help="Run output directory")
    p_init.add_argument("--force", action="store_true", help="Allow re-initializing an existing workdir")
    p_init.set_defaults(func=cmd_init)

    p_rt = sub.add_parser("redteam", help="Run 8 adversarial anti-cheat, bundle-filtering, AST & DoF probes")
    p_rt.add_argument("--workdir", required=True)
    p_rt.set_defaults(func=cmd_redteam)

    p_run = sub.add_parser("run", help="Run bounded multi-path exploration on Discovery bank (L1/L2)")
    p_run.add_argument("--workdir", required=True)
    p_run.add_argument("--worker", default="template", help="template | torch_mil | dsh | codex | claude | opencode")
    p_run.add_argument("--model", default="", help="Optional model override for CLI worker")
    p_run.add_argument("--worker-cmd", default="", help="Optional executable path override for CLI worker")
    p_run.add_argument("--max-evals", type=int, default=None, help="Override max real evaluations (capped by E regime)")
    p_run.add_argument("--sandbox", default="", help="Sandbox backend override: auto | native | docker")
    p_run.add_argument("--quiet", action="store_true")
    p_run.set_defaults(func=cmd_run)

    p_gr = sub.add_parser("grind", help="Run L3 multi-file git worktree deep grinding sprints")
    p_gr.add_argument("--workdir", required=True)
    p_gr.add_argument("--lanes", type=int, default=1, help="Number of isolated worktree lanes (1..3)")
    p_gr.add_argument("--sprints", type=int, default=1, help="Number of structured sprints per lane")
    p_gr.add_argument("--sprint-budget", type=int, default=3, help="Steps per structural commitment sprint (default: 3)")
    p_gr.add_argument("--fast-screen-folds", type=int, default=0, help="Optional 2-fold fast-screen for slow 3D runs (1:1 audited)")
    p_gr.add_argument("--modalities", default="", help="Optional comma-separated modality subset for grinding")
    p_gr.add_argument("--worker", default="builtin", help="builtin | codex | claude | dsh | opencode")
    p_gr.add_argument("--model", default="", help="Optional model override for CLI grind agent")
    p_gr.add_argument("--worker-cmd", default="", help="Optional executable path override")
    p_gr.add_argument("--no-ablations", action="store_true", help="Skip MLE-STAR single-fold component ablation probes")
    p_gr.add_argument("--sandbox", default="", help="Sandbox backend override: auto | native | docker")
    p_gr.add_argument("--quiet", action="store_true")
    p_gr.set_defaults(func=cmd_grind)

    p_cl = sub.add_parser("check-local", help="Run zero-budget synthetic preflight on an L3 lane worktree")
    p_cl.add_argument("--workdir", required=True)
    p_cl.add_argument("--lane", default="lane_repr", help="Lane ID (lane_repr | lane_arch | lane_obj)")
    p_cl.add_argument("--modalities", default="", help="Optional comma-separated modality subset")
    p_cl.add_argument("--sandbox", default="", help="Sandbox backend override: auto | native | docker")
    p_cl.set_defaults(func=cmd_check_local)

    p_tree = sub.add_parser("tree", help="Print exploration table and 1-SE Two-Track Pareto Champions")
    p_tree.add_argument("--workdir", required=True)
    p_tree.set_defaults(func=cmd_tree)

    p_frz = sub.add_parser("freeze", help="Export selected node + comparators to Kanon CONTRACT.json & DECISION_BRIEF.md")
    p_frz.add_argument("--workdir", required=True)
    p_frz.add_argument("--node", required=True, help="Selected node_id (e.g. n005)")
    p_frz.add_argument("--out", required=True, help="Target experiment container directory")
    p_frz.add_argument("--require-clean-git", action="store_true", help="Fail closed if Hodos or Kanon git working tree is dirty")
    p_frz.set_defaults(func=cmd_freeze)

    p_cnf = sub.add_parser("confirm", help="Run tamper-evident single-reveal evaluation on Locked Confirmation pool")
    p_cnf.add_argument("--workdir", required=True, help="Hodos run workdir")
    p_cnf.add_argument("--container", required=True, help="Frozen experiment container exported by `hodos freeze`")
    p_cnf.add_argument("--n-boot", type=int, default=2000, help="Subject-cluster bootstrap iterations (default: 2000)")
    p_cnf.add_argument("--seed", type=int, default=20261216, help="Deterministic bootstrap & permutation seed")
    p_cnf.add_argument("--sandbox", default="", help="Sandbox backend override: auto | native | docker")
    p_cnf.set_defaults(func=cmd_confirm)

    args = ap.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
