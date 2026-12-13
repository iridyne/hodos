"""Multi-path priority explorer with paired incremental pruning and structural novelty rejection."""

from __future__ import annotations

import heapq
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from hodos.grader.grader import HodosGrader
from hodos.search.novelty import canonical_spec_signature, check_structural_novelty
from hodos.spec import SearchSpec
from hodos.store import FrontierStore
from hodos.workers.base import BaseWorker, NodeBrief


@dataclass(order=True)
class _QueuedProposal:
    neg_priority: float
    seq: int
    payload: dict[str, Any] = field(compare=False)


class MultiPathExplorer:
    """Explores modality subsets x backbones x fusions x missingness with paired incremental pruning."""

    def __init__(
        self,
        *,
        spec: SearchSpec,
        store: FrontierStore,
        grader: HodosGrader,
        worker: BaseWorker,
        workdir: Path,
    ) -> None:
        self.spec = spec
        self.store = store
        self.grader = grader
        self.worker = worker
        self.workdir = workdir.resolve()
        self.candidates_dir = self.workdir / "candidates"
        self.candidates_dir.mkdir(parents=True, exist_ok=True)
        self.catalog = (
            yaml.safe_load(spec.catalog_path.read_text(encoding="utf-8"))
            if spec.catalog_path.is_file()
            else {}
        )
        self._seq = 0
        self._node_counter = len(store.list_nodes_with_evals())

    def _next_node_id(self) -> str:
        self._node_counter += 1
        return f"n{self._node_counter:03d}"

    def _catalog_novelty(self, backbone: str, fusion: str, missingness: str, modalities: list[str]) -> float:
        b_w = float(self.catalog.get("backbones", {}).get(backbone, {}).get("novelty_weight", 0.25))
        f_w = float(self.catalog.get("fusion_heads", {}).get(fusion, {}).get("novelty_weight", 0.20))
        m_w = float(self.catalog.get("missingness_policies", {}).get(missingness, {}).get("novelty_weight", 0.10))
        mod_w = min(0.30, 0.10 * max(0, len(modalities) - 1))
        return round(min(1.0, 0.40 * b_w + 0.35 * f_w + 0.15 * m_w + mod_w), 4)

    def _seed_initial_queue(self) -> list[_QueuedProposal]:
        q: list[_QueuedProposal] = []
        anchor = self.spec.anchor_modality()
        all_mods = [m.name for m in self.spec.modalities]
        tpol = self.spec.temporal_policies[0]
        mpol = self.spec.allowed_missingness[0]
        b0 = self.spec.allowed_backbones[0]

        # 1. Always evaluate the single-modality anchor incumbent first (highest priority)
        self._push(
            q,
            priority=1000.0,
            payload={
                "parent_id": None,
                "modalities": [anchor],
                "temporal_policy": tpol,
                "backbone_family": b0,
                "fusion_head": "none",
                "missingness_policy": mpol,
                "is_incumbent": True,
            },
        )

        # 2. Evaluate other individual modalities (unimodal comparators, required by research-kit!)
        for idx, m in enumerate(all_mods):
            if m == anchor:
                continue
            self._push(
                q,
                priority=800.0 - idx * 10.0,
                payload={
                    "parent_id": None,
                    "modalities": [m],
                    "temporal_policy": tpol,
                    "backbone_family": b0,
                    "fusion_head": "none",
                    "missingness_policy": mpol,
                    "is_incumbent": False,
                },
            )
        return q

    def _push(self, q: list[_QueuedProposal], priority: float, payload: dict[str, Any]) -> None:
        self._seq += 1
        heapq.heappush(q, _QueuedProposal(neg_priority=-priority, seq=self._seq, payload=payload))

    def _expand_from_evaluated_node(
        self,
        q: list[_QueuedProposal],
        node_id: str,
        payload: dict[str, Any],
        eval_rec: dict[str, Any],
    ) -> None:
        if not eval_rec.get("hard_gates_passed"):
            return

        cur_mods = sorted(payload["modalities"])
        all_mods = [m.name for m in self.spec.modalities]
        remaining_mods = [m for m in all_mods if m not in cur_mods]
        base_prio = float(eval_rec.get("composite_priority") or 0.0)

        # Paired incremental pruning check: if adding a modality failed to beat parent, prune this stem!
        parent_cmp = eval_rec.get("details", {}).get("parent_comparison", {})
        if len(cur_mods) >= 2 and parent_cmp:
            p_dll = float(parent_cmp.get("parent_d_log_loss", 0.0))
            p_dauc = float(parent_cmp.get("parent_d_auroc", 0.0))
            p_qwin = float(parent_cmp.get("parent_q_fold_win", 0.5))
            if (p_dll <= 0.0 and p_dauc <= 0.001) or p_qwin < self.spec.paired_min_fold_win_rate:
                self.store.update_node(
                    node_id,
                    status="PRUNED_NO_INCREMENTAL_GAIN",
                    status_reason=(
                        f"vs parent {parent_cmp.get('parent_node_id')}: "
                        f"dLL={p_dll:+.4f}, dAUC={p_dauc:+.4f}, q_win={p_qwin:.2f}"
                    ),
                )
                return

        # Expansion Axis A: Add next modality (k -> k+1) with allowed multimodal fusion heads
        for next_m in remaining_mods:
            next_mods = sorted(cur_mods + [next_m])
            cost_m = self.spec.modality_cost(next_mods)
            for f_idx, fusion in enumerate(self.spec.allowed_fusions):
                if fusion == "none":
                    continue
                self._push(
                    q,
                    priority=base_prio + 120.0 - 10.0 * cost_m - 2.0 * f_idx,
                    payload={
                        "parent_id": node_id,
                        "modalities": next_mods,
                        "temporal_policy": payload["temporal_policy"],
                        "backbone_family": payload["backbone_family"],
                        "fusion_head": fusion,
                        "missingness_policy": payload["missingness_policy"],
                        "is_incumbent": False,
                    },
                )

        # Expansion Axis B: Try alternative backbones on promising modality set
        for b_idx, bb in enumerate(self.spec.allowed_backbones):
            if bb == payload["backbone_family"]:
                continue
            self._push(
                q,
                priority=base_prio + 40.0 - 3.0 * b_idx,
                payload={
                    "parent_id": node_id,
                    "modalities": cur_mods,
                    "temporal_policy": payload["temporal_policy"],
                    "backbone_family": bb,
                    "fusion_head": payload["fusion_head"],
                    "missingness_policy": payload["missingness_policy"],
                    "is_incumbent": False,
                },
            )

        # Expansion Axis C: Try alternative fusion / missingness on multimodal nodes
        if len(cur_mods) >= 2:
            for fusion in self.spec.allowed_fusions:
                if fusion == payload["fusion_head"] or fusion == "none":
                    continue
                self._push(
                    q,
                    priority=base_prio + 35.0,
                    payload={
                        "parent_id": node_id,
                        "modalities": cur_mods,
                        "temporal_policy": payload["temporal_policy"],
                        "backbone_family": payload["backbone_family"],
                        "fusion_head": fusion,
                        "missingness_policy": payload["missingness_policy"],
                        "is_incumbent": False,
                    },
                )
            for mpol in self.spec.allowed_missingness:
                if mpol == payload["missingness_policy"]:
                    continue
                self._push(
                    q,
                    priority=base_prio + 20.0,
                    payload={
                        "parent_id": node_id,
                        "modalities": cur_mods,
                        "temporal_policy": payload["temporal_policy"],
                        "backbone_family": payload["backbone_family"],
                        "fusion_head": payload["fusion_head"],
                        "missingness_policy": mpol,
                        "is_incumbent": False,
                    },
                )

    def run(self, max_evals: int | None = None, quiet: bool = False) -> dict[str, Any]:
        t0 = time.time()
        cap_evals = min(max_evals, self.spec.max_evals) if max_evals is not None else self.spec.max_evals
        deadline = t0 + self.spec.max_wall_minutes * 60.0

        queue = self._seed_initial_queue()
        seen_specs, existing_asts = self.store.get_explored_signatures()

        # Re-hydrate incumbent / expansion queue if resuming an existing run
        existing_nodes = self.store.list_nodes_with_evals()
        if existing_nodes:
            for row in existing_nodes:
                if row.get("hard_gates_passed") == 1:
                    self._expand_from_evaluated_node(
                        queue,
                        row["node_id"],
                        {
                            "modalities": row["modalities"],
                            "temporal_policy": row["temporal_policy"],
                            "backbone_family": row["backbone_family"],
                            "fusion_head": row["fusion_head"],
                            "missingness_policy": row["missingness_policy"],
                        },
                        {
                            "hard_gates_passed": True,
                            "composite_priority": row.get("composite_priority") or 0.0,
                            "details": {},
                        },
                    )

        rejected_dups = 0
        worker_errors = 0
        evals_this_run = 0

        while queue:
            total_evals = self.store.count_real_evaluations()
            if total_evals >= cap_evals:
                break
            if time.time() >= deadline:
                break

            item = heapq.heappop(queue)
            p = item.payload
            spec_sig = canonical_spec_signature(
                p["modalities"],
                p["temporal_policy"],
                p["backbone_family"],
                p["fusion_head"],
                p["missingness_policy"],
            )
            if spec_sig in seen_specs:
                continue
            seen_specs.add(spec_sig)

            node_id = self._next_node_id()
            self.store.add_node(
                node_id=node_id,
                parent_id=p["parent_id"],
                modalities=p["modalities"],
                temporal_policy=p["temporal_policy"],
                backbone_family=p["backbone_family"],
                fusion_head=p["fusion_head"],
                missingness_policy=p["missingness_policy"],
                spec_signature=spec_sig,
                status="PROPOSING",
                priority_score=-item.neg_priority,
            )

            parent_row = self.store.get_node(p["parent_id"]) if p["parent_id"] else None
            brief = NodeBrief(
                node_id=node_id,
                parent_id=p["parent_id"],
                study_name=self.spec.study_name,
                clinical_question=self.spec.clinical_question,
                primary_endpoint=self.spec.primary_endpoint,
                modalities=p["modalities"],
                anchor_modality=self.spec.anchor_modality(),
                temporal_policy=p["temporal_policy"],
                backbone_family=p["backbone_family"],
                fusion_head=p["fusion_head"],
                missingness_policy=p["missingness_policy"],
                parent_candidate_path=Path(parent_row["candidate_path"])
                if parent_row and parent_row.get("candidate_path")
                else None,
                parent_summary={
                    "auroc": parent_row.get("auroc"),
                    "brier_score": parent_row.get("brier_score"),
                    "log_loss": parent_row.get("log_loss"),
                }
                if parent_row
                else {},
            )

            node_dir = self.candidates_dir / node_id
            try:
                artifact = self.worker.propose(brief, node_dir)
            except Exception as exc:
                worker_errors += 1
                self.store.update_node(
                    node_id,
                    status="WORKER_ERROR",
                    worker_name=self.worker.name,
                    status_reason=f"{type(exc).__name__}: {str(exc)[:240]}",
                )
                continue

            # Structural Novelty Gate BEFORE consuming Grader budget
            spec_tokens = {
                f"MOD:{','.join(sorted(p['modalities']))}",
                f"BB:{p['backbone_family']}",
                f"FUS:{p['fusion_head']}",
                f"MISS:{p['missingness_policy']}",
                f"TEMP:{p['temporal_policy']}",
            }
            nov = check_structural_novelty(
                source_code=artifact.source_code,
                spec_tokens=spec_tokens,
                existing_ast_signatures=existing_asts,
                min_distance=self.spec.novelty_min_distance,
            )
            if not nov.accepted:
                rejected_dups += 1
                self.store.update_node(
                    node_id,
                    status="REJECTED_DUPLICATE",
                    worker_name=artifact.worker_name,
                    candidate_path=str(artifact.candidate_path),
                    ast_signature=nov.ast_signature,
                    novelty_score=nov.min_distance,
                    status_reason=nov.reason,
                )
                continue

            cat_nov = self._catalog_novelty(
                p["backbone_family"], p["fusion_head"], p["missingness_policy"], p["modalities"]
            )
            combined_nov = round(0.5 * nov.min_distance + 0.5 * cat_nov, 4)
            existing_asts.append((node_id, nov.ast_signature))

            self.store.update_node(
                node_id,
                status="EVALUATING",
                worker_name=artifact.worker_name,
                candidate_path=str(artifact.candidate_path),
                ast_signature=nov.ast_signature,
                novelty_score=combined_nov,
            )

            eval_rec = self.grader.evaluate(
                node_id=node_id,
                candidate_path=artifact.candidate_path,
                declared_modalities=p["modalities"],
                novelty_score=combined_nov,
                parent_node_id=p["parent_id"],
                is_incumbent=bool(p.get("is_incumbent")),
            )
            self.store.record_evaluation(node_id, eval_rec)
            evals_this_run += 1

            if eval_rec["hard_gates_passed"]:
                self.store.update_node(
                    node_id,
                    status="PASSED",
                    status_reason="all_hard_gates_pass",
                    priority_score=eval_rec["composite_priority"],
                )
                if not quiet:
                    print(
                        f"  [{node_id}] PASS | mods={','.join(p['modalities'])} | {p['backbone_family']}+{p['fusion_head']} "
                        f"| AUC={eval_rec['auroc']:.4f} (d={eval_rec['d_auroc']:+.4f}) | Brier={eval_rec['brier_score']:.4f} "
                        f"| EPV={eval_rec['epv']:.1f}({eval_rec['epv_tier']}) | Nov={combined_nov:.2f} | U={eval_rec['utility_score']:+.2f}",
                        flush=True,
                    )
                self._expand_from_evaluated_node(queue, node_id, p, eval_rec)
            else:
                self.store.update_node(
                    node_id,
                    status="FAILED_GATE",
                    status_reason=str(eval_rec.get("fail_reason", "unknown")),
                    priority_score=-1e6,
                )
                if not quiet:
                    print(
                        f"  [{node_id}] FAIL | mods={','.join(p['modalities'])} | {p['backbone_family']}+{p['fusion_head']} "
                        f"| {eval_rec.get('fail_reason')}",
                        flush=True,
                    )

        pareto = self.store.compute_two_track_pareto()
        return {
            "evals_this_run": evals_this_run,
            "total_real_evals": self.store.count_real_evaluations(),
            "rejected_duplicates": rejected_dups,
            "worker_errors": worker_errors,
            "elapsed_seconds": round(time.time() - t0, 2),
            "reliable_anchor": pareto["reliable_anchor"]["node_id"] if pareto["reliable_anchor"] else None,
            "frontier_champion": pareto["frontier_champion"]["node_id"] if pareto["frontier_champion"] else None,
        }
