"""Multi-path priority explorer with UCB axis fairness, confounder steering, zero-budget dry-check, and PaperScout."""

from __future__ import annotations

import heapq
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from hodos.grader.grader import HodosGrader
from hodos.search.ceiling import compute_ceiling_status
from hodos.search.novelty import canonical_spec_signature, check_structural_novelty
from hodos.spec import SearchSpec
from hodos.store import FrontierStore
from hodos.workers.base import BaseWorker, NodeBrief
from hodos.workers.scout import generate_quarantined_scout_proposals, summarize_operator_ttl_telemetry


@dataclass(order=True)
class _QueuedProposal:
    neg_priority: float
    seq: int
    payload: dict[str, Any] = field(compare=False)


class MultiPathExplorer:
    """Explores modality subsets x backbones x fusions x missingness x temporal policies with paired pruning."""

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
        existing = store.list_nodes_with_evals()
        self._node_counter = max(
            (int(str(r["node_id"])[1:]) for r in existing if str(r.get("node_id", "")).startswith("n") and str(r["node_id"])[1:].isdigit()),
            default=0,
        )

        self._modality_shapes: dict[str, list[int]] = {
            m.name: list(self.grader.bank[f"X_{m.name}"].shape) for m in self.spec.modalities
        }
        self._bag_modalities: set[str] = {
            m for m, shp in self._modality_shapes.items() if len(shp) == 3
        }
        self._temporal_pairs = self.spec.temporal_pairs()

    def _next_node_id(self) -> str:
        self._node_counter += 1
        return f"n{self._node_counter:03d}"

    def _is_compatible(self, backbone: str, fusion: str, modalities: list[str]) -> bool:
        ep = self.spec.endpoint_type.strip().lower()
        bb_meta = self.catalog.get("backbones", {}).get(backbone, {})
        fus_meta = self.catalog.get("fusion_heads", {}).get(fusion, {})
        if ep not in bb_meta.get("supports_endpoints", ["binary", "survival", "competing_risk"]):
            return False
        if ep not in fus_meta.get("supports_endpoints", ["binary", "survival", "competing_risk"]):
            return False
        if self.grader.n_events < int(bb_meta.get("min_events", 0)):
            return False
        if len(modalities) < int(fus_meta.get("requires_min_modalities", 1)):
            return False
        if bb_meta.get("requires_bag_modality") and not (set(modalities) & self._bag_modalities):
            return False
        return True

    def _has_active_temporal_pair(self, modalities: list[str]) -> bool:
        mset = set(modalities)
        return any((m in mset and base in mset) for m, base in self._temporal_pairs.items())

    def _catalog_novelty(
        self, backbone: str, fusion: str, missingness: str, temporal_policy: str, modalities: list[str]
    ) -> float:
        b_w = float(self.catalog.get("backbones", {}).get(backbone, {}).get("novelty_weight", 0.25))
        f_w = float(self.catalog.get("fusion_heads", {}).get(fusion, {}).get("novelty_weight", 0.20))
        m_w = float(self.catalog.get("missingness_policies", {}).get(missingness, {}).get("novelty_weight", 0.10))
        t_w = float(self.catalog.get("temporal_policies", {}).get(temporal_policy, {}).get("novelty_weight", 0.0))
        mod_w = min(0.25, 0.08 * max(0, len(modalities) - 1))
        return round(min(1.0, 0.35 * b_w + 0.35 * f_w + 0.12 * m_w + 0.18 * t_w + mod_w), 4)

    def _ucb_axis_bonus(self, axis: str, axis_counts: dict[str, int], total_evals: int) -> float:
        n_ax = axis_counts.get(axis, 0)
        return float(self.spec.ucb_exploration_weight * math.sqrt(math.log(total_evals + 2.0) / (1.0 + n_ax)))

    def _confounder_steering_bonus(
        self, fusion: str, missingness: str, temporal_policy: str, steering_tags: list[str]
    ) -> float:
        if not steering_tags:
            return 0.0
        tags = set(steering_tags)
        bonus = 0.0
        fus_targets = set(self.catalog.get("fusion_heads", {}).get(fusion, {}).get("targets_confounders", []))
        miss_targets = set(self.catalog.get("missingness_policies", {}).get(missingness, {}).get("targets_confounders", []))
        normalized_tags = {"SUBGROUP_UNDERFIT" if t.startswith("SUBGROUP_UNDERFIT") else t for t in tags}
        if fus_targets & normalized_tags:
            bonus += 22.0
        if miss_targets & normalized_tags:
            bonus += 15.0
        if temporal_policy == "siamese_delta_mil" and (
            "HIGH_MODALITY_REDUNDANCY" in normalized_tags or "SUBGROUP_UNDERFIT" in normalized_tags
        ):
            bonus += 18.0
        return bonus

    def _seed_initial_queue(self) -> list[_QueuedProposal]:
        q: list[_QueuedProposal] = []
        anchor = self.spec.anchor_modality()
        all_mods = [m.name for m in self.spec.modalities]
        # Start unimodal seeds on non-Siamese policy (`two_point_0_24m` or `static_t0`) since unimodal cannot have paired modality
        non_siamese_tpols = [t for t in self.spec.temporal_policies if t != "siamese_delta_mil"]
        tpol = non_siamese_tpols[0] if non_siamese_tpols else self.spec.temporal_policies[0]
        mpol = self.spec.allowed_missingness[0]
        b_default = self.spec.allowed_backbones[0]

        def _pick_unimodal_bb(mod_name: str) -> str:
            if self._is_compatible(b_default, "none", [mod_name]):
                return b_default
            for b in self.spec.allowed_backbones:
                if self._is_compatible(b, "none", [mod_name]):
                    return b
            return "l2_logistic"

        self._push(
            q,
            priority=1000.0,
            payload={
                "parent_id": None,
                "expansion_axis": "seed_incumbent",
                "modalities": [anchor],
                "temporal_policy": tpol,
                "backbone_family": _pick_unimodal_bb(anchor),
                "fusion_head": "none",
                "missingness_policy": mpol,
                "is_incumbent": True,
            },
        )

        for idx, m in enumerate(all_mods):
            if m == anchor:
                continue
            self._push(
                q,
                priority=800.0 - idx * 10.0,
                payload={
                    "parent_id": None,
                    "expansion_axis": "seed_unimodal",
                    "modalities": [m],
                    "temporal_policy": tpol,
                    "backbone_family": _pick_unimodal_bb(m),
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
        axis_counts: dict[str, int],
        total_evals: int,
        apply_pruning_update: bool = True,
    ) -> bool:
        """Expand child proposals from a passed node. Returns False if node was pruned."""
        if not eval_rec.get("hard_gates_passed"):
            return False

        cur_mods = sorted(payload["modalities"])
        all_mods = [m.name for m in self.spec.modalities]
        remaining_mods = [m for m in all_mods if m not in cur_mods]
        base_prio = float(eval_rec.get("composite_priority") or 0.0)
        details = eval_rec.get("details") or {}
        steering_tags = details.get("confounder_attribution", {}).get("steering_tags", [])

        # Paired incremental pruning check: if adding a modality failed to beat parent, prune this stem!
        parent_cmp = details.get("parent_comparison", {})
        if len(cur_mods) >= 2 and parent_cmp and payload.get("expansion_axis") == "add_modality":
            p_dll = float(parent_cmp.get("parent_d_log_loss", 0.0))
            p_dauc = float(parent_cmp.get("parent_d_auroc", 0.0))
            p_qwin = float(parent_cmp.get("parent_q_fold_win", 0.5))
            if (p_dll <= 0.0 and p_dauc <= 0.001) or p_qwin < self.spec.paired_min_fold_win_rate:
                if apply_pruning_update:
                    self.store.update_node(
                        node_id,
                        status="PRUNED_NO_INCREMENTAL_GAIN",
                        status_reason=(
                            f"vs parent {parent_cmp.get('parent_node_id')}: "
                            f"dLL={p_dll:+.4f}, dAUC={p_dauc:+.4f}, q_win={p_qwin:.2f}"
                        ),
                    )
                return False

        ucb_mod = self._ucb_axis_bonus("add_modality", axis_counts, total_evals)
        ucb_bb = self._ucb_axis_bonus("swap_backbone", axis_counts, total_evals)
        ucb_fus = self._ucb_axis_bonus("swap_fusion", axis_counts, total_evals)
        ucb_miss = self._ucb_axis_bonus("swap_missingness", axis_counts, total_evals)
        ucb_temp = self._ucb_axis_bonus("swap_temporal", axis_counts, total_evals)

        # Expansion Axis A: Add next modality (k -> k+1) with allowed multimodal fusion heads
        for next_m in remaining_mods:
            next_mods = sorted(cur_mods + [next_m])
            cost_m = self.spec.modality_cost(next_mods)
            next_tpol = payload["temporal_policy"]
            if "siamese_delta_mil" in self.spec.temporal_policies and self._has_active_temporal_pair(next_mods):
                next_tpol = "siamese_delta_mil"
            for f_idx, fusion in enumerate(self.spec.allowed_fusions):
                if fusion == "none" or not self._is_compatible(payload["backbone_family"], fusion, next_mods):
                    continue
                conf_b = self._confounder_steering_bonus(
                    fusion, payload["missingness_policy"], next_tpol, steering_tags
                )
                self._push(
                    q,
                    priority=base_prio + 58.0 + ucb_mod + conf_b - 10.0 * cost_m - 2.5 * f_idx,
                    payload={
                        "parent_id": node_id,
                        "expansion_axis": "add_modality",
                        "modalities": next_mods,
                        "temporal_policy": next_tpol,
                        "backbone_family": payload["backbone_family"],
                        "fusion_head": fusion,
                        "missingness_policy": payload["missingness_policy"],
                        "is_incumbent": False,
                    },
                )

        # Expansion Axis B: Try alternative backbones on promising modality set (protected by UCB fairness!)
        for b_idx, bb in enumerate(self.spec.allowed_backbones):
            if bb == payload["backbone_family"] or not self._is_compatible(bb, payload["fusion_head"], cur_mods):
                continue
            multimodal_bonus = 18.0 if len(cur_mods) >= 2 else 0.0
            self._push(
                q,
                priority=base_prio + 44.0 + multimodal_bonus + ucb_bb - 3.0 * b_idx,
                payload={
                    "parent_id": node_id,
                    "expansion_axis": "swap_backbone",
                    "modalities": cur_mods,
                    "temporal_policy": payload["temporal_policy"],
                    "backbone_family": bb,
                    "fusion_head": payload["fusion_head"],
                    "missingness_policy": payload["missingness_policy"],
                    "is_incumbent": False,
                },
            )

        # Expansion Axis C: Try alternative fusion / missingness / effective Siamese temporal policies
        if len(cur_mods) >= 2:
            for fusion in self.spec.allowed_fusions:
                if (
                    fusion == payload["fusion_head"]
                    or fusion == "none"
                    or not self._is_compatible(payload["backbone_family"], fusion, cur_mods)
                ):
                    continue
                conf_b = self._confounder_steering_bonus(
                    fusion, payload["missingness_policy"], payload["temporal_policy"], steering_tags
                )
                self._push(
                    q,
                    priority=base_prio + 38.0 + ucb_fus + conf_b,
                    payload={
                        "parent_id": node_id,
                        "expansion_axis": "swap_fusion",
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
                conf_b = self._confounder_steering_bonus(
                    payload["fusion_head"], mpol, payload["temporal_policy"], steering_tags
                )
                self._push(
                    q,
                    priority=base_prio + 24.0 + ucb_miss + conf_b,
                    payload={
                        "parent_id": node_id,
                        "expansion_axis": "swap_missingness",
                        "modalities": cur_mods,
                        "temporal_policy": payload["temporal_policy"],
                        "backbone_family": payload["backbone_family"],
                        "fusion_head": payload["fusion_head"],
                        "missingness_policy": mpol,
                        "is_incumbent": False,
                    },
                )
            # Only swap temporal policy when transitioning to/from `siamese_delta_mil` with an active declared modality pair!
            if self._has_active_temporal_pair(cur_mods):
                cur_is_siamese = payload["temporal_policy"] == "siamese_delta_mil"
                for tpol in self.spec.temporal_policies:
                    cand_is_siamese = tpol == "siamese_delta_mil"
                    if cand_is_siamese == cur_is_siamese:
                        continue
                    conf_b = self._confounder_steering_bonus(
                        payload["fusion_head"], payload["missingness_policy"], tpol, steering_tags
                    )
                    self._push(
                        q,
                        priority=base_prio + 32.0 + ucb_temp + conf_b,
                        payload={
                            "parent_id": node_id,
                            "expansion_axis": "swap_temporal",
                            "modalities": cur_mods,
                            "temporal_policy": tpol,
                            "backbone_family": payload["backbone_family"],
                            "fusion_head": payload["fusion_head"],
                            "missingness_policy": payload["missingness_policy"],
                            "is_incumbent": False,
                        },
                    )
        return True

    def _ladder_tier_for_parent(self, parent_row: dict[str, Any]) -> str:
        d_ll = float(parent_row.get("d_log_loss") or 0.0)
        d_auc = float(parent_row.get("d_auroc") or 0.0)
        cal = parent_row.get("cal_slope")
        if cal is not None and (float(cal) < 0.75 or float(cal) > 1.30):
            return "CALIBRATION_DRIFT"
        if d_ll > 0.005 or d_auc > 0.015:
            return "STRONG_FRONTIER_GAIN"
        if d_ll >= 0.0 or d_auc >= 0.0:
            return "VALIDATED_NON_INFERIOR"
        return "BELOW_INCUMBENT"

    def run(self, max_evals: int | None = None, quiet: bool = False) -> dict[str, Any]:
        t0 = time.time()
        cap_evals = min(max_evals, self.spec.max_evals) if max_evals is not None else self.spec.max_evals
        deadline = t0 + self.spec.max_wall_minutes * 60.0

        self.grader.sync_from_store(self.store)

        queue = self._seed_initial_queue()
        seen_specs, existing_asts = self.store.get_explored_signatures()
        axis_counts = self.store.operator_axis_counts()

        existing_nodes = self.store.list_nodes_with_evals()
        best_utility = -1e9
        best_row: dict[str, Any] | None = None
        if existing_nodes:
            n_prev = self.store.count_real_evaluations()
            for row in existing_nodes:
                if row.get("hard_gates_passed") == 1 and str(row.get("eval_scope") or "full") == "full":
                    if row.get("status") == "PRUNED_NO_INCREMENTAL_GAIN":
                        continue
                    u_val = float(row.get("utility_score") or -1e9)
                    if u_val > best_utility:
                        best_utility = u_val
                        best_row = row
                    self._expand_from_evaluated_node(
                        queue,
                        row["node_id"],
                        {
                            "expansion_axis": row.get("expansion_axis", "seed"),
                            "modalities": row["modalities"],
                            "temporal_policy": row["temporal_policy"],
                            "backbone_family": row["backbone_family"],
                            "fusion_head": row["fusion_head"],
                            "missingness_policy": row["missingness_policy"],
                        },
                        {
                            "hard_gates_passed": True,
                            "composite_priority": row.get("composite_priority") or 0.0,
                            "details": row.get("details") or {},
                        },
                        axis_counts=axis_counts,
                        total_evals=n_prev,
                        apply_pruning_update=False,
                    )

        rejected_dups = 0
        drycheck_rejections = 0
        drycheck_repairs = 0
        scout_triggers = 0
        worker_errors = 0
        evals_this_run = 0
        plateau_steps = 0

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

            exp_axis = str(p.get("expansion_axis") or "seed")
            scout_cit = str(p.get("scout_citation") or "")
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
                expansion_axis=exp_axis,
                status="PROPOSING",
                status_reason=f"scout_ref:{scout_cit}" if scout_cit else None,
                priority_score=-item.neg_priority,
                execution_tier=self.spec.execution_tier,
            )

            parent_row = self.store.get_node(p["parent_id"]) if p["parent_id"] else None
            parent_tags = (
                parent_row.get("details", {}).get("confounder_attribution", {}).get("steering_tags", [])
                if parent_row
                else []
            )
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
                endpoint_type=self.spec.endpoint_type,
                eval_horizons=list(self.spec.eval_horizons),
                modality_shapes={m: self._modality_shapes[m] for m in p["modalities"] if m in self._modality_shapes},
                temporal_pairs=dict(self._temporal_pairs),
                parent_candidate_path=Path(parent_row["candidate_path"])
                if parent_row and parent_row.get("candidate_path")
                else None,
                parent_summary={
                    "auroc": parent_row.get("auroc"),
                    "brier_score": parent_row.get("brier_score"),
                    "log_loss": parent_row.get("log_loss"),
                    "epv_tier": parent_row.get("epv_tier"),
                    "ladder_tier": self._ladder_tier_for_parent(parent_row),
                }
                if parent_row
                else {},
                confounder_tags=list(parent_tags),
                score_blind=self.spec.score_blind_proposer,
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

            # Structural Novelty Gate FIRST (zero subprocess cost for pure hyperparam or cross-spec No-Op duplicates!)
            spec_tokens = {
                f"MOD:{','.join(sorted(p['modalities']))}",
                f"BB:{p['backbone_family']}",
                f"FUS:{p['fusion_head']}",
                f"MISS:{p['missingness_policy']}",
                f"TEMP:{p['temporal_policy']}",
            }
            try:
                nov = check_structural_novelty(
                    source_code=artifact.source_code,
                    spec_tokens=spec_tokens,
                    existing_ast_signatures=existing_asts,
                    min_distance=self.spec.novelty_min_distance,
                )
            except SyntaxError:
                nov = None

            if nov is not None and not nov.accepted:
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

            # Zero-Budget Synthetic Dry-Check + up to `drycheck_max_retries` auto-repairs BEFORE burning real Grader budget!
            dry_ok, dry_msg = self.grader.dry_check_candidate(
                candidate_path=artifact.candidate_path,
                declared_modalities=p["modalities"],
            )
            repair_fn = getattr(self.worker, "repair", None)
            attempt_idx = 0
            while (not dry_ok) and callable(repair_fn) and attempt_idx < self.spec.drycheck_max_retries:
                attempt_idx += 1
                drycheck_repairs += 1
                try:
                    artifact = repair_fn(brief, artifact.candidate_path, dry_msg, node_dir, attempt_idx)
                    dry_ok, dry_msg = self.grader.dry_check_candidate(
                        candidate_path=artifact.candidate_path,
                        declared_modalities=p["modalities"],
                    )
                except Exception as exc:
                    dry_ok = False
                    dry_msg = f"REPAIR_ERROR: {type(exc).__name__}: {str(exc)[:200]}"
                    break

            if not dry_ok:
                drycheck_rejections += 1
                self.store.update_node(
                    node_id,
                    status="REJECTED_DRYCHECK",
                    worker_name=artifact.worker_name,
                    candidate_path=str(artifact.candidate_path),
                    status_reason=dry_msg[:260],
                )
                if not quiet:
                    print(f"  [{node_id}] DRYCHECK_REJECT (0 budget spent) | {dry_msg[:120]}", flush=True)
                continue

            # Re-verify novelty if repair changed the source code
            if nov is None or attempt_idx > 0:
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
                p["backbone_family"], p["fusion_head"], p["missingness_policy"], p["temporal_policy"], p["modalities"]
            )
            combined_nov = (
                round(cat_nov, 4)
                if nov.reason == "first_candidate_in_frontier"
                else round(0.5 * nov.min_distance + 0.5 * cat_nov, 4)
            )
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
            axis_counts[exp_axis] = axis_counts.get(exp_axis, 0) + 1
            cur_total_evals = self.store.count_real_evaluations()

            if eval_rec["hard_gates_passed"]:
                pass_reason = f"all_hard_gates_pass | ref:{scout_cit}" if scout_cit else "all_hard_gates_pass"
                self.store.update_node(
                    node_id,
                    status="PASSED",
                    status_reason=pass_reason,
                    priority_score=eval_rec["composite_priority"],
                )
                not_pruned = self._expand_from_evaluated_node(
                    queue,
                    node_id,
                    p,
                    eval_rec,
                    axis_counts=axis_counts,
                    total_evals=cur_total_evals,
                    apply_pruning_update=True,
                )
                u_cur = float(eval_rec["utility_score"])
                if not_pruned and u_cur > best_utility + 0.25:
                    best_utility = u_cur
                    best_row = self.store.get_node(node_id)
                    plateau_steps = 0
                else:
                    plateau_steps += 1

                tags_now = eval_rec.get("details", {}).get("confounder_attribution", {}).get("steering_tags", [])
                state_lbl = "PASS" if not_pruned else "PRUNED"
                if not quiet:
                    tag_str = f" | tags={tags_now}" if tags_now else ""
                    print(
                        f"  [{node_id}] {state_lbl} ({exp_axis}) | mods={','.join(p['modalities'])} | {p['backbone_family']}+{p['fusion_head']} "
                        f"| Disc={eval_rec['auroc']:.4f} (d={eval_rec['d_auroc']:+.4f}) | Brier={eval_rec['brier_score']:.4f} "
                        f"| EPV={eval_rec['epv']:.1f}({eval_rec['epv_tier']}) | Nov={combined_nov:.2f} | U={eval_rec['utility_score']:+.2f}{tag_str}",
                        flush=True,
                    )
            else:
                plateau_steps += 1
                self.store.update_node(
                    node_id,
                    status="FAILED_GATE",
                    status_reason=str(eval_rec.get("fail_reason", "unknown")),
                    priority_score=-1e6,
                )
                if not quiet:
                    print(
                        f"  [{node_id}] FAIL ({exp_axis}) | mods={','.join(p['modalities'])} | {p['backbone_family']}+{p['fusion_head']} "
                        f"| {eval_rec.get('fail_reason')}",
                        flush=True,
                    )

            if plateau_steps >= self.spec.plateau_scout_steps and best_row is not None:
                plateau_steps = 0
                best_tags = best_row.get("details", {}).get("confounder_attribution", {}).get("steering_tags", [])

                def _already_seen(cand_p: dict[str, Any]) -> bool:
                    sig = canonical_spec_signature(
                        cand_p["modalities"],
                        cand_p["temporal_policy"],
                        cand_p["backbone_family"],
                        cand_p["fusion_head"],
                        cand_p["missingness_policy"],
                    )
                    return sig in seen_specs

                scout_list = generate_quarantined_scout_proposals(
                    best_row=best_row,
                    all_modalities=[m.name for m in self.spec.modalities],
                    allowed_backbones=self.spec.allowed_backbones,
                    allowed_fusions=self.spec.allowed_fusions,
                    allowed_missingness=self.spec.allowed_missingness,
                    allowed_temporal=self.spec.temporal_policies,
                    n_events=self.grader.n_events,
                    has_bag_modality=bool(self._bag_modalities),
                    temporal_pairs=self._temporal_pairs,
                    endpoint_type=self.spec.endpoint_type,
                    confounder_tags=best_tags,
                    catalog=self.catalog,
                    seen_spec_check_fn=_already_seen,
                )
                if scout_list:
                    scout_triggers += 1
                    for sp in scout_list[:3]:
                        self._push(
                            queue,
                            priority=float(best_row.get("composite_priority") or 0.0) + float(sp.get("priority_bonus", 90.0)),
                            payload=sp,
                        )
                    if not quiet:
                        print(
                            f"  [PaperScout] Plateau triggered {min(3, len(scout_list))} quarantined literature proposals (tags={best_tags})",
                            flush=True,
                        )

        pareto = self.store.compute_two_track_pareto(
            brier_se_mult=self.spec.parsimony_brier_se_mult,
            brier_abs_tol=self.spec.parsimony_abs_tol,
            max_auc_drop=self.spec.parsimony_max_auc_drop,
        )
        ttl_telemetry = summarize_operator_ttl_telemetry(self.store.list_nodes_with_evals())
        self.store.set_meta("operator_ttl_telemetry", ttl_telemetry)
        ceiling = compute_ceiling_status(
            spec=self.spec,
            store=self.store,
            private_receipts_dir=self.grader.private_receipts_dir,
            bank=self.grader.bank,
        )
        self.store.set_meta("ceiling_status", ceiling)

        return {
            "evals_this_run": evals_this_run,
            "total_real_evals": self.store.count_real_evaluations(),
            "rejected_duplicates": rejected_dups,
            "drycheck_rejections": drycheck_rejections,
            "drycheck_repairs": drycheck_repairs,
            "paper_scout_triggers": scout_triggers,
            "worker_errors": worker_errors,
            "operator_axis_counts": axis_counts,
            "ttl_retirement_candidates": ttl_telemetry["ttl_retirement_candidates"],
            "ceiling_status": ceiling["status"],
            "delta_mde_80pct_power": ceiling["delta_mde_80pct_power"],
            "elapsed_seconds": round(time.time() - t0, 2),
            "reliable_anchor": pareto["reliable_anchor"]["node_id"] if pareto["reliable_anchor"] else None,
            "frontier_champion": pareto["frontier_champion"]["node_id"] if pareto["frontier_champion"] else None,
        }
