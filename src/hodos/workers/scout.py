"""Quarantined PaperScout & Confounder-Guided Synthesis Operator + Akribeia H-020 TTL Telemetry."""

from __future__ import annotations

from typing import Any


def generate_quarantined_scout_proposals(
    *,
    best_row: dict[str, Any],
    all_modalities: list[str],
    allowed_backbones: list[str],
    allowed_fusions: list[str],
    allowed_missingness: list[str],
    allowed_temporal: list[str],
    n_events: int,
    has_bag_modality: bool,
    temporal_pairs: dict[str, str],
    endpoint_type: str,
    confounder_tags: list[str],
    catalog: dict[str, Any],
    seen_spec_check_fn: Any,
) -> list[dict[str, Any]]:
    """Propose literature-backed frontier operators upon search plateau while respecting spec allowlists & min_events."""
    proposals: list[dict[str, Any]] = []
    cur_mods = sorted(best_row["modalities"])
    target_mods = cur_mods if len(cur_mods) >= 2 else sorted(all_modalities[: min(3, len(all_modalities))])
    if len(target_mods) < 2 and len(all_modalities) >= 2:
        target_mods = sorted(all_modalities[:2])

    ep = endpoint_type.strip().lower()
    tags = set(confounder_tags)
    has_active_pair = any((m in target_mods and b in target_mods) for m, b in temporal_pairs.items())
    default_tpol = best_row["temporal_policy"]
    default_miss = best_row["missingness_policy"]

    candidate_recipes: list[tuple[str, str, str, str, float]] = []

    if "HIGH_MODALITY_REDUNDANCY" in tags or any(t.startswith("SUBGROUP_UNDERFIT") for t in tags):
        candidate_recipes.append(("l2_logistic", "glm_orthogonal_residual", default_miss, default_tpol, 95.0))
        candidate_recipes.append(("hist_gbdt", "conditional_residual_anchor", default_miss, default_tpol, 90.0))

    if "HIGH_MISSINGNESS_ERROR_DRIFT" in tags or "SITE_RESIDUAL_CLUSTERING" in tags:
        miss_rob = "modality_dropout" if "modality_dropout" in allowed_missingness else default_miss
        if ep == "binary":
            candidate_recipes.append(("l2_logistic", "evidential_cbf_bcf", miss_rob, default_tpol, 96.0))
        candidate_recipes.append(("elastic_net", "modality_dropout_gate", miss_rob, default_tpol, 91.0))

    if has_bag_modality:
        tpol_bag = "siamese_delta_mil" if (has_active_pair and "siamese_delta_mil" in allowed_temporal) else default_tpol
        for fus_cand in ("glm_orthogonal_residual", "conditional_residual_anchor", "equal_late"):
            if fus_cand in allowed_fusions or len(target_mods) < 2:
                candidate_recipes.append(
                    ("gated_attention_mil", fus_cand if len(target_mods) >= 2 else "none", default_miss, tpol_bag, 98.0)
                )

    for bb_alt in allowed_backbones:
        for fus_alt in allowed_fusions:
            if fus_alt == "none" and len(target_mods) >= 2:
                continue
            candidate_recipes.append((bb_alt, fus_alt if len(target_mods) >= 2 else "none", default_miss, default_tpol, 84.0))

    allow_bb_set = set(allowed_backbones)
    allow_fus_set = set(allowed_fusions) | {"none"}
    allow_miss_set = set(allowed_missingness)
    allow_temp_set = set(allowed_temporal)

    for bb, fus, miss, tpol, bonus in candidate_recipes:
        if bb not in allow_bb_set or fus not in allow_fus_set or miss not in allow_miss_set or tpol not in allow_temp_set:
            continue
        if fus != "none" and len(target_mods) < 2:
            continue
        bb_meta = catalog.get("backbones", {}).get(bb, {})
        fus_meta = catalog.get("fusion_heads", {}).get(fus, {})
        if n_events < int(bb_meta.get("min_events", 0)):
            continue
        if len(target_mods) < int(fus_meta.get("requires_min_modalities", 1)):
            continue
        if bb_meta.get("requires_bag_modality") and not has_bag_modality:
            continue
        if ep not in bb_meta.get("supports_endpoints", ["binary", "survival", "competing_risk"]):
            continue
        if ep not in fus_meta.get("supports_endpoints", ["binary", "survival", "competing_risk"]):
            continue
        citation = fus_meta.get("citation") or bb_meta.get("citation") or "src/hodos/catalog/methods.yaml"
        payload = {
            "parent_id": best_row["node_id"],
            "expansion_axis": "paper_scout",
            "modalities": target_mods,
            "temporal_policy": tpol,
            "backbone_family": bb,
            "fusion_head": fus,
            "missingness_policy": miss,
            "is_incumbent": False,
            "scout_citation": str(citation),
            "priority_bonus": bonus,
        }
        if not seen_spec_check_fn(payload):
            proposals.append(payload)

    return proposals


def summarize_operator_ttl_telemetry(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute Akribeia H-020 operator win-rate & retirement candidates across evaluated nodes."""
    by_family: dict[str, dict[str, int]] = {}
    for r in rows:
        if r.get("eval_id") is None:
            continue
        key = f"{r['backbone_family']}+{r['fusion_head']}"
        slot = by_family.setdefault(key, {"trials": 0, "passed": 0, "beat_incumbent": 0, "pruned": 0})
        slot["trials"] += 1
        if r.get("hard_gates_passed") == 1:
            slot["passed"] += 1
            if (r.get("d_log_loss") or 0.0) > 0.0 or (r.get("d_auroc") or 0.0) > 0.002:
                slot["beat_incumbent"] += 1
        if r.get("status") == "PRUNED_NO_INCREMENTAL_GAIN":
            slot["pruned"] += 1

    ttl_flags = [
        fam for fam, st in by_family.items() if st["trials"] >= 4 and st["beat_incumbent"] == 0
    ]
    return {"operator_stats": by_family, "ttl_retirement_candidates": sorted(ttl_flags)}
