"""Problem contract (`search_spec.yaml`), Discovery/Confirmation interlock, 2D/3D MIL & survival/competing-risk schema."""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml


def _default_kanon_path() -> Path:
    for env_key in ("KANON_PATH", "HODOS_KANON_PATH"):
        env_val = os.environ.get(env_key)
        if env_val and Path(env_val).exists():
            return Path(env_val).resolve()
    # Portable sibling lookup relative to repo root (`../kanon`)
    repo_parent = Path(__file__).resolve().parents[3]
    cand = repo_parent / "kanon"
    if cand.exists():
        return cand
    return cand


def _default_catalog_path() -> Path:
    return Path(__file__).resolve().parent / "catalog" / "methods.yaml"


@dataclass(frozen=True)
class ModalitySpec:
    name: str
    clinical_cost: float = 0.0
    required: bool = False
    is_anchor: bool = False
    kind: str = "auto"  # "auto" | "tabular" (2D) | "bag" (3D N x S x D) | "volume_ref" (1D rel paths)
    temporal_pair_of: str = ""  # Optional baseline modality name for Siamese longitudinal delta-h
    description: str = ""


@dataclass(frozen=True)
class GovernanceRegime:
    regime: str  # "A_large_multicenter", "B_medium", "C_small_bounded"
    events: int
    n_sites: int
    max_evals_allowed: int
    disclosure_note: str


@dataclass
class SearchSpec:
    study_name: str
    clinical_question: str
    primary_endpoint: str
    discovery_bank_path: Path
    locked_confirmation_path: Path | None = None
    endpoint_type: str = "binary"  # "binary" | "survival" | "competing_risk"
    eval_horizons: list[float] = field(default_factory=list)
    dca_thresholds: list[float] = field(default_factory=lambda: [0.05, 0.10, 0.15, 0.20, 0.30])
    modalities: list[ModalitySpec] = field(default_factory=list)
    temporal_policies: list[str] = field(default_factory=lambda: ["static_t0"])
    allowed_backbones: list[str] = field(
        default_factory=lambda: ["l2_logistic", "elastic_net", "hist_gbdt"]
    )
    allowed_fusions: list[str] = field(
        default_factory=lambda: ["equal_late", "stacked_logit", "conditional_residual_anchor"]
    )
    allowed_missingness: list[str] = field(
        default_factory=lambda: ["fold_median_plus_mask"]
    )
    incumbent_modality: str = ""
    max_evals: int = 20
    max_wall_minutes: float = 30.0
    per_eval_timeout_sec: int = 120
    min_epv_adequate: float = 10.0
    min_epv_hard_floor: float = 5.0
    min_events_adequate: int = 100
    min_events_hard_floor: int = 40
    novelty_min_distance: float = 0.15
    paired_min_fold_win_rate: float = 0.55
    cost_penalty_weight: float = 8.0
    epv_marginal_penalty: float = 15.0
    runtime_penalty_weight: float = 0.25
    novelty_bonus_weight: float = 5.0
    ucb_exploration_weight: float = 42.0
    parsimony_brier_se_mult: float = 1.0
    parsimony_abs_tol: float = 0.0018
    parsimony_max_auc_drop: float = 0.015
    drycheck_max_retries: int = 2
    score_blind_proposer: bool = True
    plateau_scout_steps: int = 4
    execution_tier: str = "l1"  # "l1" | "l2" | "l3"
    media_store_root: Path | None = None
    l2_max_trainable_params: int = 150_000
    l2_max_train_oof_auroc_gap: float = 0.15
    l2_epistemic_toll_auroc: float = 0.005
    l2_min_cal_slope: float = 0.65
    l2_max_cal_slope: float = 1.40
    gpu_replay_atol: float = 1e-4
    gpu_batch_invariance_atol: float = 1e-4
    sandbox_mode: str = "auto"  # "auto" | "native" | "docker"
    docker_image: str = "hodos-deep:latest"
    gpu_device: str = "auto"  # "auto" | "cuda" | "mps" | "cpu"
    fast_screen_folds: int = 0  # 0 = always full K folds; >=2 = optional L3 fast-screen
    research_kit_path: Path = field(default_factory=_default_kanon_path)
    catalog_path: Path = field(default_factory=_default_catalog_path)

    def modality_map(self) -> dict[str, ModalitySpec]:
        return {m.name: m for m in self.modalities}

    def anchor_modality(self) -> str:
        if self.incumbent_modality:
            return self.incumbent_modality
        for m in self.modalities:
            if m.is_anchor:
                return m.name
        return self.modalities[0].name

    def modality_cost(self, mods: list[str]) -> float:
        mm = self.modality_map()
        return float(sum(mm[m].clinical_cost for m in mods if m in mm))

    def temporal_pairs(self) -> dict[str, str]:
        """Map follow-up modality -> baseline modality for Siamese longitudinal delta-h."""
        out: dict[str, str] = {}
        names = {m.name for m in self.modalities}
        for m in self.modalities:
            if m.temporal_pair_of and m.temporal_pair_of in names:
                out[m.name] = m.temporal_pair_of
        return out


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def determine_governance_regime(events: int, n_sites: int) -> GovernanceRegime:
    """Enforce Issue #4 event-count (E) tiered anti-p-hacking governance."""
    if events >= 250 or n_sites >= 4:
        return GovernanceRegime(
            regime="A_large_multicenter",
            events=events,
            n_sites=n_sites,
            max_evals_allowed=50,
            disclosure_note=(
                "Large/multi-center regime (E>=250 or >=4 sites): physical Discovery vs Locked "
                "Confirmation separation enforced; discovery budget capped at <=50 evaluations."
            ),
        )
    if events >= 100:
        return GovernanceRegime(
            regime="B_medium",
            events=events,
            n_sites=n_sites,
            max_evals_allowed=15,
            disclosure_note=(
                "Medium cohort regime (100<=E<250): tightly bounded search (<=15 evals) with "
                "locked calibration holdout required before confirmation claims."
            ),
        )
    return GovernanceRegime(
        regime="C_small_bounded",
        events=events,
        n_sites=n_sites,
        max_evals_allowed=8,
        disclosure_note=(
            "Small cohort regime (E<100): open-ended free search prohibited; restricted to "
            "bounded arena (<=8 attempts) with mandatory full-arm disclosure in Supplement."
        ),
    )


def compute_effective_subject_events(
    groups: np.ndarray,
    primary_binary_y: np.ndarray,
    is_binary_endpoint: bool,
) -> int:
    """Count conservative independent subject-level events (prevents bilateral/multi-lesion E inflation)."""
    g = np.asarray(groups)
    y = np.asarray(primary_binary_y, dtype=np.int64)
    pos_subjects = int(len(np.unique(g[y == 1])))
    if not is_binary_endpoint:
        return pos_subjects
    neg_subjects = int(len(np.unique(g[y == 0])))
    return int(min(pos_subjects, neg_subjects))


def _validate_outcome_arrays(
    loaded_files: dict[str, np.ndarray],
    endpoint_type: str,
    eval_horizons: list[float],
    groups: np.ndarray,
) -> tuple[int, int, int, list[float], dict[str, Any]]:
    """Validate outcome schema across binary, survival, and competing_risk endpoints."""
    ep = endpoint_type.strip().lower()
    if ep not in {"binary", "survival", "competing_risk"}:
        raise ValueError(f"Unsupported endpoint_type `{endpoint_type}`. Expected binary | survival | competing_risk")

    if ep == "binary":
        if "y" not in loaded_files:
            raise ValueError("Discovery bank missing required binary outcome array: ['y']")
        y = np.asarray(loaded_files["y"], dtype=np.int64)
        if y.ndim != 1 or not set(np.unique(y).tolist()).issubset({0, 1}):
            raise ValueError("Discovery bank y must be 1D binary {0, 1}")
        unit_events = int(min(np.sum(y == 1), np.sum(y == 0)))
        subj_events = compute_effective_subject_events(groups, y, is_binary_endpoint=True)
        return len(y), unit_events, subj_events, [], {
            "n_pos_units": int(np.sum(y == 1)),
            "n_neg_units": int(np.sum(y == 0)),
            "n_events_subject_level": subj_events,
        }

    for req in ("time", "event"):
        if req not in loaded_files:
            raise ValueError(f"Discovery bank for `{ep}` missing required array: `{req}`")
    time_arr = np.asarray(loaded_files["time"], dtype=np.float64)
    event_arr = np.asarray(loaded_files["event"], dtype=np.int64)
    if time_arr.ndim != 1 or event_arr.ndim != 1 or len(time_arr) != len(event_arr):
        raise ValueError("Survival `time` and `event` must be 1D arrays of equal length")
    if not np.isfinite(time_arr).all() or np.any(time_arr <= 0.0):
        raise ValueError("Survival `time` must be strictly positive and finite (time > 0 post-landmark)")
    if not set(np.unique(event_arr).tolist()).issubset({0, 1}):
        raise ValueError(
            "Survival `event` must be binary {0, 1} (per Kanon survival contract: keep competing events in separate `competing_event` array)"
        )

    n_competing = 0
    if ep == "competing_risk":
        if "competing_event" not in loaded_files:
            raise ValueError("Discovery bank for `competing_risk` missing `competing_event` {0, 1} array")
        comp_arr = np.asarray(loaded_files["competing_event"], dtype=np.int64)
        if comp_arr.ndim != 1 or len(comp_arr) != len(time_arr):
            raise ValueError("`competing_event` must be 1D array matching `time` length")
        if not set(np.unique(comp_arr).tolist()).issubset({0, 1}):
            raise ValueError("`competing_event` must be binary {0, 1}")
        if np.any((event_arr == 1) & (comp_arr == 1)):
            raise ValueError("`event == 1` and `competing_event == 1` must be mutually exclusive per unit")
        n_competing = int(np.sum(comp_arr == 1))

    unit_events = int(np.sum(event_arr == 1))
    subj_events = compute_effective_subject_events(groups, event_arr, is_binary_endpoint=False)
    horizons = [float(h) for h in eval_horizons if float(h) > 0]
    if not horizons:
        ev_times = time_arr[event_arr == 1] if unit_events > 0 else time_arr
        q40 = float(np.quantile(ev_times, 0.40))
        q70 = float(np.quantile(ev_times, 0.70))
        max_safe = float(np.quantile(time_arr, 0.75))
        h1 = round(min(q40, max_safe * 0.65), 2)
        h2 = round(min(q70, max_safe * 0.90), 2)
        horizons = sorted({h for h in (h1, h2) if h > 0}) or [round(float(np.median(time_arr)), 2)]

    return len(time_arr), unit_events, subj_events, horizons, {
        "n_primary_events_units": unit_events,
        "n_events_subject_level": subj_events,
        "n_competing_events_units": n_competing,
        "eval_horizons": horizons,
    }


def validate_discovery_bank_and_interlock(spec: SearchSpec) -> dict[str, Any]:
    """Verify Discovery bank schema, Confirmation hash mutex, and subject-level event-count governance."""
    disc_path = spec.discovery_bank_path.resolve()
    if not disc_path.is_file():
        raise FileNotFoundError(f"Discovery bank not found: {disc_path}")

    disc_sha = sha256_file(disc_path)
    confirm_sha = None

    if spec.locked_confirmation_path is not None:
        conf_path = spec.locked_confirmation_path.resolve()
        if conf_path == disc_path:
            raise ValueError("SECURITY VIOLATION: locked_confirmation_path aliases discovery_bank_path!")
        if conf_path.is_file():
            confirm_sha = sha256_file(conf_path)
            if confirm_sha == disc_sha:
                raise ValueError(
                    "SECURITY VIOLATION: locked_confirmation_path has identical SHA-256 to discovery_bank_path!"
                )

    with np.load(disc_path, allow_pickle=False) as loaded:
        files = set(loaded.files)
        required_keys = {"groups", "folds"}
        missing = required_keys - files
        if missing:
            raise ValueError(f"Discovery bank missing required arrays: {sorted(missing)}")

        loaded_map = {k: np.asarray(loaded[k]) for k in loaded.files}
        folds = np.asarray(loaded_map["folds"])
        groups = np.asarray(loaded_map["groups"])
        if len(folds) != len(groups):
            raise ValueError("Discovery bank groups/folds length mismatch")

        n_samples, unit_events, subj_events, horizons, outcome_meta = _validate_outcome_arrays(
            loaded_map, spec.endpoint_type, spec.eval_horizons, groups
        )
        if horizons and not spec.eval_horizons:
            spec.eval_horizons = horizons
        if n_samples != len(groups):
            raise ValueError("Discovery bank outcome/groups/folds length mismatch")

        modality_shapes: dict[str, list[int]] = {}
        modality_kinds: dict[str, str] = {}
        media_manifest_entries: list[str] = []
        media_root_resolved: Path | None = None
        if spec.media_store_root is not None:
            media_root_resolved = spec.media_store_root.resolve()
            if not media_root_resolved.is_dir():
                raise FileNotFoundError(f"media_store_root directory not found: {media_root_resolved}")
            if spec.locked_confirmation_path is not None:
                conf_resolved = spec.locked_confirmation_path.resolve()
                try:
                    conf_resolved.relative_to(media_root_resolved)
                    raise ValueError(
                        "SECURITY VIOLATION: locked_confirmation_path must NOT reside inside media_store_root!"
                    )
                except ValueError as ve:
                    if "SECURITY VIOLATION" in str(ve):
                        raise

        discovery_volume_paths: set[str] = set()
        for m in spec.modalities:
            key = f"X_{m.name}"
            if key not in files:
                raise ValueError(f"Discovery bank missing declared modality array: {key}")
            mat = np.asarray(loaded_map[key])
            is_vol_ref = (mat.ndim == 1 and mat.dtype.kind in {"U", "S"}) or m.kind == "volume_ref"
            if is_vol_ref:
                if mat.ndim != 1 or mat.shape[0] != n_samples or mat.dtype.kind not in {"U", "S"}:
                    raise ValueError(
                        f"volume_ref modality {key} must be 1D string array of length N={n_samples}, got shape={mat.shape} dtype={mat.dtype}"
                    )
                if m.kind not in ("auto", "volume_ref"):
                    raise ValueError(
                        f"Modality `{m.name}` declared kind={m.kind!r} but array {key} is 1D string volume_ref"
                    )
                if media_root_resolved is None:
                    raise ValueError(
                        f"Modality `{m.name}` is `volume_ref`, but `media_store_root` is not set in search_spec.yaml"
                    )
                seen_local: set[str] = set()
                for raw_ref in mat.tolist():
                    rel_str = raw_ref.decode("utf-8") if isinstance(raw_ref, bytes) else str(raw_ref)
                    if not rel_str or rel_str.startswith("/") or "\\" in rel_str:
                        raise ValueError(
                            f"SECURITY VIOLATION: invalid volume_ref path {rel_str!r} in {key} (must be clean relative path)"
                        )
                    rel_p = Path(rel_str)
                    if rel_p.is_absolute() or ".." in rel_p.parts:
                        raise ValueError(
                            f"SECURITY VIOLATION: path traversal detected in {key}: {rel_str!r}"
                        )
                    resolved_file = (media_root_resolved / rel_p).resolve()
                    try:
                        resolved_file.relative_to(media_root_resolved)
                    except ValueError as exc:
                        raise ValueError(
                            f"SECURITY VIOLATION: volume_ref symlink/path escapes media_store_root: {rel_str!r}"
                        ) from exc
                    if not resolved_file.is_file():
                        raise FileNotFoundError(
                            f"volume_ref file missing under media_store_root: {rel_str!r} -> {resolved_file}"
                        )
                    discovery_volume_paths.add(str(resolved_file))
                    if rel_str not in seen_local:
                        seen_local.add(rel_str)
                        media_manifest_entries.append(f"{m.name}:{rel_str}:{sha256_file(resolved_file)}")
                modality_shapes[m.name] = [n_samples]
                modality_kinds[m.name] = "volume_ref"
                continue

            if mat.shape[0] != n_samples or mat.ndim not in (2, 3):
                raise ValueError(
                    f"Modality array {key} must be 2D (N, D), 3D slice-bag (N, S, D), or 1D volume_ref with N={n_samples}, got {mat.shape}"
                )
            inferred_kind = "bag" if mat.ndim == 3 else "tabular"
            if m.kind not in ("auto", inferred_kind):
                raise ValueError(
                    f"Modality `{m.name}` declared kind={m.kind!r} but array {key} has shape {mat.shape} ({inferred_kind})"
                )
            modality_shapes[m.name] = list(mat.shape)
            modality_kinds[m.name] = inferred_kind

            if mat.ndim == 3:
                mask_key = f"M_{m.name}"
                if mask_key in files:
                    m_arr = np.asarray(loaded_map[mask_key])
                    if m_arr.shape != mat.shape[:2]:
                        raise ValueError(f"Bag mask {mask_key} must have shape {mat.shape[:2]}, got {m_arr.shape}")
                z_key = f"Z_{m.name}"
                if z_key in files:
                    z_arr = np.asarray(loaded_map[z_key])
                    if z_arr.shape != mat.shape[:2]:
                        raise ValueError(f"Bag coords {z_key} must have shape {mat.shape[:2]}, got {z_arr.shape}")

        media_manifest_sha = (
            hashlib.sha256("\n".join(sorted(media_manifest_entries)).encode("utf-8")).hexdigest()
            if media_manifest_entries
            else None
        )

        subgroups_found = sorted(k[2:] for k in files if k.startswith("S_"))
        confounders_found = sorted(k[2:] for k in files if k.startswith("C_"))

        if spec.locked_confirmation_path is not None and spec.locked_confirmation_path.is_file():
            with np.load(spec.locked_confirmation_path, allow_pickle=False) as conf_loaded:
                if "groups" in conf_loaded.files:
                    overlap = set(groups.tolist()) & set(np.asarray(conf_loaded["groups"]).tolist())
                    if overlap:
                        raise ValueError(
                            f"SECURITY VIOLATION: {len(overlap)} group IDs overlap between Discovery and Locked Confirmation!"
                        )
                for m in spec.modalities:
                    ckey = f"X_{m.name}"
                    if ckey not in conf_loaded.files:
                        raise ValueError(f"Locked Confirmation bank missing modality array: {ckey}")
                    cmat = np.asarray(conf_loaded[ckey])
                    if modality_kinds[m.name] == "volume_ref":
                        if cmat.ndim != 1 or cmat.dtype.kind not in {"U", "S"}:
                            raise ValueError(f"Locked Confirmation {ckey} must be 1D volume_ref string array")
                        assert media_root_resolved is not None
                        for raw_ref in cmat.tolist():
                            rel_str = raw_ref.decode("utf-8") if isinstance(raw_ref, bytes) else str(raw_ref)
                            rel_p = Path(rel_str)
                            if not rel_str or rel_str.startswith("/") or "\\" in rel_str or rel_p.is_absolute() or ".." in rel_p.parts:
                                raise ValueError(f"SECURITY VIOLATION: invalid confirmation volume_ref path {rel_str!r}")
                            resolved_file = (media_root_resolved / rel_p).resolve()
                            try:
                                resolved_file.relative_to(media_root_resolved)
                            except ValueError as exc:
                                raise ValueError(f"SECURITY VIOLATION: confirmation volume_ref escapes media_store_root: {rel_str!r}") from exc
                            if str(resolved_file) in discovery_volume_paths:
                                raise ValueError(
                                    f"SECURITY VIOLATION: volume_ref `{rel_str}` resolves to Discovery file `{resolved_file.name}`!"
                                )
                            if not resolved_file.is_file():
                                raise FileNotFoundError(f"Confirmation volume_ref missing: {resolved_file}")
                    elif cmat.shape[1:] != tuple(modality_shapes[m.name][1:]):
                        raise ValueError(
                            f"Modality {ckey} feature shape mismatch between Discovery {modality_shapes[m.name][1:]} and Confirmation {cmat.shape[1:]}"
                        )

        n_sites = int(len(np.unique(folds)))
        n_groups = int(len(np.unique(groups)))

    # Conservative subject-level event count prevents bilateral/multi-lesion inflation of search budget
    effective_events = min(unit_events, subj_events)
    regime = determine_governance_regime(events=effective_events, n_sites=n_sites)
    effective_max_evals = min(spec.max_evals, regime.max_evals_allowed)
    if spec.max_evals > regime.max_evals_allowed:
        spec.max_evals = effective_max_evals

    return {
        "endpoint_type": spec.endpoint_type,
        "outcome_meta": outcome_meta,
        "discovery_bank_path": str(disc_path),
        "discovery_bank_sha256": disc_sha,
        "locked_confirmation_path": str(spec.locked_confirmation_path.resolve()) if spec.locked_confirmation_path else None,
        "locked_confirmation_sha256": confirm_sha,
        "locked_confirmation_access_permitted": False,
        "n_samples": n_samples,
        "n_groups": n_groups,
        "n_events_minority": effective_events,
        "n_events_unit_level": unit_events,
        "n_folds_or_sites": n_sites,
        "modality_shapes": modality_shapes,
        "modality_kinds": modality_kinds,
        "media_store_root": str(media_root_resolved) if media_root_resolved else None,
        "media_manifest_sha256": media_manifest_sha,
        "execution_tier": spec.execution_tier,
        "audit_subgroups": subgroups_found,
        "audit_confounders": confounders_found,
        "governance_regime": regime.regime,
        "max_evals_cap": regime.max_evals_allowed,
        "effective_max_evals": effective_max_evals,
        "governance_note": regime.disclosure_note,
    }


def load_search_spec(path: str | Path) -> SearchSpec:
    p = Path(path).resolve()
    raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Invalid search_spec.yaml at {p}")

    base_dir = p.parent

    def _resolve_path(val: str | None) -> Path | None:
        if not val:
            return None
        cand = Path(val)
        return cand if cand.is_absolute() else (base_dir / cand).resolve()

    mods = [
        ModalitySpec(
            name=str(m["name"]),
            clinical_cost=float(m.get("clinical_cost", 0.0)),
            required=bool(m.get("required", False)),
            is_anchor=bool(m.get("is_anchor", False)),
            kind=str(m.get("kind", "auto")),
            temporal_pair_of=str(m.get("temporal_pair_of", "")),
            description=str(m.get("description", "")),
        )
        for m in raw.get("modalities", [])
    ]
    if not mods:
        raise ValueError("search_spec.yaml must declare at least one modality under `modalities`")

    spec = SearchSpec(
        study_name=str(raw["study_name"]),
        clinical_question=str(raw["clinical_question"]),
        primary_endpoint=str(raw["primary_endpoint"]),
        discovery_bank_path=_resolve_path(raw["discovery_bank_path"]),  # type: ignore[arg-type]
        locked_confirmation_path=_resolve_path(raw.get("locked_confirmation_path")),
        endpoint_type=str(raw.get("endpoint_type", "binary")).strip().lower(),
        eval_horizons=[float(x) for x in raw.get("eval_horizons", [])],
        dca_thresholds=[float(x) for x in raw.get("dca_thresholds", [0.05, 0.10, 0.15, 0.20, 0.30])],
        modalities=mods,
        temporal_policies=[str(x) for x in raw.get("temporal_policies", ["static_t0"])],
        allowed_backbones=[str(x) for x in raw.get("allowed_backbones", ["l2_logistic", "elastic_net", "hist_gbdt"])],
        allowed_fusions=[str(x) for x in raw.get("allowed_fusions", ["equal_late", "stacked_logit", "conditional_residual_anchor"])],
        allowed_missingness=[str(x) for x in raw.get("allowed_missingness", ["fold_median_plus_mask"])],
        incumbent_modality=str(raw.get("incumbent_modality", "")),
        max_evals=int(raw.get("max_evals", 20)),
        max_wall_minutes=float(raw.get("max_wall_minutes", 30.0)),
        per_eval_timeout_sec=int(raw.get("per_eval_timeout_sec", 120)),
        min_epv_adequate=float(raw.get("min_epv_adequate", 10.0)),
        min_epv_hard_floor=float(raw.get("min_epv_hard_floor", 5.0)),
        min_events_adequate=int(raw.get("min_events_adequate", 100)),
        min_events_hard_floor=int(raw.get("min_events_hard_floor", 40)),
        novelty_min_distance=float(raw.get("novelty_min_distance", 0.15)),
        paired_min_fold_win_rate=float(raw.get("paired_min_fold_win_rate", 0.55)),
        cost_penalty_weight=float(raw.get("cost_penalty_weight", 8.0)),
        epv_marginal_penalty=float(raw.get("epv_marginal_penalty", 15.0)),
        runtime_penalty_weight=float(raw.get("runtime_penalty_weight", 0.25)),
        novelty_bonus_weight=float(raw.get("novelty_bonus_weight", 5.0)),
        ucb_exploration_weight=float(raw.get("ucb_exploration_weight", 42.0)),
        parsimony_brier_se_mult=float(raw.get("parsimony_brier_se_mult", 1.0)),
        parsimony_abs_tol=float(raw.get("parsimony_abs_tol", 0.0018)),
        parsimony_max_auc_drop=float(raw.get("parsimony_max_auc_drop", 0.015)),
        drycheck_max_retries=int(raw.get("drycheck_max_retries", 2)),
        score_blind_proposer=bool(raw.get("score_blind_proposer", True)),
        plateau_scout_steps=int(raw.get("plateau_scout_steps", 4)),
        execution_tier=str(raw.get("execution_tier", "l1")).strip().lower(),
        media_store_root=_resolve_path(raw.get("media_store_root")),
        l2_max_trainable_params=int(raw.get("l2_max_trainable_params", 150_000)),
        l2_max_train_oof_auroc_gap=float(raw.get("l2_max_train_oof_auroc_gap", 0.15)),
        l2_epistemic_toll_auroc=float(raw.get("l2_epistemic_toll_auroc", 0.005)),
        l2_min_cal_slope=float(raw.get("l2_min_cal_slope", 0.65)),
        l2_max_cal_slope=float(raw.get("l2_max_cal_slope", 1.40)),
        gpu_replay_atol=float(raw.get("gpu_replay_atol", 1e-4)),
        gpu_batch_invariance_atol=float(raw.get("gpu_batch_invariance_atol", 1e-4)),
        sandbox_mode=str(raw.get("sandbox_mode", "auto")).strip().lower(),
        docker_image=str(raw.get("docker_image", "hodos-deep:latest")),
        gpu_device=str(raw.get("gpu_device", "auto")).strip().lower(),
        fast_screen_folds=int(raw.get("fast_screen_folds", 0)),
        research_kit_path=_resolve_path(raw.get("research_kit_path")) or _default_kanon_path(),
    )
    if raw.get("catalog_path"):
        spec.catalog_path = _resolve_path(raw["catalog_path"])  # type: ignore[assignment]
    return spec
