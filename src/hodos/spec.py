"""Problem contract (`search_spec.yaml`), Discovery/Confirmation interlock, and E-tiered governance."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml


@dataclass(frozen=True)
class ModalitySpec:
    name: str
    clinical_cost: float = 0.0
    required: bool = False
    is_anchor: bool = False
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
    research_kit_path: Path = Path("/Users/yixian/Projects/research-kit")
    catalog_path: Path = Path(__file__).resolve().parents[2] / "catalog" / "methods.yaml"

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


def validate_discovery_bank_and_interlock(spec: SearchSpec) -> dict[str, Any]:
    """Verify Discovery bank schema, Confirmation hash mutex, and event-count governance."""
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
        required_keys = {"y", "groups", "folds"}
        missing = required_keys - files
        if missing:
            raise ValueError(f"Discovery bank missing required arrays: {sorted(missing)}")
        y = np.asarray(loaded["y"], dtype=np.int64)
        folds = np.asarray(loaded["folds"])
        groups = np.asarray(loaded["groups"])
        if not (len(y) == len(folds) == len(groups)):
            raise ValueError("Discovery bank arrays y/groups/folds length mismatch")
        if not set(np.unique(y).tolist()).issubset({0, 1}):
            raise ValueError("Discovery bank y must be binary {0, 1}")

        for m in spec.modalities:
            key = f"X_{m.name}"
            if key not in files:
                raise ValueError(f"Discovery bank missing declared modality matrix: {key}")
            mat = np.asarray(loaded[key])
            if mat.ndim != 2 or mat.shape[0] != len(y):
                raise ValueError(f"Modality matrix {key} must be 2D with {len(y)} rows, got {mat.shape}")

        # Verify unit disjointness across Discovery vs Locked Confirmation if present
        if spec.locked_confirmation_path is not None and spec.locked_confirmation_path.is_file():
            with np.load(spec.locked_confirmation_path, allow_pickle=False) as conf_loaded:
                if "groups" in conf_loaded.files:
                    overlap = set(groups.tolist()) & set(np.asarray(conf_loaded["groups"]).tolist())
                    if overlap:
                        raise ValueError(
                            f"SECURITY VIOLATION: {len(overlap)} group IDs overlap between Discovery and Locked Confirmation!"
                        )

        events = int(min(np.sum(y == 1), np.sum(y == 0)))
        n_sites = int(len(np.unique(folds)))
        n_samples = int(len(y))
        n_groups = int(len(np.unique(groups)))

    regime = determine_governance_regime(events=events, n_sites=n_sites)
    effective_max_evals = min(spec.max_evals, regime.max_evals_allowed)
    if spec.max_evals > regime.max_evals_allowed:
        spec.max_evals = effective_max_evals

    return {
        "discovery_bank_path": str(disc_path),
        "discovery_bank_sha256": disc_sha,
        "locked_confirmation_path": str(spec.locked_confirmation_path.resolve()) if spec.locked_confirmation_path else None,
        "locked_confirmation_sha256": confirm_sha,
        "locked_confirmation_access_permitted": False,
        "n_samples": n_samples,
        "n_groups": n_groups,
        "n_events_minority": events,
        "n_folds_or_sites": n_sites,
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
        research_kit_path=_resolve_path(raw.get("research_kit_path")) or Path("/Users/yixian/Projects/research-kit"),
    )
    if raw.get("catalog_path"):
        spec.catalog_path = _resolve_path(raw["catalog_path"])  # type: ignore[assignment]
    return spec
