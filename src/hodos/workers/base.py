"""Base protocol for Hodos execution-plane workers (CLI agents, template generator, optional CORAL)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol


@dataclass(frozen=True)
class NodeBrief:
    node_id: str
    parent_id: str | None
    study_name: str
    clinical_question: str
    primary_endpoint: str
    modalities: list[str]
    anchor_modality: str
    temporal_policy: str
    backbone_family: str
    fusion_head: str
    missingness_policy: str
    parent_candidate_path: Path | None = None
    parent_summary: dict[str, Any] = field(default_factory=dict)
    catalog_hints: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CandidateArtifact:
    candidate_path: Path
    source_code: str
    worker_name: str
    notes: str = ""


class BaseWorker(Protocol):
    name: str

    def propose(self, brief: NodeBrief, out_dir: Path) -> CandidateArtifact:
        """Produce a runnable `candidate.py` adhering to Hodos's `get_spec`/`fit`/`predict_proba` contract."""
        ...
