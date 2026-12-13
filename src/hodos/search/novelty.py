"""Structural Novelty Gate (AST + Spec fingerprint) preventing hyperparameter-tweak spam."""

from __future__ import annotations

import ast
import hashlib
from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class NoveltyDecision:
    accepted: bool
    min_distance: float
    nearest_node_id: str | None
    ast_signature: str
    reason: str


class _HyperparamStrippingNormalizer(ast.NodeTransformer):
    """Strip numeric/string literal constants so tuning C=0.1 -> C=0.2 yields identical AST tokens."""

    def visit_Constant(self, node: ast.Constant) -> ast.AST:
        if isinstance(node.value, bool):
            return ast.copy_location(ast.Constant(value="BOOL"), node)
        if isinstance(node.value, (int, float, complex)):
            return ast.copy_location(ast.Constant(value="NUM"), node)
        return node


def extract_structural_tokens(source_code: str) -> set[str]:
    """Extract normalized AST structural shingles (node-type + call/attribute structure)."""
    tree = ast.parse(source_code)
    norm_tree = _HyperparamStrippingNormalizer().visit(tree)
    tokens: set[str] = set()
    for node in ast.walk(norm_tree):
        ntype = type(node).__name__
        if isinstance(node, ast.Call):
            fn_name = _call_name(node.func)
            tokens.add(f"CALL:{fn_name}")
        elif isinstance(node, ast.ImportFrom):
            tokens.add(f"IMP:{node.module}:{','.join(sorted(a.name for a in node.names))}")
        elif isinstance(node, ast.Import):
            tokens.add(f"IMP:{','.join(sorted(a.name for a in node.names))}")
        elif isinstance(node, ast.FunctionDef):
            tokens.add(f"DEF:{node.name}:{len(node.args.args)}")
        elif isinstance(node, ast.ClassDef):
            tokens.add(f"CLS:{node.name}")
        elif isinstance(node, (ast.For, ast.If, ast.Try, ast.ListComp)):
            tokens.add(f"CTRL:{ntype}")
    return tokens


def _call_name(expr: ast.AST) -> str:
    if isinstance(expr, ast.Name):
        return expr.id
    if isinstance(expr, ast.Attribute):
        return f"{_call_name(expr.value)}.{expr.attr}"
    return type(expr).__name__


def encode_signature(tokens: set[str]) -> str:
    """Serialize structural tokens deterministically for SQLite storage."""
    return "|".join(sorted(tokens))


def decode_signature(sig: str) -> set[str]:
    return set(sig.split("|")) if sig else set()


def jaccard_distance(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 0.0
    union = len(a | b)
    return 1.0 - (len(a & b) / union) if union else 0.0


def canonical_spec_signature(
    modalities: list[str],
    temporal_policy: str,
    backbone_family: str,
    fusion_head: str,
    missingness_policy: str,
) -> str:
    payload = "|".join(
        [
            ",".join(sorted(modalities)),
            temporal_policy,
            backbone_family,
            fusion_head,
            missingness_policy,
        ]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16] + ":" + payload


def check_structural_novelty(
    *,
    source_code: str,
    spec_tokens: set[str],
    existing_ast_signatures: Iterable[tuple[str, str]],
    min_distance: float = 0.15,
) -> NoveltyDecision:
    """Reject near-duplicate candidates (e.g. changing only C=0.1 -> C=0.2) before grading.

    Architectural axis changes (different modality subset, backbone family, fusion head,
    missingness policy, or temporal policy) are inherently structurally distinct and are
    never falsely rejected; AST-level Jaccard rejection protects against hyperparameter-only
    tweaks sharing the same architectural spec or near-identical free-form LLM edits.
    """
    ast_tokens = extract_structural_tokens(source_code)
    spec_prefixed = {f"SPEC:{t}" for t in spec_tokens}
    combined = ast_tokens | spec_prefixed
    sig_str = encode_signature(combined)

    existing = list(existing_ast_signatures)
    if not existing:
        return NoveltyDecision(
            accepted=True,
            min_distance=1.0,
            nearest_node_id=None,
            ast_signature=sig_str,
            reason="first_candidate_in_frontier",
        )

    best_dist = 1.0
    nearest_id: str | None = None
    same_spec_nearest_dist = 1.0
    same_spec_nearest_id: str | None = None

    for nid, other_sig in existing:
        other_tokens = decode_signature(other_sig)
        other_spec = {t for t in other_tokens if t.startswith("SPEC:")}
        other_ast = other_tokens - other_spec
        ast_d = jaccard_distance(ast_tokens, other_ast)
        spec_d = jaccard_distance(spec_prefixed, other_spec)
        # Blend structural AST distance (60%) + architectural axis distance (40%)
        blended_d = 0.60 * ast_d + 0.40 * spec_d
        if blended_d < best_dist:
            best_dist = blended_d
            nearest_id = nid
        if other_spec == spec_prefixed and ast_d < same_spec_nearest_dist:
            same_spec_nearest_dist = ast_d
            same_spec_nearest_id = nid

    # Reject if same architectural spec with near-identical AST (pure hyperparam tweak)
    if same_spec_nearest_id is not None and same_spec_nearest_dist < min_distance:
        return NoveltyDecision(
            accepted=False,
            min_distance=round(same_spec_nearest_dist, 4),
            nearest_node_id=same_spec_nearest_id,
            ast_signature=sig_str,
            reason=(
                f"hyperparam_duplicate_of_{same_spec_nearest_id} "
                f"(ast_dist={same_spec_nearest_dist:.3f} < {min_distance:.3f})"
            ),
        )

    return NoveltyDecision(
        accepted=True,
        min_distance=round(best_dist, 4),
        nearest_node_id=nearest_id,
        ast_signature=sig_str,
        reason="structurally_novel",
    )
