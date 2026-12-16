"""Atomic SQLite frontier ledger and 1-SE Non-Inferiority Two-Track Pareto Frontier selector."""

from __future__ import annotations

import json
import math
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _is_cal_healthy(row: dict[str, Any]) -> bool:
    cs = row.get("cal_slope")
    if cs is None:
        return False
    try:
        val = float(cs)
    except (TypeError, ValueError):
        return False
    return math.isfinite(val) and (0.75 <= val <= 1.30)


class FrontierStore:
    """Persistent SQLite ledger storing exploration nodes, evaluations, operator stats, and receipts."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS run_meta (
                    key TEXT PRIMARY KEY,
                    value_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS nodes (
                    node_id TEXT PRIMARY KEY,
                    parent_id TEXT,
                    expansion_axis TEXT DEFAULT 'seed',
                    modalities_json TEXT NOT NULL,
                    temporal_policy TEXT NOT NULL,
                    backbone_family TEXT NOT NULL,
                    fusion_head TEXT NOT NULL,
                    missingness_policy TEXT NOT NULL,
                    spec_signature TEXT NOT NULL,
                    ast_signature TEXT,
                    candidate_path TEXT,
                    worker_name TEXT,
                    status TEXT NOT NULL,
                    status_reason TEXT,
                    novelty_score REAL,
                    priority_score REAL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS evaluations (
                    eval_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    node_id TEXT NOT NULL,
                    hard_gates_passed INTEGER NOT NULL,
                    fail_reason TEXT,
                    auroc REAL,
                    brier_score REAL,
                    log_loss REAL,
                    cal_slope REAL,
                    d_auroc REAL,
                    d_brier REAL,
                    d_log_loss REAL,
                    delong_p REAL,
                    q_fold_win REAL,
                    fold_std_ll REAL,
                    epv REAL,
                    epv_tier TEXT,
                    modality_cost REAL,
                    trainable_params INTEGER,
                    walltime_sec REAL,
                    utility_score REAL,
                    composite_priority REAL,
                    receipt_sha256 TEXT,
                    receipt_path TEXT,
                    details_json TEXT,
                    evaluated_at TEXT NOT NULL,
                    FOREIGN KEY (node_id) REFERENCES nodes(node_id)
                );
                """
            )
            cols = {r["name"] for r in conn.execute("PRAGMA table_info(nodes)").fetchall()}
            node_migrations = [
                ("expansion_axis", "TEXT DEFAULT 'seed'"),
                ("execution_tier", "TEXT DEFAULT 'l1'"),
                ("lane_id", "TEXT"),
                ("sprint_id", "TEXT"),
                ("commit_sha", "TEXT"),
            ]
            for col_name, col_def in node_migrations:
                if col_name not in cols:
                    conn.execute(f"ALTER TABLE nodes ADD COLUMN {col_name} {col_def}")

            eval_cols = {r["name"] for r in conn.execute("PRAGMA table_info(evaluations)").fetchall()}
            eval_migrations = [
                ("execution_tier", "TEXT DEFAULT 'l1'"),
                ("eval_scope", "TEXT DEFAULT 'full'"),
                ("folds_evaluated", "INTEGER"),
                ("train_oof_gap", "REAL"),
                ("trainable_neural_params", "INTEGER"),
                ("frozen_backbone_params", "INTEGER"),
                ("ladder_tier", "TEXT"),
            ]
            for col_name, col_def in eval_migrations:
                if col_name not in eval_cols:
                    conn.execute(f"ALTER TABLE evaluations ADD COLUMN {col_name} {col_def}")

    def set_meta(self, key: str, value: Any) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO run_meta (key, value_json) VALUES (?, ?)",
                (key, json.dumps(value, ensure_ascii=False)),
            )

    def get_meta(self, key: str, default: Any = None) -> Any:
        with self._connect() as conn:
            row = conn.execute("SELECT value_json FROM run_meta WHERE key = ?", (key,)).fetchone()
            return json.loads(row["value_json"]) if row else default

    def add_node(
        self,
        *,
        node_id: str,
        parent_id: str | None,
        modalities: list[str],
        temporal_policy: str,
        backbone_family: str,
        fusion_head: str,
        missingness_policy: str,
        spec_signature: str,
        expansion_axis: str = "seed",
        status: str = "PENDING",
        status_reason: str | None = None,
        priority_score: float = 0.0,
        execution_tier: str = "l1",
        lane_id: str | None = None,
        sprint_id: str | None = None,
        commit_sha: str | None = None,
    ) -> None:
        now = utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO nodes (
                    node_id, parent_id, expansion_axis, modalities_json, temporal_policy,
                    backbone_family, fusion_head, missingness_policy,
                    spec_signature, status, status_reason, priority_score,
                    execution_tier, lane_id, sprint_id, commit_sha,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    node_id,
                    parent_id,
                    expansion_axis,
                    json.dumps(sorted(modalities)),
                    temporal_policy,
                    backbone_family,
                    fusion_head,
                    missingness_policy,
                    spec_signature,
                    status,
                    status_reason,
                    priority_score,
                    execution_tier,
                    lane_id,
                    sprint_id,
                    commit_sha,
                    now,
                    now,
                ),
            )

    def update_node(self, node_id: str, **fields: Any) -> None:
        if not fields:
            return
        fields["updated_at"] = utc_now()
        cols = ", ".join(f"{k} = ?" for k in fields)
        vals = list(fields.values()) + [node_id]
        with self._connect() as conn:
            conn.execute(f"UPDATE nodes SET {cols} WHERE node_id = ?", vals)

    def record_evaluation(self, node_id: str, rec: dict[str, Any]) -> int:
        now = utc_now()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO evaluations (
                    node_id, hard_gates_passed, fail_reason, auroc, brier_score, log_loss,
                    cal_slope, d_auroc, d_brier, d_log_loss, delong_p, q_fold_win, fold_std_ll,
                    epv, epv_tier, modality_cost, trainable_params, walltime_sec,
                    utility_score, composite_priority, receipt_sha256, receipt_path,
                    details_json, execution_tier, eval_scope, folds_evaluated,
                    train_oof_gap, trainable_neural_params, frozen_backbone_params,
                    ladder_tier, evaluated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    node_id,
                    1 if rec.get("hard_gates_passed") else 0,
                    rec.get("fail_reason"),
                    rec.get("auroc"),
                    rec.get("brier_score"),
                    rec.get("log_loss"),
                    rec.get("cal_slope"),
                    rec.get("d_auroc"),
                    rec.get("d_brier"),
                    rec.get("d_log_loss"),
                    rec.get("delong_p"),
                    rec.get("q_fold_win"),
                    rec.get("fold_std_ll"),
                    rec.get("epv"),
                    rec.get("epv_tier"),
                    rec.get("modality_cost"),
                    rec.get("trainable_params"),
                    rec.get("walltime_sec"),
                    rec.get("utility_score"),
                    rec.get("composite_priority"),
                    rec.get("receipt_sha256"),
                    rec.get("receipt_path"),
                    json.dumps(rec.get("details", {}), ensure_ascii=False),
                    rec.get("execution_tier", "l1"),
                    rec.get("eval_scope", "full"),
                    rec.get("folds_evaluated"),
                    rec.get("train_oof_gap"),
                    rec.get("trainable_neural_params"),
                    rec.get("frozen_backbone_params"),
                    rec.get("ladder_tier"),
                    now,
                ),
            )
            return int(cur.lastrowid)

    def count_real_evaluations(self) -> int:
        with self._connect() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM evaluations").fetchone()[0])

    def list_nodes_with_evals(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT n.*, e.execution_tier AS eval_execution_tier,
                       e.eval_id, e.hard_gates_passed, e.fail_reason,
                       e.auroc, e.brier_score, e.log_loss, e.cal_slope,
                       e.d_auroc, e.d_brier, e.d_log_loss, e.delong_p, e.q_fold_win,
                       e.fold_std_ll, e.epv, e.epv_tier, e.modality_cost, e.trainable_params,
                       e.walltime_sec, e.utility_score, e.composite_priority,
                       e.receipt_sha256, e.receipt_path, e.details_json,
                       e.eval_scope, e.folds_evaluated, e.train_oof_gap,
                       e.trainable_neural_params, e.frozen_backbone_params, e.ladder_tier
                FROM nodes n
                LEFT JOIN evaluations e
                  ON e.eval_id = (
                      SELECT MAX(e2.eval_id) FROM evaluations e2 WHERE e2.node_id = n.node_id
                  )
                ORDER BY n.created_at ASC
                """
            ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                eval_tier = d.pop("eval_execution_tier", None)
                d["execution_tier"] = eval_tier or d.get("execution_tier") or "l1"
                d["modalities"] = json.loads(d["modalities_json"])
                raw_det = d.get("details_json")
                try:
                    d["details"] = json.loads(raw_det) if raw_det else {}
                except Exception:
                    d["details"] = {}
                out.append(d)
            return out

    def get_node(self, node_id: str) -> dict[str, Any] | None:
        for row in self.list_nodes_with_evals():
            if row["node_id"] == node_id:
                return row
        return None

    def get_explored_signatures(self) -> tuple[set[str], list[tuple[str, str]]]:
        """Return permanently explored spec_signatures (excluding transient crashes/interrupted states) and ASTs."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT node_id, spec_signature, ast_signature
                FROM nodes
                WHERE status NOT IN ('REJECTED_DUPLICATE', 'WORKER_ERROR', 'PROPOSING', 'EVALUATING', 'PENDING')
                """
            ).fetchall()
        spec_sigs = {r["spec_signature"] for r in rows}
        ast_sigs = [(r["node_id"], r["ast_signature"]) for r in rows if r["ast_signature"]]
        return spec_sigs, ast_sigs

    def operator_axis_counts(self) -> dict[str, int]:
        """Count evaluated nodes per expansion axis for UCB exploration bonus & Akribeia TTL telemetry."""
        counts: dict[str, int] = {}
        for r in self.list_nodes_with_evals():
            if r.get("eval_id") is not None:
                ax = str(r.get("expansion_axis") or "seed")
                counts[ax] = counts.get(ax, 0) + 1
        return counts

    def compute_two_track_pareto(
        self,
        *,
        brier_se_mult: float = 1.0,
        brier_abs_tol: float = 0.0018,
        max_auc_drop: float = 0.015,
    ) -> dict[str, Any]:
        """Compute Issue #3 Two-Track Pareto Output with 1-SE Non-Inferiority Parsimony Selection.

        Excludes `PRUNED_NO_INCREMENTAL_GAIN` branches from championship contention, applies
        4-tier calibration/EPV fallback (never treating missing `cal_slope` as healthy when finite
        slopes exist), and enforces non-inferiority of Track 2 against Track 1 as well as incumbent.
        """
        rows = self.list_nodes_with_evals()
        # Only full-K evaluations may contend for the Pareto frontier or championship (never fast-screen probes!)
        passed = [
            r
            for r in rows
            if r.get("hard_gates_passed") == 1 and str(r.get("eval_scope") or "full") == "full"
        ]
        if not passed:
            return {"reliable_anchor": None, "frontier_champion": None, "pareto_set": []}

        # Exclude paired-pruned dead-end branches AND L2/L3 candidates failing L1 Epistemic Toll when L1 passes exist
        unpruned = [r for r in passed if r.get("status") != "PRUNED_NO_INCREMENTAL_GAIN"]
        eligible_raw = unpruned if unpruned else passed
        has_l1_pass = any(str(r.get("execution_tier") or "l1").lower() == "l1" for r in eligible_raw)

        def _passes_epistemic_toll(r: dict[str, Any]) -> bool:
            if not has_l1_pass or str(r.get("execution_tier") or "l1").lower() == "l1":
                return True
            toll = (r.get("details") or {}).get("epistemic_toll") or {}
            if toll.get("applicable") and not toll.get("toll_passed", True):
                return False
            return True

        toll_ok = [r for r in eligible_raw if _passes_epistemic_toll(r)]
        eligible = toll_ok if toll_ok else eligible_raw

        pareto = []
        for a in eligible:
            dominated = False
            for b in eligible:
                if a["node_id"] == b["node_id"]:
                    continue
                b_ll = -(b["log_loss"] if b["log_loss"] is not None else 1e9)
                a_ll = -(a["log_loss"] if a["log_loss"] is not None else 1e9)
                b_auc = float(b["auroc"]) if b.get("auroc") is not None else 0.0
                a_auc = float(a["auroc"]) if a.get("auroc") is not None else 0.0
                b_cost = -(b["modality_cost"] if b["modality_cost"] is not None else 1e9)
                a_cost = -(a["modality_cost"] if a["modality_cost"] is not None else 1e9)
                b_nov = b["novelty_score"] if b["novelty_score"] is not None else 0.0
                a_nov = a["novelty_score"] if a["novelty_score"] is not None else 0.0
                if (b_ll >= a_ll and b_auc >= a_auc and b_cost >= a_cost and b_nov >= a_nov) and (
                    b_ll > a_ll or b_auc > a_auc or b_cost > a_cost or b_nov > a_nov
                ):
                    dominated = True
                    break
            if not dominated:
                pareto.append(a)

        # Track 1: 4-Tier Calibration & EPV Fallback (never dropping calibration check on marginal-EPV cohorts!)
        tier1 = [r for r in eligible if r.get("epv_tier") == "adequate" and _is_cal_healthy(r)]
        tier2 = [r for r in eligible if _is_cal_healthy(r)]
        tier3 = [r for r in eligible if r.get("epv_tier") == "adequate"]
        pool_t1 = tier1 or tier2 or tier3 or eligible

        briers = [float(r["brier_score"]) for r in pool_t1 if r.get("brier_score") is not None]
        aucs = [float(r["auroc"]) for r in pool_t1 if r.get("auroc") is not None]
        best_brier = min(briers) if briers else 1e9
        best_auc = max(aucs) if aucs else 0.0

        best_brier_row = min(
            pool_t1,
            key=lambda r: float(r["brier_score"]) if r.get("brier_score") is not None else 1e9,
        )
        fold_briers = best_brier_row.get("details", {}).get("fold_briers", [])
        if isinstance(fold_briers, list) and len(fold_briers) >= 2:
            se_brier = float(np.std(np.asarray(fold_briers, dtype=np.float64), ddof=1) / np.sqrt(len(fold_briers)))
        else:
            se_brier = brier_abs_tol

        brier_tol = max(brier_abs_tol, brier_se_mult * se_brier)
        non_inf_t1 = [
            r for r in pool_t1
            if (r.get("brier_score") is None or float(r["brier_score"]) <= best_brier + brier_tol)
            and (r.get("auroc") is None or float(r["auroc"]) >= best_auc - max_auc_drop)
        ]
        cand_t1 = non_inf_t1 if non_inf_t1 else pool_t1
        reliable_anchor = sorted(
            cand_t1,
            key=lambda r: (
                round(float(r["modality_cost"]), 4) if r.get("modality_cost") is not None else 1e9,
                len(r["modalities"]),
                -(float(r["epv"]) if r.get("epv") is not None else 0.0),
                int(r["trainable_params"]) if r.get("trainable_params") is not None else 10**9,
                float(r["brier_score"]) if r.get("brier_score") is not None else 1e9,
                -(float(r["auroc"]) if r.get("auroc") is not None else 0.0),
            ),
        )[0]

        anc_brier = float(reliable_anchor["brier_score"]) if reliable_anchor.get("brier_score") is not None else 1e9
        anc_auc = float(reliable_anchor["auroc"]) if reliable_anchor.get("auroc") is not None else 0.0

        # Track 2: Frontier / High-Novelty Champion (must be non-inferior vs BOTH incumbent AND reliable_anchor)
        non_inferior_t2 = [
            r for r in eligible
            if (r.get("d_log_loss") is None or float(r["d_log_loss"]) >= -0.003)
            and (r.get("d_auroc") is None or float(r["d_auroc"]) >= -0.005)
            and (r.get("brier_score") is None or float(r["brier_score"]) <= anc_brier + 1.5 * brier_tol)
            and (r.get("auroc") is None or float(r["auroc"]) >= anc_auc - max_auc_drop)
        ]
        pool_t2 = non_inferior_t2 if non_inferior_t2 else [reliable_anchor]

        def _t2_rank_key(r: dict[str, Any]) -> float:
            util = float(r["utility_score"]) if r.get("utility_score") is not None else -1e9
            nov = float(r["novelty_score"]) if r.get("novelty_score") is not None else 0.0
            return -(util + 15.0 * nov + 0.5 * len(r["modalities"]))

        ranked_t2 = sorted(pool_t2, key=_t2_rank_key)
        frontier_champion = ranked_t2[0]
        if len(ranked_t2) >= 2 and frontier_champion["node_id"] == reliable_anchor["node_id"]:
            alt = [r for r in ranked_t2 if r["node_id"] != reliable_anchor["node_id"]]
            if alt:
                frontier_champion = alt[0]

        return {
            "reliable_anchor": reliable_anchor,
            "frontier_champion": frontier_champion,
            "pareto_set": pareto,
            "brier_non_inferiority_tol": round(brier_tol, 6),
        }
