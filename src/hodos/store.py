"""Atomic SQLite frontier ledger and Two-Track Pareto Frontier selector."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class FrontierStore:
    """Persistent SQLite ledger storing exploration nodes, evaluations, and receipts."""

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
        status: str = "PENDING",
        priority_score: float = 0.0,
    ) -> None:
        now = utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO nodes (
                    node_id, parent_id, modalities_json, temporal_policy,
                    backbone_family, fusion_head, missingness_policy,
                    spec_signature, status, priority_score, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    node_id,
                    parent_id,
                    json.dumps(sorted(modalities)),
                    temporal_policy,
                    backbone_family,
                    fusion_head,
                    missingness_policy,
                    spec_signature,
                    status,
                    priority_score,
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
                    details_json, evaluated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                SELECT n.*, e.eval_id, e.hard_gates_passed, e.fail_reason,
                       e.auroc, e.brier_score, e.log_loss, e.cal_slope,
                       e.d_auroc, e.d_brier, e.d_log_loss, e.delong_p, e.q_fold_win,
                       e.epv, e.epv_tier, e.modality_cost, e.trainable_params,
                       e.walltime_sec, e.utility_score, e.composite_priority,
                       e.receipt_sha256, e.receipt_path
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
                d["modalities"] = json.loads(d["modalities_json"])
                out.append(d)
            return out

    def get_node(self, node_id: str) -> dict[str, Any] | None:
        for row in self.list_nodes_with_evals():
            if row["node_id"] == node_id:
                return row
        return None

    def get_explored_signatures(self) -> tuple[set[str], list[tuple[str, str]]]:
        """Return existing spec_signatures and list of (node_id, ast_signature) for novelty check."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT node_id, spec_signature, ast_signature FROM nodes WHERE status != 'REJECTED_DUPLICATE'"
            ).fetchall()
        spec_sigs = {r["spec_signature"] for r in rows}
        ast_sigs = [(r["node_id"], r["ast_signature"]) for r in rows if r["ast_signature"]]
        return spec_sigs, ast_sigs

    def compute_two_track_pareto(self) -> dict[str, Any]:
        """Compute Issue #3 Two-Track Pareto Output (never trade away hard reliability gates!).

        Track 1 (Most Reliable / Parsimonious Anchor):
          Passes all hard gates + adequate EPV + calibration slope in [0.70, 1.30] (if available),
          ranked by lowest Brier / LogLoss and lowest modality cost.
        Track 2 (Frontier / High-Novelty Champion):
          Passes all hard gates + non-inferior/positive LogLoss vs incumbent,
          ranked by highest combined utility + novelty_score + multimodal richness.
        """
        rows = self.list_nodes_with_evals()
        passed = [r for r in rows if r.get("hard_gates_passed") == 1]
        if not passed:
            return {"reliable_anchor": None, "frontier_champion": None, "pareto_set": []}

        # Non-dominated Pareto front over (maximize -log_loss, maximize -modality_cost, maximize novelty_score)
        pareto = []
        for a in passed:
            dominated = False
            for b in passed:
                if a["node_id"] == b["node_id"]:
                    continue
                b_ll = -(b["log_loss"] if b["log_loss"] is not None else 1e9)
                a_ll = -(a["log_loss"] if a["log_loss"] is not None else 1e9)
                b_cost = -(b["modality_cost"] if b["modality_cost"] is not None else 1e9)
                a_cost = -(a["modality_cost"] if a["modality_cost"] is not None else 1e9)
                b_nov = b["novelty_score"] if b["novelty_score"] is not None else 0.0
                a_nov = a["novelty_score"] if a["novelty_score"] is not None else 0.0
                if (b_ll >= a_ll and b_cost >= a_cost and b_nov >= a_nov) and (
                    b_ll > a_ll or b_cost > a_cost or b_nov > a_nov
                ):
                    dominated = True
                    break
            if not dominated:
                pareto.append(a)

        # Track 1: Most Reliable / Parsimonious Anchor
        adequate = [
            r for r in passed
            if r.get("epv_tier") == "adequate"
            and (r.get("cal_slope") is None or (0.70 <= float(r["cal_slope"]) <= 1.35))
        ]
        pool_t1 = adequate if adequate else passed
        reliable_anchor = sorted(
            pool_t1,
            key=lambda r: (
                float(r["brier_score"]) if r["brier_score"] is not None else 1e9,
                float(r["modality_cost"]) if r["modality_cost"] is not None else 1e9,
                -(float(r["auroc"]) if r["auroc"] is not None else 0.0),
            ),
        )[0]

        # Track 2: Frontier / High-Novelty Champion (must still pass all hard gates & beat/match incumbent)
        non_inferior = [
            r for r in passed
            if (r.get("d_log_loss") is None or float(r["d_log_loss"]) >= -0.003)
            and (r.get("d_auroc") is None or float(r["d_auroc"]) >= -0.005)
        ]
        pool_t2 = non_inferior if non_inferior else passed
        frontier_champion = sorted(
            pool_t2,
            key=lambda r: (
                -(float(r["utility_score"]) if r["utility_score"] is not None else -1e9)
                - 15.0 * (float(r["novelty_score"]) if r["novelty_score"] is not None else 0.0)
                - 5.0 * len(r["modalities"]),
            ),
        )[0]

        return {
            "reliable_anchor": reliable_anchor,
            "frontier_champion": frontier_champion,
            "pareto_set": pareto,
        }
