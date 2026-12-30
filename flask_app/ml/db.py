"""Lightweight SQLite persistence for prediction history & downloadable reports."""
from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from typing import Optional

from .config import ARTIFACTS_DIR, REPORTS_DB_PATH


def init_db() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(REPORTS_DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                mode_key TEXT NOT NULL,
                requested_model TEXT NOT NULL,
                donor_prob REAL NOT NULL,
                donor_label TEXT NOT NULL,
                multi_prob REAL NOT NULL,
                multi_label TEXT NOT NULL,
                age TEXT,
                gender TEXT,
                opo TEXT,
                payload_json TEXT NOT NULL
            )
            """
        )
        conn.commit()


def save_prediction(result: dict) -> str:
    init_db()
    pred_id = uuid.uuid4().hex[:12]
    created_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    raw = result.get("raw_input_values", {})
    result_to_store = dict(result)
    result_to_store["prediction_id"] = pred_id
    result_to_store["created_at"] = created_at

    with sqlite3.connect(REPORTS_DB_PATH) as conn:
        conn.execute(
            """
            INSERT INTO predictions (
                id, created_at, mode_key, requested_model,
                donor_prob, donor_label, multi_prob, multi_label,
                age, gender, opo, payload_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                pred_id,
                created_at,
                result["mode_key"],
                result["requested_model"],
                result["donor_selection"]["probability"],
                result["donor_selection"]["predicted_label_opt"],
                result["multi_organ"]["probability"],
                result["multi_organ"]["predicted_label_opt"],
                str(raw.get("Age", "—")),
                str(raw.get("Gender", "—")),
                str(raw.get("OPO", "—")),
                json.dumps(result_to_store),
            ),
        )
        conn.commit()
    return pred_id


def list_predictions(limit: int = 50) -> list[dict]:
    init_db()
    with sqlite3.connect(REPORTS_DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT id, created_at, mode_key, requested_model,
                   donor_prob, donor_label, multi_prob, multi_label,
                   age, gender, opo
            FROM predictions
            ORDER BY created_at DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [dict(r) for r in rows]


def get_prediction(pred_id: str) -> Optional[dict]:
    init_db()
    with sqlite3.connect(REPORTS_DB_PATH) as conn:
        row = conn.execute(
            "SELECT payload_json FROM predictions WHERE id = ?",
            (pred_id,),
        ).fetchone()
    if not row:
        return None
    return json.loads(row[0])


def delete_prediction(pred_id: str) -> bool:
    init_db()
    with sqlite3.connect(REPORTS_DB_PATH) as conn:
        cur = conn.execute("DELETE FROM predictions WHERE id = ?", (pred_id,))
        conn.commit()
        return cur.rowcount > 0
