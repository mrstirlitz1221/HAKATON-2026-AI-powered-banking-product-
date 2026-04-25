from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent
INSTANCE_DIR = BASE_DIR / "instance"
DB_PATH = INSTANCE_DIR / "credit_scoring.db"


def get_connection() -> sqlite3.Connection:
    INSTANCE_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def _column_exists(conn: sqlite3.Connection, table: str, column: str) -> bool:
    return any(row[1] == column for row in conn.execute(f"PRAGMA table_info({table})").fetchall())


def init_db() -> None:
    with get_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS credit_applications (
                id TEXT PRIMARY KEY,
                applicant_name TEXT,
                personal_number TEXT NOT NULL DEFAULT '',
                age REAL NOT NULL,
                monthly_income REAL NOT NULL,
                employment_years REAL NOT NULL,
                loan_amount REAL NOT NULL,
                loan_term_months REAL NOT NULL,
                interest_rate REAL NOT NULL,
                past_due_30d REAL NOT NULL,
                inquiries_6m REAL NOT NULL,
                probability_default REAL NOT NULL,
                probability_non_default REAL NOT NULL,
                prediction INTEGER NOT NULL,
                prediction_label TEXT NOT NULL,
                risk_level TEXT NOT NULL,
                decision TEXT NOT NULL,
                decision_code TEXT NOT NULL,
                status_reason TEXT,
                warnings TEXT,
                validation_errors TEXT,
                explanations TEXT,
                model_response TEXT,
                created_at TEXT NOT NULL
            )
            """
        )
        if not _column_exists(conn, "credit_applications", "personal_number"):
            conn.execute("ALTER TABLE credit_applications ADD COLUMN personal_number TEXT NOT NULL DEFAULT ''")
        conn.commit()


def _json_dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)


def _json_load(value: str | None, default: Any) -> Any:
    if not value:
        return default
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return default


def row_to_dict(row: sqlite3.Row) -> dict:
    data = dict(row)
    data["warnings"] = _json_load(data.get("warnings"), [])
    data["validation_errors"] = _json_load(data.get("validation_errors"), [])
    data["explanations"] = _json_load(data.get("explanations"), [])
    data["model_response"] = _json_load(data.get("model_response"), {})
    return data


def create_application(applicant_name: str | None, personal_number: str | None, input_data: dict, result: dict) -> dict:
    item_id = str(uuid.uuid4())
    created_at = datetime.now().isoformat(timespec="seconds")
    personal_number = str(personal_number or "").strip()

    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO credit_applications (
                id, applicant_name, personal_number, age, monthly_income, employment_years, loan_amount,
                loan_term_months, interest_rate, past_due_30d, inquiries_6m,
                probability_default, probability_non_default, prediction, prediction_label,
                risk_level, decision, decision_code, status_reason, warnings,
                validation_errors, explanations, model_response, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                item_id,
                applicant_name,
                personal_number,
                input_data["age"],
                input_data["monthly_income"],
                input_data["employment_years"],
                input_data["loan_amount"],
                input_data["loan_term_months"],
                input_data["interest_rate"],
                input_data["past_due_30d"],
                input_data["inquiries_6m"],
                result["probability_default"],
                result["probability_non_default"],
                result["prediction"],
                result["prediction_label"],
                result["risk_level"],
                result["decision"],
                result["decision_code"],
                result["status_reason"],
                _json_dump(result.get("warnings", [])),
                _json_dump(result.get("validation_errors", [])),
                _json_dump(result.get("explanations", [])),
                _json_dump(result),
                created_at,
            ),
        )
        conn.commit()

    saved = get_application(item_id)
    if saved is None:
        raise RuntimeError("Не удалось сохранить заявку")
    return saved


def list_applications(limit: int = 50) -> list[dict]:
    with get_connection() as conn:
        rows = conn.execute("SELECT * FROM credit_applications ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
    return [row_to_dict(row) for row in rows]


def get_application(item_id: str) -> dict | None:
    with get_connection() as conn:
        row = conn.execute("SELECT * FROM credit_applications WHERE id = ?", (item_id,)).fetchone()
    return row_to_dict(row) if row else None


def find_application(query: str) -> dict | None:
    query = str(query or "").strip()
    if not query:
        return None
    with get_connection() as conn:
        row = conn.execute(
            "SELECT * FROM credit_applications WHERE id = ? OR personal_number = ? ORDER BY created_at DESC LIMIT 1",
            (query, query),
        ).fetchone()
        if not row and len(query) >= 4:
            row = conn.execute(
                "SELECT * FROM credit_applications WHERE id LIKE ? ORDER BY created_at DESC LIMIT 1",
                (query + "%",),
            ).fetchone()
    return row_to_dict(row) if row else None


def clear_applications() -> int:
    with get_connection() as conn:
        cursor = conn.execute("DELETE FROM credit_applications")
        conn.commit()
        return cursor.rowcount


def dashboard() -> dict:
    with get_connection() as conn:
        total = conn.execute("SELECT COUNT(*) FROM credit_applications").fetchone()[0]
        approved = conn.execute("SELECT COUNT(*) FROM credit_applications WHERE decision_code = 'APPROVE'").fetchone()[0]
        manual = conn.execute("SELECT COUNT(*) FROM credit_applications WHERE decision_code = 'MANUAL_REVIEW'").fetchone()[0]
        rejected = conn.execute("SELECT COUNT(*) FROM credit_applications WHERE decision_code = 'REJECT'").fetchone()[0]
        avg_prob = conn.execute("SELECT AVG(probability_default) FROM credit_applications").fetchone()[0] or 0
        total_loan = conn.execute("SELECT SUM(loan_amount) FROM credit_applications").fetchone()[0] or 0
        avg_loan = conn.execute("SELECT AVG(loan_amount) FROM credit_applications").fetchone()[0] or 0
        rows = conn.execute("SELECT * FROM credit_applications ORDER BY created_at DESC LIMIT 5").fetchall()

    return {
        "total_applications": int(total),
        "approved": int(approved),
        "manual_review": int(manual),
        "rejected": int(rejected),
        "avg_default_probability": round(float(avg_prob), 4),
        "total_loan_amount": round(float(total_loan), 2),
        "avg_loan_amount": round(float(avg_loan), 2),
        "recent_applications": [row_to_dict(row) for row in rows],
    }


def report_summary() -> dict:
    apps = list_applications(limit=100000)
    base = dashboard()
    if apps:
        avg_income = sum(float(x["monthly_income"]) for x in apps) / len(apps)
        avg_age = sum(float(x["age"]) for x in apps) / len(apps)
    else:
        avg_income = 0
        avg_age = 0
    return {**base, "avg_income": round(avg_income, 2), "avg_age": round(avg_age, 1)}
