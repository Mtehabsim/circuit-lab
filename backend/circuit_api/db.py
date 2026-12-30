from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path
from typing import Any


DEFAULT_DB = Path(__file__).resolve().parents[2] / "var" / "circuit.sqlite3"
DB_PATH = Path(os.environ.get("CIRCUIT_DB_PATH", str(DEFAULT_DB)))


def connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH, timeout=10)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def initialize() -> None:
    with connect() as db:
        # Reading and saving no longer block each other.
        db.execute("PRAGMA journal_mode = WAL")
        db.executescript(
            """
            CREATE TABLE IF NOT EXISTS invites (
                email TEXT PRIMARY KEY,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS users (
                id TEXT PRIMARY KEY,
                subject TEXT NOT NULL UNIQUE,
                email TEXT NOT NULL,
                name TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS logins (
                token_hash TEXT PRIMARY KEY,
                user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                expires_at INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS runs (
                id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                challenge_id TEXT NOT NULL,
                status TEXT NOT NULL,
                source TEXT NOT NULL,
                result_json TEXT,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS submissions (
                id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL REFERENCES runs(id),
                challenge_id TEXT NOT NULL,
                session_id TEXT NOT NULL,
                claim_json TEXT NOT NULL,
                score INTEGER NOT NULL,
                feedback_json TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS drafts (
                session_id TEXT NOT NULL,
                challenge_id TEXT NOT NULL,
                source TEXT NOT NULL,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (session_id, challenge_id)
            );
            CREATE TABLE IF NOT EXISTS mission_milestones (
                session_id TEXT NOT NULL,
                challenge_id TEXT NOT NULL,
                milestone_id TEXT NOT NULL,
                passed INTEGER NOT NULL DEFAULT 0,
                points INTEGER NOT NULL DEFAULT 0,
                grade_json TEXT NOT NULL,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (session_id, challenge_id, milestone_id)
            );
            CREATE TABLE IF NOT EXISTS revealed_solutions (
                session_id TEXT NOT NULL,
                challenge_id TEXT NOT NULL,
                revealed INTEGER NOT NULL DEFAULT 1,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (session_id, challenge_id)
            );
            CREATE TABLE IF NOT EXISTS machines (
                session_id TEXT NOT NULL,
                position INTEGER NOT NULL,
                machine TEXT NOT NULL,
                started_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (session_id, position)
            );
            CREATE TABLE IF NOT EXISTS experiments (
                id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                machine TEXT NOT NULL,
                kind TEXT NOT NULL,
                source TEXT NOT NULL,
                claim_json TEXT NOT NULL,
                seed INTEGER NOT NULL,
                status TEXT NOT NULL DEFAULT 'frozen',
                result_json TEXT,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            CREATE INDEX IF NOT EXISTS experiments_by_session ON experiments(session_id, machine, created_at);
            CREATE INDEX IF NOT EXISTS runs_by_session ON runs(session_id, created_at);
            CREATE INDEX IF NOT EXISTS submissions_by_session ON submissions(session_id, created_at);
            """
        )


def create_run(run_id: str, session_id: str, challenge_id: str, source: str) -> int:
    """Save the script and return its number within this challenge."""
    with connect() as db:
        db.execute(
            "INSERT INTO runs (id, session_id, challenge_id, status, source) VALUES (?, ?, ?, 'running', ?)",
            (run_id, session_id, challenge_id, source),
        )
        return db.execute("SELECT COUNT(*) FROM runs WHERE session_id = ? AND challenge_id = ?", (session_id, challenge_id)).fetchone()[0]


def finish_run(run_id: str, status: str, result: dict[str, Any]) -> None:
    with connect() as db:
        db.execute("UPDATE runs SET status = ?, result_json = ? WHERE id = ?", (status, json.dumps(result), run_id))


# Every table that stores people's work, by session_id.
OWNED = ("submissions", "runs", "drafts", "mission_milestones", "revealed_solutions", "machines", "experiments")


def trim_runs(session_id: str, keep: int = 300, budget: int = 30_000_000) -> None:
    """Drop the output of a person's oldest runs so one account cannot fill the disk.

    Code always stays. A submitted run also keeps its claim and grade.
    """
    with connect() as db:
        old = db.execute(
            "SELECT id, id IN (SELECT run_id FROM submissions WHERE session_id = ?) AS submitted FROM "
            "(SELECT id, result_json, ROW_NUMBER() OVER latest AS place, SUM(LENGTH(result_json)) OVER latest AS used FROM runs "
            "WHERE session_id = ? AND result_json IS NOT NULL WINDOW latest AS (ORDER BY rowid DESC)) "
            "WHERE place > 1 AND (place > ? OR used > ?) AND json_extract(result_json, '$.trimmed') IS NULL",
            (session_id, session_id, keep, budget)).fetchall()
        for row in old:
            smaller = ("json_set(json_remove(result_json, '$.stdout', '$.stderr', '$.traceback', '$.artifacts', '$.events', '$.traces', "
                       "'$.baseline', '$.document'), '$.trimmed', 1)" if row["submitted"] else "NULL")
            db.execute(f"UPDATE runs SET result_json = {smaller} WHERE id = ?", (row["id"],))


def stored(session_id: str) -> int:
    """Roughly how many characters one person's work takes up."""
    total = 0
    with connect() as db:
        for table in OWNED:
            columns = " + ".join(f"COALESCE(LENGTH({row['name']}), 0)" for row in db.execute(f"PRAGMA table_info({table})"))
            total += db.execute(f"SELECT COALESCE(SUM({columns}), 0) FROM {table} WHERE session_id = ?", (session_id,)).fetchone()[0]
    return total


def get_run(run_id: str) -> dict[str, Any] | None:
    with connect() as db:
        row = db.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
    if row is None:
        return None
    result = dict(row)
    result["result"] = json.loads(result.pop("result_json")) if result.get("result_json") else None
    return result


def list_runs(session_id: str, challenge_id: str | None = None, machine: str | None = None) -> list[dict[str, Any]]:
    with connect() as db:
        rows = db.execute(
            "SELECT * FROM (SELECT *, rowid AS position, ROW_NUMBER() OVER (PARTITION BY challenge_id ORDER BY rowid) AS number "
            "FROM runs WHERE session_id = ? AND challenge_id = COALESCE(?, challenge_id)) "
            "WHERE (? IS NULL OR json_extract(result_json, '$.provenance.machine') = ?) ORDER BY created_at DESC, position DESC LIMIT 100",
            (session_id, challenge_id, machine, machine),
        ).fetchall()
    return [
        {"run_id": row["id"], "challenge_id": row["challenge_id"], "status": row["status"], "source": row["source"],
         "result": json.loads(row["result_json"]) if row["result_json"] else None, "created_at": row["created_at"], "number": row["number"]}
        for row in rows
    ]


def get_draft(session_id: str, challenge_id: str) -> dict[str, Any] | None:
    with connect() as db:
        row = db.execute(
            "SELECT source, updated_at FROM drafts WHERE session_id = ? AND challenge_id = ?",
            (session_id, challenge_id),
        ).fetchone()
    return dict(row) if row else None


def save_draft(session_id: str, challenge_id: str, source: str) -> str:
    with connect() as db:
        return db.execute(
            "INSERT INTO drafts (session_id, challenge_id, source, updated_at) VALUES (?, ?, ?, CURRENT_TIMESTAMP) "
            "ON CONFLICT(session_id, challenge_id) DO UPDATE SET source = excluded.source, updated_at = CURRENT_TIMESTAMP RETURNING updated_at",
            (session_id, challenge_id, source),
        ).fetchone()[0]


def save_submission(
    submission_id: str,
    run_id: str,
    challenge_id: str,
    session_id: str,
    claim: dict[str, Any],
    score: int,
    feedback: dict[str, Any],
) -> None:
    with connect() as db:
        db.execute(
            "INSERT INTO submissions (id, run_id, challenge_id, session_id, claim_json, score, feedback_json) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (submission_id, run_id, challenge_id, session_id, json.dumps(claim), score, json.dumps(feedback)),
        )


def save_milestone_result(session_id: str, challenge_id: str, milestone_id: str, grade: dict[str, Any]) -> None:
    challenge_id += "@2"
    with connect() as db:
        db.execute(
            "INSERT INTO mission_milestones (session_id, challenge_id, milestone_id, passed, points, grade_json) "
            "VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT(session_id, challenge_id, milestone_id) DO UPDATE SET "
            "passed = MAX(mission_milestones.passed, excluded.passed), "
            "points = MAX(mission_milestones.points, excluded.points), grade_json = excluded.grade_json, "
            "updated_at = CURRENT_TIMESTAMP",
            (session_id, challenge_id, milestone_id, int(bool(grade.get("passed"))),
             int(grade.get("earned_points", 0)), json.dumps(grade)),
        )


def attach_grade_to_run(run_id: str, grade: dict[str, Any], milestone_id: str | None) -> None:
    run = get_run(run_id)
    if run is None or not isinstance(run.get("result"), dict):
        return
    result = run["result"]
    result["grade"] = grade
    result["graded_milestone"] = milestone_id
    finish_run(run_id, run["status"], result)


def get_mission_milestones(session_id: str, challenge_id: str) -> dict[str, dict[str, Any]]:
    challenge_id += "@2"
    with connect() as db:
        rows = db.execute(
            "SELECT milestone_id, passed, points, grade_json, updated_at FROM mission_milestones "
            "WHERE session_id = ? AND challenge_id = ?", (session_id, challenge_id),
        ).fetchall()
    return {row["milestone_id"]: {"passed": bool(row["passed"]), "points": row["points"],
                                  "grade": json.loads(row["grade_json"]), "updated_at": row["updated_at"]}
            for row in rows}


def reveal_solution(session_id: str, challenge_id: str) -> None:
    with connect() as db:
        db.execute(
            "INSERT INTO revealed_solutions (session_id, challenge_id, revealed) VALUES (?, ?, 1) "
            "ON CONFLICT(session_id, challenge_id) DO UPDATE SET revealed = 1, updated_at = CURRENT_TIMESTAMP",
            (session_id, challenge_id),
        )


def has_revealed_solution(session_id: str, challenge_id: str) -> bool:
    with connect() as db:
        row = db.execute("SELECT revealed FROM revealed_solutions WHERE session_id = ? AND challenge_id = ?",
                         (session_id, challenge_id)).fetchone()
    return bool(row[0]) if row else False


def list_submissions(session_id: str) -> list[dict[str, Any]]:
    with connect() as db:
        rows = db.execute(
            "SELECT id, run_id, challenge_id, score, feedback_json, created_at FROM submissions WHERE session_id = ? ORDER BY created_at DESC",
            (session_id,),
        ).fetchall()
    return [{**dict(row), "feedback": json.loads(row["feedback_json"])} for row in rows]


def revisit(session_id, challenge_id, steps):
    # Keep historic code and grades in runs and submissions.
    with connect() as db:
        db.executemany("DELETE FROM mission_milestones WHERE session_id=? AND challenge_id=? AND milestone_id=?",
                       [(session_id, challenge_id + "@2", step) for step in steps])


def defense_count(session_id):
    with connect() as db:
        return db.execute("""
            SELECT count(*) FROM submissions WHERE session_id=? AND challenge_id='palindrome-machine'
            AND json_extract(feedback_json, '$.milestone_id')='defense'
            AND json_extract(feedback_json, '$.checks.measurement_verified')=1
        """, (session_id,)).fetchone()[0]


def list_machines(session_id):
    with connect() as db:
        return [row[0] for row in db.execute("SELECT machine FROM machines WHERE session_id=? ORDER BY position", (session_id,))]


def add_machine(session_id, position, machine):
    with connect() as db:
        db.execute("INSERT OR IGNORE INTO machines (session_id, position, machine) VALUES (?, ?, ?)", (session_id, position, machine))


def freeze_experiment(experiment_id, session_id, machine, kind, source, claim, seed):
    """Stored before any measurement, so a prediction cannot be edited afterwards."""
    with connect() as db:
        db.execute("INSERT INTO experiments (id, session_id, machine, kind, source, claim_json, seed) VALUES (?, ?, ?, ?, ?, ?, ?)",
                   (experiment_id, session_id, machine, kind, source, json.dumps(claim), seed))


def finish_experiment(experiment_id, status, result):
    with connect() as db:
        db.execute("UPDATE experiments SET status=?, result_json=? WHERE id=?", (status, json.dumps(result), experiment_id))


def list_experiments(session_id, machine):
    with connect() as db:
        rows = db.execute("SELECT * FROM experiments WHERE session_id=? AND machine=? AND status='tested' ORDER BY created_at, rowid",
                          (session_id, machine)).fetchall()
    return [dict(id=r["id"], kind=r["kind"], source=r["source"], claim=json.loads(r["claim_json"]), seed=r["seed"],
                 result=json.loads(r["result_json"]), created_at=r["created_at"]) for r in rows]


def started_challenges(session_id):
    with connect() as db:
        return {row[0] for row in db.execute(
            "SELECT DISTINCT challenge_id FROM runs WHERE session_id=? "
            "UNION SELECT 'center-mismatch' FROM experiments WHERE session_id=? AND status='tested'",
            (session_id, session_id))}
