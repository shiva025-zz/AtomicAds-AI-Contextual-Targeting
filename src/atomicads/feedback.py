"""Append-only local storage for human review decisions."""

from __future__ import annotations

import csv
import io
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable


FEEDBACK_COLUMNS = (
    "run_id", "recommendation_id", "target", "proposed_action", "level", "score",
    "url_count", "sampled_count", "decision", "reviewer_id", "timestamp", "notes",
)


class DuplicateDecisionError(ValueError):
    """Raised when a proposal already has an immutable decision in the same run."""


class FeedbackStore:
    """Persist approval history in SQLite without editing the target list.

    Decisions are append-only. A proposal can receive one decision per run;
    changing a decision requires a separately recorded review workflow so the
    original reviewer record is never silently replaced.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.execute(
                """CREATE TABLE IF NOT EXISTS human_decisions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    recommendation_id TEXT NOT NULL,
                    target TEXT NOT NULL,
                    proposed_action TEXT NOT NULL,
                    level TEXT NOT NULL,
                    score INTEGER NOT NULL,
                    url_count INTEGER NOT NULL,
                    sampled_count INTEGER NOT NULL,
                    decision TEXT NOT NULL CHECK(decision IN ('approved', 'rejected')),
                    reviewer_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    notes TEXT NOT NULL DEFAULT '',
                    UNIQUE(run_id, recommendation_id)
                )"""
            )

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, timeout=10)

    def record(
        self,
        *,
        run_id: str,
        recommendation_id: str,
        recommendation,
        decision: str,
        reviewer_id: str,
        notes: str = "",
        timestamp: str | None = None,
    ) -> dict[str, object]:
        """Insert one review record and reject repeats without mutating history."""
        if decision not in {"approved", "rejected"}:
            raise ValueError("decision must be 'approved' or 'rejected'")
        if not run_id.strip() or not recommendation_id.strip():
            raise ValueError("run_id and recommendation_id are required")
        if not reviewer_id.strip():
            raise ValueError("reviewer_id is required")
        row = {
            "run_id": run_id,
            "recommendation_id": recommendation_id,
            "target": recommendation.target,
            "proposed_action": recommendation.action,
            "level": recommendation.level,
            "score": int(recommendation.score),
            "url_count": int(recommendation.url_count),
            "sampled_count": int(recommendation.sampled_count),
            "decision": decision,
            "reviewer_id": reviewer_id.strip(),
            "timestamp": timestamp or datetime.now(timezone.utc).isoformat(),
            "notes": notes.strip(),
        }
        try:
            with self._connect() as db:
                db.execute("BEGIN IMMEDIATE")
                db.execute(
                    "INSERT INTO human_decisions (" + ",".join(FEEDBACK_COLUMNS) + ") VALUES (" +
                    ",".join("?" for _ in FEEDBACK_COLUMNS) + ")",
                    tuple(row[column] for column in FEEDBACK_COLUMNS),
                )
                db.commit()
        except sqlite3.IntegrityError as exc:
            previous = self.get(run_id, recommendation_id)
            details = previous["decision"] if previous else "an earlier decision"
            raise DuplicateDecisionError(
                f"This proposal already has a {details} decision in run {run_id}; history was preserved."
            ) from exc
        return row

    def get(self, run_id: str, recommendation_id: str) -> dict[str, object] | None:
        with self._connect() as db:
            row = db.execute(
                "SELECT " + ",".join(FEEDBACK_COLUMNS) +
                " FROM human_decisions WHERE run_id=? AND recommendation_id=?",
                (run_id, recommendation_id),
            ).fetchone()
        return dict(zip(FEEDBACK_COLUMNS, row)) if row else None

    def list_decisions(self, run_id: str | None = None) -> list[dict[str, object]]:
        query = "SELECT " + ",".join(FEEDBACK_COLUMNS) + " FROM human_decisions"
        params: tuple[object, ...] = ()
        if run_id is not None:
            query += " WHERE run_id=?"
            params = (run_id,)
        query += " ORDER BY timestamp DESC, rowid DESC"
        with self._connect() as db:
            rows = db.execute(query, params).fetchall()
        return [dict(zip(FEEDBACK_COLUMNS, row)) for row in rows]

    def export_csv(self, path: str | Path) -> Path:
        """Atomically export the complete decision history to CSV."""
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_name(output.name + ".tmp")
        with temporary.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=FEEDBACK_COLUMNS)
            writer.writeheader()
            writer.writerows(self.list_decisions())
            stream.flush()
        temporary.replace(output)
        return output

    def export_csv_bytes(self) -> bytes:
        """Return a UTF-8 CSV download without creating an intermediate file."""
        stream = io.StringIO(newline="")
        writer = csv.DictWriter(stream, fieldnames=FEEDBACK_COLUMNS)
        writer.writeheader()
        writer.writerows(self.list_decisions())
        return stream.getvalue().encode("utf-8")


def latest_decisions(rows: Iterable[dict[str, object]]) -> dict[str, dict[str, object]]:
    """Return latest cross-run decision by stable recommendation ID."""
    latest: dict[str, dict[str, object]] = {}
    for row in reversed(list(rows)):
        latest[str(row["recommendation_id"])] = row
    return latest


def summarize_decisions(rows: Iterable[dict[str, object]]) -> dict[str, object]:
    """Summarize human proposal choices for recommendation-quality review."""
    decisions = list(rows)
    by_action: dict[str, dict[str, int]] = {}
    by_level: dict[str, dict[str, int]] = {}
    for row in decisions:
        decision = str(row["decision"])
        action = str(row["proposed_action"])
        level = str(row["level"])
        by_action.setdefault(action, {"approved": 0, "rejected": 0})[decision] += 1
        by_level.setdefault(level, {"approved": 0, "rejected": 0})[decision] += 1
    return {
        "reviewed_proposals": len(decisions),
        "by_action": by_action,
        "by_level": by_level,
        "interpretation": "Proposal approval counts support recommendation review only; they are not URL relevance labels and do not update or calibrate the scorer.",
    }
