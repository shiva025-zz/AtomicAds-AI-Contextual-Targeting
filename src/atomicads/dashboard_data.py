"""Load and verify a saved authoritative run for the Streamlit dashboard."""

from __future__ import annotations

import csv
import hashlib
import io
import json
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from atomicads.agent_workflow import AgentEvent, AgentState
from atomicads.data.io import Dataset
from atomicads.recommendations import RECOMMENDATION_COLUMNS, Recommendation
from atomicads.scored_output import MATCH_COLUMNS, MISS_COLUMNS


class DashboardRunError(ValueError):
    """Raised when saved dashboard artifacts are incomplete or inconsistent."""


@dataclass(frozen=True)
class DashboardRun:
    """Verified data loaded from one authoritative run manifest."""

    summary: dict[str, object]
    analysis: dict[str, object]
    downloads: dict[str, bytes]
    report_downloads: dict[str, bytes]
    agent_state: AgentState


_CORE_ARTIFACTS = {
    "scored_matches.csv": "scored_matches.csv",
    "scored_misses.csv": "scored_misses.csv",
    "recommendations.csv": "recommendations.csv",
    "inventory_analysis.json": "inventory_analysis.json",
    "agent_run.json": "agent_run.json",
    "crawl_log.csv": "crawl_log.csv",
    "crawl_summary.json": "crawl_summary.json",
    "cost_estimate.json": "cost_estimate.json",
}
_OPTIONAL_REPORTS = {
    "output_validation.json": "output_validation.json",
    "offline_reproducibility.json": "offline_reproducibility.json",
    "pdf_validation.json": "pdf_validation.json",
    "submission_writeup_pdf": "submission_writeup.pdf",
    "submission_writeup_markdown": "submission_writeup.md",
}


def _read_verified_artifact(
    root: Path, artifacts: dict[str, object], name: str, *, missing_ok: bool = False
) -> bytes | None:
    item = artifacts.get(name)
    if not isinstance(item, dict):
        raise DashboardRunError(f"Run manifest is missing artifact {name!r}.")
    raw_path = item.get("path")
    expected_hash = item.get("sha256")
    if not isinstance(raw_path, str) or "\\" in raw_path:
        raise DashboardRunError(f"Run manifest has an invalid path for {name!r}.")
    relative = PurePosixPath(raw_path)
    if relative.is_absolute() or ".." in relative.parts or not relative.parts:
        raise DashboardRunError(f"Run manifest path for {name!r} escapes the project folder.")
    path = root.joinpath(*relative.parts).resolve()
    try:
        path.relative_to(root.resolve())
    except ValueError as exc:
        raise DashboardRunError(f"Run manifest path for {name!r} escapes the project folder.") from exc
    if not path.is_file() and missing_ok:
        return None
    if not path.is_file():
        raise DashboardRunError(f"Run artifact is missing: {raw_path}.")
    data = path.read_bytes()
    actual_hash = hashlib.sha256(data).hexdigest()
    if not isinstance(expected_hash, str) or actual_hash != expected_hash:
        raise DashboardRunError(f"Run artifact hash does not match the manifest: {raw_path}.")
    return data


def _decode_json(data: bytes, label: str) -> dict[str, object]:
    try:
        payload = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise DashboardRunError(f"Saved {label} is not valid UTF-8 JSON.") from exc
    if not isinstance(payload, dict):
        raise DashboardRunError(f"Saved {label} must contain a JSON object.")
    return payload


def _require_run_id(payload: dict[str, object], run_id: str, label: str) -> None:
    if payload.get("run_id") != run_id:
        raise DashboardRunError(f"Saved {label} belongs to a different run than the manifest.")


def _read_recommendations(data: bytes) -> list[Recommendation]:
    try:
        reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline=""))
        if reader.fieldnames != RECOMMENDATION_COLUMNS:
            raise DashboardRunError("Saved recommendations CSV has an unexpected schema.")
        result: list[Recommendation] = []
        for line_number, row in enumerate(reader, start=2):
            if row.get("action") not in {"add", "remove"} or row.get("level") not in {"site", "section", "page"}:
                raise DashboardRunError(f"Saved recommendations CSV has an invalid action or level on line {line_number}.")
            try:
                score, url_count, sampled_count = (int(row[name]) for name in ("score", "url_count", "sampled_count"))
            except (KeyError, TypeError, ValueError) as exc:
                raise DashboardRunError(f"Saved recommendations CSV has invalid numeric fields on line {line_number}.") from exc
            target = (row.get("target") or "").strip()
            reason = (row.get("reason") or "").strip()
            if not target or not reason or not 0 <= score <= 100 or min(url_count, sampled_count) < 0:
                raise DashboardRunError(f"Saved recommendations CSV has incomplete values on line {line_number}.")
            result.append(Recommendation(target, row["action"], row["level"], score, url_count, sampled_count, reason))
        return result
    except UnicodeDecodeError as exc:
        raise DashboardRunError("Saved recommendations CSV is not valid UTF-8.") from exc


def _validate_scored_csv(data: bytes, expected_columns: list[str], label: str) -> None:
    try:
        reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline=""))
        if reader.fieldnames != expected_columns:
            raise DashboardRunError(f"Saved {label} CSV has an unexpected schema.")
        for line_number, row in enumerate(reader, start=2):
            try:
                score = int(row["score"])
            except (KeyError, TypeError, ValueError) as exc:
                raise DashboardRunError(f"Saved {label} CSV has an invalid score on line {line_number}.") from exc
            if not 0 <= score <= 100 or not row.get("url") or not row.get("reason", "").strip():
                raise DashboardRunError(f"Saved {label} CSV has incomplete values on line {line_number}.")
            if row.get("scored_from") not in {"url", "crawl", "crawl_failed"}:
                raise DashboardRunError(f"Saved {label} CSV has invalid crawl provenance on line {line_number}.")
    except UnicodeDecodeError as exc:
        raise DashboardRunError(f"Saved {label} CSV is not valid UTF-8.") from exc


def load_authoritative_run(project_root: str | Path) -> DashboardRun | None:
    """Load the local saved run, checking every artifact against its manifest.

    Returns ``None`` when no run manifest exists, so the dashboard can still be
    used for a new upload. Raises ``DashboardRunError`` for a present but
    incomplete or inconsistent saved run rather than showing mixed data.
    """
    root = Path(project_root).resolve()
    manifest_path = root / "reports" / "run_manifest.json"
    if not manifest_path.is_file():
        return None
    manifest = _decode_json(manifest_path.read_bytes(), "run manifest")
    run_id = manifest.get("run_id")
    artifacts = manifest.get("artifacts")
    if manifest.get("authoritative") is not True or not isinstance(run_id, str) or not run_id:
        raise DashboardRunError("Run manifest does not identify an authoritative run.")
    if not isinstance(artifacts, dict):
        raise DashboardRunError("Run manifest has no artifact index.")

    # Validate every run-indexed artifact, including the cache snapshot, before
    # exposing a run in the dashboard. This prevents a hidden stale file from
    # being silently paired with otherwise valid outputs.
    verified_all = {
        logical_name: _read_verified_artifact(
            root, artifacts, logical_name, missing_ok=logical_name == "crawl_cache.sqlite3"
        )
        for logical_name in artifacts
    }
    verified: dict[str, bytes] = {}
    for logical_name in _CORE_ARTIFACTS:
        data = verified_all.get(logical_name)
        if data is None:
            raise DashboardRunError(f"Run manifest is missing required artifact {logical_name!r}.")
        verified[logical_name] = data
    optional = {
        logical_name: verified_all[logical_name]
        for logical_name in _OPTIONAL_REPORTS
        if logical_name in artifacts and verified_all[logical_name] is not None
    }
    analysis = _decode_json(verified["inventory_analysis.json"], "inventory analysis")
    agent = _decode_json(verified["agent_run.json"], "agent run")
    crawl = _decode_json(verified["crawl_summary.json"], "crawl summary")
    cost = _decode_json(verified["cost_estimate.json"], "cost estimate")
    for payload, label in ((agent, "agent run"), (crawl, "crawl summary"), (cost, "cost estimate")):
        _require_run_id(payload, run_id, label)
    analysis_run = analysis.get("run")
    if not isinstance(analysis_run, dict) or analysis_run.get("run_id") != run_id:
        raise DashboardRunError("Saved inventory analysis belongs to a different run than the manifest.")

    _validate_scored_csv(verified["scored_matches.csv"], MATCH_COLUMNS, "scored matches")
    _validate_scored_csv(verified["scored_misses.csv"], MISS_COLUMNS, "scored misses")
    recommendations = _read_recommendations(verified["recommendations.csv"])
    events_data = agent.get("events", [])
    if not isinstance(events_data, list):
        raise DashboardRunError("Saved agent run has an invalid event log.")
    try:
        events = [AgentEvent(**event) for event in events_data]
    except (TypeError, ValueError) as exc:
        raise DashboardRunError("Saved agent run has malformed event records.") from exc
    agent_state = AgentState(
        dataset=Dataset(targets=[], matches=[], misses=[]),
        run_id=run_id,
        recommendations=recommendations,
        events=events,
        approvals=dict(agent.get("approvals", {})),
        status=str(agent.get("status", "completed")),
        error=agent.get("error"),
        evaluation=dict(agent.get("evaluation", {})),
    )

    reports = {
        name: verified[name]
        for name in ("inventory_analysis.json", "agent_run.json", "crawl_log.csv", "crawl_summary.json", "cost_estimate.json")
    }
    reports["run_manifest.json"] = manifest_path.read_bytes()
    for logical_name, data in optional.items():
        download_name = _OPTIONAL_REPORTS[logical_name]
        reports[download_name] = data
    return DashboardRun(
        summary={
            "run_id": run_id,
            "authoritative_run": True,
            "mode": manifest.get("mode"),
            "run_started_at": manifest.get("started_at"),
            "crawl": analysis.get("crawl", {}),
            "missing_optional_artifacts": [name for name, data in verified_all.items() if data is None],
            "crawl_cache_snapshot_available": verified_all.get("crawl_cache.sqlite3") is not None,
        },
        analysis=analysis,
        downloads={name: verified[name] for name in ("scored_matches.csv", "scored_misses.csv", "recommendations.csv")},
        report_downloads=reports,
        agent_state=agent_state,
    )
