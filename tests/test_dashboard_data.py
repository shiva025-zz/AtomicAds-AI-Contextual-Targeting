import hashlib
import json
from pathlib import Path

import pytest

from atomicads.dashboard_data import DashboardRunError, load_authoritative_run


def _write_run(root, *, artifact_override=None):
    run_id = "atomicads-dashboard-test"
    files = {
        "outputs/scored_matches.csv": (
            "url,score,scored_from,reason,matched_target\n"
            "example.com/home-buying,72,url,home-buying topic,example.com\n"
        ).encode(),
        "outputs/scored_misses.csv": b"url,score,scored_from,reason\nnew.example/recipe,3,url,recipe conflict\n",
        "outputs/recommendations.csv": (
            "target,action,level,score,url_count,sampled_count,reason\n"
            "example.com,remove,site,35,1,10,Mostly conflicting topics\n"
        ).encode(),
        "reports/inventory_analysis.json": json.dumps({
            "run": {"run_id": run_id},
            "crawl": {"selected_count": 2, "outcomes": {"crawled": 1}},
            "matches": {"url_count": 1},
            "misses": {"url_count": 1},
        }).encode(),
        "reports/agent_run.json": json.dumps({
            "run_id": run_id,
            "status": "awaiting_human_approval",
            "events": [],
            "recommendations": [],
            "approvals": {},
            "evaluation": {},
        }).encode(),
        "reports/crawl_log.csv": b"url,outcome\nexample.com/home-buying,crawled\n",
        "reports/crawl_summary.json": json.dumps({"run_id": run_id, "selected_count": 2}).encode(),
        "reports/cost_estimate.json": json.dumps({"run_id": run_id, "estimate_status": "assumption_based"}).encode(),
        "reports/crawl_cache.sqlite3": b"run-scoped cache snapshot",
        "docs/submission_writeup.md": b"Run-specific technical write-up",
    }
    for name, data in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    artifacts = {
        ("submission_writeup_markdown" if name == "docs/submission_writeup.md" else Path(name).name): {
            "path": name,
            "sha256": hashlib.sha256(data).hexdigest(),
            "size_bytes": len(data),
        }
        for name, data in files.items()
    }
    if artifact_override:
        artifacts.update(artifact_override)
    (root / "reports" / "run_manifest.json").write_text(json.dumps({
        "run_id": run_id,
        "started_at": "2026-12-13T00:00:00Z",
        "authoritative": True,
        "mode": "offline",
        "artifacts": artifacts,
    }), encoding="utf-8")
    return files


def test_loads_a_single_hash_verified_authoritative_run(tmp_path):
    _write_run(tmp_path)

    result = load_authoritative_run(tmp_path)

    assert result is not None
    assert result.summary["run_id"] == "atomicads-dashboard-test"
    assert result.summary["mode"] == "offline"
    assert result.analysis["matches"]["url_count"] == 1
    assert result.agent_state.recommendations[0].target == "example.com"
    assert result.downloads["scored_matches.csv"].startswith(b"url,score,")
    assert "run_manifest.json" in result.report_downloads
    assert result.report_downloads["submission_writeup.md"] == b"Run-specific technical write-up"


def test_returns_none_when_no_saved_manifest_exists(tmp_path):
    assert load_authoritative_run(tmp_path) is None


def test_rejects_a_saved_artifact_whose_hash_changed(tmp_path):
    _write_run(tmp_path)
    with (tmp_path / "outputs" / "scored_matches.csv").open("ab") as stream:
        stream.write(b"corruption")

    with pytest.raises(DashboardRunError, match="hash does not match"):
        load_authoritative_run(tmp_path)


def test_loads_scored_run_when_git_checkout_omits_optional_crawl_cache(tmp_path):
    _write_run(tmp_path)
    (tmp_path / "reports" / "crawl_cache.sqlite3").unlink()

    result = load_authoritative_run(tmp_path)

    assert result is not None
    assert result.summary["crawl_cache_snapshot_available"] is False
    assert result.summary["missing_optional_artifacts"] == ["crawl_cache.sqlite3"]
    assert result.analysis["matches"]["url_count"] == 1


def test_still_rejects_a_present_but_corrupt_optional_crawl_cache(tmp_path):
    _write_run(tmp_path)
    cache = tmp_path / "reports" / "crawl_cache.sqlite3"
    cache.write_bytes(b"changed")

    with pytest.raises(DashboardRunError, match="hash does not match"):
        load_authoritative_run(tmp_path)


def test_rejects_paths_that_escape_the_project_root(tmp_path):
    _write_run(tmp_path, artifact_override={
        "scored_matches.csv": {
            "path": "../private.csv",
            "sha256": "0" * 64,
        }
    })

    with pytest.raises(DashboardRunError, match="escapes the project folder"):
        load_authoritative_run(tmp_path)
