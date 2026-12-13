import csv
import hashlib
import json
import sqlite3

from atomicads.crawler import HttpResponse, SelectiveCrawler
from atomicads.data.io import Dataset, LogRow
from atomicads.pipeline import run_pipeline


def test_one_pass_pipeline_writes_all_assignment_outputs(tmp_path):
    dataset = Dataset(
        targets=["example.com"],
        matches=[LogRow("example.com/sports/football", 4)],
        misses=[LogRow("new.example/home-buying/mortgage-guide", 3)],
    )
    summary = run_pipeline(dataset, tmp_path / "outputs", tmp_path / "reports")
    assert summary["match_rows"] == 1
    assert summary["miss_rows"] == 1
    assert summary["crawl"]["selected_count"] == 0
    assert summary["authoritative_run"] is True
    for filename in ("scored_matches.csv", "scored_misses.csv", "recommendations.csv"):
        assert (tmp_path / "outputs" / filename).is_file()
    report = json.loads((tmp_path / "reports" / "inventory_analysis.json").read_text(encoding="utf-8"))
    manifest = json.loads((tmp_path / "reports" / "run_manifest.json").read_text(encoding="utf-8"))
    agent = json.loads((tmp_path / "reports" / "agent_run.json").read_text(encoding="utf-8"))
    assert manifest["run_id"] == report["run"]["run_id"] == agent["run_id"] == summary["run_id"]
    assert manifest["authoritative"] is True
    for filename in ("scored_matches.csv", "scored_misses.csv", "recommendations.csv"):
        path = tmp_path / "outputs" / filename
        assert manifest["artifacts"][filename]["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert (tmp_path / "reports" / "crawl_log.csv").is_file()
    crawl_summary = json.loads((tmp_path / "reports" / "crawl_summary.json").read_text(encoding="utf-8"))
    assert crawl_summary["run_id"] == summary["run_id"]
    assert crawl_summary["mode"] == "offline"
    assert "no human relevance labels" in report["method"]
    assert report["labeled_evaluation"]["status"] == "no_matching_labels"
    assert report["url_vs_content"]["status"] == "no_successful_crawls"
    assert report["baseline_vs_advanced"]["status"] == "requires_reviewed_labels_and_successful_crawls"
    assert report["runtime_seconds"] >= 0
    assert report["cost"]["paid_api_cost_usd"] == 0


def test_one_pass_pipeline_rescores_selected_content(tmp_path):
    dataset = Dataset(
        targets=["example.com"],
        matches=[LogRow("example.com/sports/football", 4)],
        misses=[LogRow("new.example/article/123456789", 10)],
    )

    def transport(url, headers, timeout, max_bytes):
        if url.endswith("/robots.txt"):
            return HttpResponse(200, {"Content-Type": "text/plain"}, b"User-agent: *\nAllow: /\n")
        return HttpResponse(
            200,
            {"Content-Type": "text/html"},
            b"<title>First time homebuyer</title><p>Mortgage financing for new construction homes.</p>",
        )

    crawler = SelectiveCrawler(tmp_path / "cache.sqlite", min_interval=0, transport=transport)
    summary = run_pipeline(dataset, tmp_path / "outputs", tmp_path / "reports", crawl_limit=1, crawler=crawler)
    assert summary["crawl"]["outcomes"] == {"crawled": 1}
    with (tmp_path / "outputs" / "scored_misses.csv").open(encoding="utf-8", newline="") as stream:
        row = next(csv.DictReader(stream))
    assert row["scored_from"] == "crawl"
    assert int(row["score"]) >= 70
    assert summary["crawl_cache_snapshot"]
    snapshot = sqlite3.connect(summary["crawl_cache_snapshot"])
    try:
        cache_keys = {row[0] for row in snapshot.execute("SELECT cache_key FROM responses")}
    finally:
        snapshot.close()
    assert any(key.startswith("robots::") for key in cache_keys)
    assert any(key.startswith("page::") for key in cache_keys)
    crawl_log = list(csv.DictReader((tmp_path / "reports" / "crawl_log.csv").open(encoding="utf-8", newline="")))
    assert len(crawl_log) == 1
    agent = json.loads((tmp_path / "reports" / "agent_run.json").read_text(encoding="utf-8"))
    assert agent["run_id"] == summary["run_id"]
    assert agent["run"]["configuration"]["crawl_limit"] == 1
