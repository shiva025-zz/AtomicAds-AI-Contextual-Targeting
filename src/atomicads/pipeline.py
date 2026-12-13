"""One-pass scoring, optional crawl, audit and recommendation pipeline."""

from __future__ import annotations

import json
import csv
import hashlib
import time
import uuid
from collections import Counter
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

from atomicads.crawl_selection import select_uncertain_candidates
from atomicads.crawler import SelectiveCrawler
from atomicads.data.io import Dataset
from atomicads.agent_workflow import run_agent_workflow, save_agent_run
from atomicads.cost_model import build_cost_estimate
from atomicads.evaluation import compare_url_and_content_metrics, compare_url_and_content_scores, evaluate_labeled_pages
from atomicads.investigation import ScoredPage, evaluate_inventory, score_inventory
from atomicads.recommendations import build_recommendations, write_recommendations
from atomicads.scored_output import write_scored_outputs
from atomicads.scoring import URLRelevanceScorer


def run_pipeline(
    dataset: Dataset,
    output_dir: str | Path,
    report_dir: str | Path,
    *,
    crawl_limit: int = 0,
    crawler: SelectiveCrawler | None = None,
    scorer: URLRelevanceScorer | None = None,
    labels: dict[str, bool] | None = None,
    input_files: dict[str, str | Path] | None = None,
    run_id: str | None = None,
) -> dict[str, object]:
    """Score all inputs once and write assignment outputs plus private reports."""
    scorer = scorer or URLRelevanceScorer()
    run_started_at = datetime.now(timezone.utc).isoformat()
    run_id = run_id or f"atomicads-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:8]}"
    started = time.perf_counter()
    score_stage_started = time.perf_counter()
    matches, misses = score_inventory(dataset, scorer)
    score_stage_runtime = time.perf_counter() - score_stage_started
    url_only_scores = {page.url: page.result.score for page in matches + misses}
    crawl_results = {}
    crawl_candidates = []
    if crawl_limit > 0:
        selected = select_uncertain_candidates(dataset.matches, dataset.misses, scorer, crawl_limit)
        crawl_candidates = selected
        crawler = crawler or SelectiveCrawler()
        for candidate in selected:
            crawl_results[candidate.url] = crawler.crawl(candidate.url)
        for collection in (matches, misses):
            for index, page in enumerate(collection):
                if page.url in crawl_results:
                    collection[index] = replace(page, result=scorer.score_crawl_result(crawl_results[page.url]))

    result_map = {page.url: page.result for page in matches + misses}
    output_path = Path(output_dir)
    match_path, miss_path = write_scored_outputs(dataset, output_path, scorer, precomputed=result_map)
    recommendations = build_recommendations(dataset.targets, matches, misses)
    recommendation_path = write_recommendations(recommendations, output_path / "recommendations.csv")
    report = evaluate_inventory(matches, misses)
    input_metadata = _input_metadata(dataset, input_files)
    configuration = {
        "crawl_limit": crawl_limit,
        "crawler_enabled": crawl_limit > 0,
        "scoring_model": getattr(scorer, "semantic_model_name", None) or "keyword+tfidf-url-baseline",
        "crawler": ({
            "user_agent": crawler.user_agent,
            "min_interval_seconds_per_domain": crawler.min_interval,
            "timeout_seconds": crawler.timeout,
            "max_bytes": crawler.max_bytes,
            "retries": crawler.retries,
            "max_redirects": crawler.max_redirects,
            "robots_policy_ttl_seconds": crawler.robots_policy_ttl_seconds,
            "failure_cache_ttl_seconds": crawler.failure_cache_ttl_seconds,
            "cache_file_name": crawler.cache_path.name,
        } if crawler else None),
    }
    report["run"] = {
        "run_id": run_id,
        "started_at": run_started_at,
        "authoritative": True,
        "configuration": configuration,
        "input_files": input_metadata,
    }
    report["crawl"] = {
        "selected_count": len(crawl_results),
        "outcomes": dict(Counter(result.outcome for result in crawl_results.values())),
        "scored_from": dict(Counter(page.result.scored_from for page in matches + misses)),
        "http_requests": getattr(crawler, "request_count", 0),
    }
    all_pages = matches + misses
    topic_tokens = Counter(token for page in all_pages for token in page.result.features.tokens)
    report["topic_token_counts"] = dict(topic_tokens.most_common(100))
    report["url_vs_content"] = compare_url_and_content_scores(url_only_scores, all_pages)
    report["potential_keyword_traps"] = [
        row for row in report["url_vs_content"].get("largest_gaps", [])
        if row["url_score"] >= 40 and row["content_score"] < 40 and row["gap"] <= -15
    ][:10]
    report["labeled_evaluation"] = evaluate_labeled_pages(all_pages, labels or {})
    content_scores = {page.url: page.result.score for page in all_pages if page.result.scored_from == "crawl"}
    report["baseline_vs_advanced"] = compare_url_and_content_metrics(
        all_pages, labels or {}, url_only_scores, content_scores
    )
    report["runtime_seconds"] = round(time.perf_counter() - started, 3)
    unique_url_count = len({row.url for row in dataset.matches + dataset.misses})
    report["unique_url_count"] = unique_url_count
    report["url_scoring_runtime_seconds"] = round(score_stage_runtime, 6)
    report["measured_unique_urls_per_second"] = round(unique_url_count / score_stage_runtime, 2) if score_stage_runtime else None
    report["cost"] = {"paid_api_calls": 0, "paid_api_cost_usd": 0.0, "note": "No paid API is used by the current local workflow."}
    report["scoring_model"] = getattr(scorer, "semantic_model_name", None) or "keyword+tfidf-url-baseline"
    report_root = Path(report_dir)
    report_root.mkdir(parents=True, exist_ok=True)
    output_path.mkdir(parents=True, exist_ok=True)

    crawl_log_path = report_root / "crawl_log.csv"
    crawl_log_columns = ["sequence", "url", "sampled_count", "url_score", "url_confidence", "outcome", "status_code", "reason", "cache_hit", "final_score", "scored_from"]
    final_results = {page.url: page.result for page in matches + misses}
    with crawl_log_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=crawl_log_columns)
        writer.writeheader()
        for sequence, candidate in enumerate(crawl_candidates, start=1):
            result = crawl_results[candidate.url]
            final = final_results[candidate.url]
            writer.writerow({
                "sequence": sequence, "url": candidate.url, "sampled_count": candidate.sampled_count,
                "url_score": candidate.score, "url_confidence": candidate.confidence,
                "outcome": result.outcome, "status_code": result.status_code or "",
                "reason": result.reason, "cache_hit": str(result.cache_hit).lower(),
                "final_score": final.score, "scored_from": final.scored_from,
            })

    cache_snapshot_path = None
    cache_snapshot_metadata = {"included": False, "reason": "offline run; no crawl response was used"}
    if crawler and crawl_limit > 0:
        cache_snapshot_path = crawler.export_cache_snapshot(report_root / "crawl_cache.sqlite3")
        cache_snapshot_metadata = {
            "included": True,
            "path": cache_snapshot_path.name,
            "sha256": _sha256_file(cache_snapshot_path),
            "touched_cache_keys": len(crawler.cache_keys_used),
            "rate_limited_domains": sorted(crawler.rate_limit_domains_used),
            "robots_policy_ttl_seconds": crawler.robots_policy_ttl_seconds,
            "failure_cache_ttl_seconds": crawler.failure_cache_ttl_seconds,
            "note": "Run-scoped response cache snapshot for selected pages and robots policies; public content can change and policies expire.",
        }

    external_content_used = any(result.outcome == "crawled" for result in crawl_results.values())
    crawl_mode = "crawl_enriched" if external_content_used else ("crawl_attempted_no_content" if crawl_candidates else "offline")
    crawl_summary = {
        "run_id": run_id,
        "started_at": run_started_at,
        "mode": crawl_mode,
        "selected_count": len(crawl_candidates),
        "outcomes": dict(Counter(result.outcome for result in crawl_results.values())),
        "http_requests": getattr(crawler, "request_count", 0),
        "external_content_used": external_content_used,
        "cache_snapshot": cache_snapshot_metadata,
    }
    crawl_summary_path = report_root / "crawl_summary.json"
    _write_json(crawl_summary_path, crawl_summary)
    report["crawl"]["cache_snapshot"] = cache_snapshot_metadata
    report_path = report_root / "inventory_analysis.json"
    _write_json(report_path, report)

    cost_estimate = build_cost_estimate(
        measured_unique_urls=unique_url_count,
        measured_runtime_seconds=score_stage_runtime,
        project_pipeline_runtime_seconds=float(report["runtime_seconds"]),
    )
    cost_estimate["run_id"] = run_id
    cost_path = report_root / "cost_estimate.json"
    _write_json(cost_path, cost_estimate)

    agent_state = run_agent_workflow(
        dataset,
        scorer=scorer,
        run_id=run_id,
        precomputed_matches=matches,
        precomputed_misses=misses,
        crawl_results=crawl_results,
    )
    agent_path = save_agent_run(agent_state, report_root / "agent_run.json", {
        "run_id": run_id,
        "started_at": run_started_at,
        "authoritative": True,
        "configuration": configuration,
        "input_files": input_metadata,
    })
    artifacts = [match_path, miss_path, recommendation_path, crawl_log_path, crawl_summary_path, report_path, cost_path, agent_path]
    if cache_snapshot_path:
        artifacts.append(cache_snapshot_path)
    manifest_path = report_root / "run_manifest.json"
    manifest = _build_manifest(run_id, run_started_at, configuration, input_metadata, artifacts, crawl_summary["mode"])
    _write_json(manifest_path, manifest)
    return {
        "run_id": run_id,
        "run_started_at": run_started_at,
        "authoritative_run": True,
        "match_rows": len(matches),
        "miss_rows": len(misses),
        "match_output": str(match_path),
        "miss_output": str(miss_path),
        "recommendation_count": len(recommendations),
        "recommendation_output": str(recommendation_path),
        "analysis_report": str(report_path),
        "crawl_log": str(crawl_log_path),
        "crawl_summary": str(crawl_summary_path),
        "cost_estimate": str(cost_path),
        "agent_run": str(agent_path),
        "run_manifest": str(manifest_path),
        "crawl_cache_snapshot": str(cache_snapshot_path) if cache_snapshot_path else None,
        "runtime_seconds": report["runtime_seconds"],
        "crawl": report["crawl"],
    }


def _sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _input_metadata(dataset: Dataset, input_files: dict[str, str | Path] | None) -> dict[str, object]:
    if input_files:
        files = {}
        for logical_name, raw_path in input_files.items():
            path = Path(raw_path)
            files[logical_name] = {"file_name": path.name, "size_bytes": path.stat().st_size, "sha256": _sha256_file(path)}
        return files
    dataset_value = {
        "targets": dataset.targets,
        "matches": [[row.url, row.sampled_count] for row in dataset.matches],
        "misses": [[row.url, row.sampled_count] for row in dataset.misses],
    }
    encoded = json.dumps(dataset_value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return {"dataset": {"file_name": "in_memory_dataset", "sha256": hashlib.sha256(encoded).hexdigest()}}


def _build_manifest(run_id, started_at, configuration, inputs, artifacts, mode) -> dict[str, object]:
    return {
        "run_id": run_id,
        "started_at": started_at,
        "authoritative": True,
        "mode": mode,
        "configuration": configuration,
        "input_files": inputs,
        "artifacts": {path.name: {"path": _artifact_label(path), "sha256": _sha256_file(path), "size_bytes": path.stat().st_size} for path in artifacts},
        "reproducibility": {
            "offline": "Re-run the same source CSV hashes with the same model/configuration; offline CSV outputs are deterministic.",
            "crawl_enriched": "Requires the included run-scoped crawl_cache.sqlite3 snapshot while cached entries and robots policies remain fresh; external pages and robots rules may later change.",
        },
    }


def _artifact_label(path: Path) -> str:
    if path.parent.name in {"outputs", "reports", "docs"}:
        return f"{path.parent.name}/{path.name}"
    return path.name


def _write_json(path: str | Path, payload: dict[str, object]) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    temporary.replace(output)
    return output


def add_artifacts_to_manifest(report_dir: str | Path, artifacts: dict[str, str | Path]) -> Path:
    """Attach post-pipeline deliverables such as the rendered write-up to a run."""
    manifest_path = Path(report_dir) / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for logical_name, raw_path in artifacts.items():
        path = Path(raw_path)
        manifest["artifacts"][logical_name] = {
            "path": _artifact_label(path), "sha256": _sha256_file(path), "size_bytes": path.stat().st_size,
        }
    return _write_json(manifest_path, manifest)
