"""Create assignment-format scored match and miss CSV files."""

from __future__ import annotations

import csv
from pathlib import Path

from atomicads.data.io import Dataset
from atomicads.data.urls import canonicalize_url, most_specific_match
from atomicads.scoring import RelevanceResult, URLRelevanceScorer

MATCH_COLUMNS = ["url", "score", "scored_from", "reason", "matched_target"]
MISS_COLUMNS = ["url", "score", "scored_from", "reason"]


def write_scored_outputs(
    dataset: Dataset,
    output_dir: str | Path,
    scorer: URLRelevanceScorer | None = None,
    crawl_results: dict[str, object] | None = None,
    precomputed: dict[str, RelevanceResult] | None = None,
) -> tuple[Path, Path]:
    """Write scored outputs without touching input files or changing source URLs."""
    scorer = scorer or URLRelevanceScorer()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if precomputed is None:
        urls = list(dict.fromkeys([row.url for row in dataset.matches + dataset.misses]))
        precomputed = {
            url: scorer.score_crawl_result(crawl_results[url]) if crawl_results and url in crawl_results else result
            for url, result in zip(urls, scorer.score_many(urls))
        }
    targets_by_domain: dict[str, list[str]] = {}
    for target in dataset.targets:
        domain = canonicalize_url(target).domain
        targets_by_domain.setdefault(domain, []).append(target)

    match_path = output / "scored_matches.csv"
    with match_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=MATCH_COLUMNS)
        writer.writeheader()
        for row in dataset.matches:
            candidates = targets_by_domain.get(canonicalize_url(row.url).domain, [])
            matched = most_specific_match(candidates, row.url)
            if matched is None:
                raise ValueError(f"Match log URL has no target-list match: {row.url}")
            result = precomputed[row.url]
            writer.writerow({"url": row.url, "score": result.score, "scored_from": result.scored_from, "reason": result.reason, "matched_target": matched})

    miss_path = output / "scored_misses.csv"
    with miss_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=MISS_COLUMNS)
        writer.writeheader()
        for row in dataset.misses:
            result = precomputed[row.url]
            writer.writerow({"url": row.url, "score": result.score, "scored_from": result.scored_from, "reason": result.reason})
    return match_path, miss_path
