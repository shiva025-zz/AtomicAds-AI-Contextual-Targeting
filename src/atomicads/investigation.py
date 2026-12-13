"""Match precision audit and missed-inventory discovery summaries."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass

from atomicads.data.io import Dataset, LogRow
from atomicads.data.urls import canonicalize_url, most_specific_match
from atomicads.scoring import RelevanceResult, URLRelevanceScorer


@dataclass(frozen=True)
class ScoredPage:
    url: str
    sampled_count: int
    result: RelevanceResult
    matched_target: str | None = None


def score_inventory(dataset: Dataset, scorer: URLRelevanceScorer | None = None) -> tuple[list[ScoredPage], list[ScoredPage]]:
    """Score each observed match/miss once using the same shared scorer."""
    scorer = scorer or URLRelevanceScorer()
    targets_by_domain: dict[str, list[str]] = defaultdict(list)
    for target in dataset.targets:
        targets_by_domain[canonicalize_url(target).domain].append(target)

    rows = dataset.matches + dataset.misses
    unique_urls = list(dict.fromkeys(row.url for row in rows))
    scored_by_url = dict(zip(unique_urls, scorer.score_many(unique_urls)))

    def make_page(row: LogRow, targets: list[str] | None = None) -> ScoredPage:
        matched = None
        if targets is not None:
            candidates = targets_by_domain.get(canonicalize_url(row.url).domain, [])
            matched = most_specific_match(candidates, row.url)
            if matched is None:
                raise ValueError(f"Match log URL has no target-list match: {row.url}")
        return ScoredPage(row.url, row.sampled_count, scored_by_url[row.url], matched)

    return (
        [make_page(row, dataset.targets) for row in dataset.matches],
        [make_page(row) for row in dataset.misses],
    )


def _bucket(score: int) -> str:
    if score >= 70:
        return "relevant"
    if score >= 40:
        return "review"
    return "not_relevant"


def _distribution(pages: list[ScoredPage]) -> dict[str, object]:
    buckets = Counter(_bucket(page.result.score) for page in pages)
    weighted = Counter()
    for page in pages:
        weighted[_bucket(page.result.score)] += page.sampled_count
    return {
        "url_count": len(pages),
        "sampled_count": sum(page.sampled_count for page in pages),
        "score_min": min((page.result.score for page in pages), default=None),
        "score_max": max((page.result.score for page in pages), default=None),
        "score_mean": round(sum(page.result.score for page in pages) / len(pages), 2) if pages else None,
        "score_bands": dict(buckets),
        "sampled_count_by_band": dict(weighted),
    }


def audit_matches(pages: list[ScoredPage]) -> list[dict[str, object]]:
    """Group matched URLs by their most-specific target and quantify waste."""
    groups: dict[str, list[ScoredPage]] = defaultdict(list)
    for page in pages:
        if page.matched_target is None:
            continue
        groups[page.matched_target].append(page)
    audits = []
    for target, items in groups.items():
        total_traffic = sum(item.sampled_count for item in items)
        low_traffic = sum(item.sampled_count for item in items if item.result.score < 40)
        audits.append({
            "target": target,
            "url_count": len(items),
            "sampled_count": total_traffic,
            "traffic_weighted_score": round(sum(p.result.score * p.sampled_count for p in items) / total_traffic, 2) if total_traffic else 0.0,
            "irrelevant_url_count": sum(p.result.score < 40 for p in items),
            "irrelevant_sampled_count": low_traffic,
            "irrelevant_traffic_share": round(low_traffic / total_traffic, 4) if total_traffic else 0.0,
            "relevant_url_count": sum(p.result.score >= 70 for p in items),
        })
    return sorted(audits, key=lambda item: (-int(item["irrelevant_sampled_count"]), str(item["target"])))


def discover_misses(pages: list[ScoredPage]) -> list[ScoredPage]:
    """Return relevant and review-band missed pages ranked by score and volume."""
    return sorted(
        (page for page in pages if page.result.score >= 40),
        key=lambda page: (-page.result.score, -page.sampled_count, page.url),
    )


def evaluate_inventory(matches: list[ScoredPage], misses: list[ScoredPage]) -> dict[str, object]:
    """Produce honest unlabeled-data sanity summaries; no precision claims."""
    return {
        "method": "URL-only heuristic and reference TF-IDF score; no human relevance labels",
        "bands": {"relevant": "score >= 70", "review": "40 <= score < 70", "not_relevant": "score < 40"},
        "matches": _distribution(matches),
        "misses": _distribution(misses),
        "match_audits": audit_matches(matches),
        "miss_candidates": [
            {"url": p.url, "score": p.result.score, "sampled_count": p.sampled_count,
             "reason": p.result.reason, "band": _bucket(p.result.score)}
            for p in discover_misses(misses)
        ],
    }
