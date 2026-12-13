"""Prioritize only pages the URL scorer marks as uncertain."""

from __future__ import annotations

from dataclasses import dataclass

from atomicads.data.io import LogRow
from atomicads.scoring import URLRelevanceScorer


@dataclass(frozen=True)
class CrawlCandidate:
    url: str
    sampled_count: int
    score: int
    confidence: float
    reason: str


def select_uncertain_urls(
    rows: list[LogRow], scorer: URLRelevanceScorer, limit: int | None = None
) -> list[CrawlCandidate]:
    """Return uncertain unique URLs ranked by summed sampled traffic.

    Duplicate URL rows are combined for prioritization. Relevance is scored
    once per unique URL, while the source logs themselves remain unchanged.
    """
    traffic: dict[str, int] = {}
    for row in rows:
        traffic[row.url] = traffic.get(row.url, 0) + row.sampled_count
    candidates: list[CrawlCandidate] = []
    urls = list(traffic)
    results = scorer.score_many(urls)
    for url, result in zip(urls, results):
        sampled_count = traffic[url]
        if result.needs_crawl:
            candidates.append(CrawlCandidate(url, sampled_count, result.score, result.confidence, result.reason))
    candidates.sort(key=lambda item: (-item.sampled_count, item.url))
    return candidates if limit is None else candidates[: max(0, limit)]


def select_uncertain_candidates(
    matches: list[LogRow],
    misses: list[LogRow],
    scorer: URLRelevanceScorer,
    limit: int,
) -> list[CrawlCandidate]:
    """Select uncertain URLs with half the crawl budget reserved per log.

    Any unused slots return to the combined traffic ranking. This prevents
    high-volume matched inventory from consuming the entire crawl budget before
    missed-opportunity research gets a sample.
    """
    match_traffic: dict[str, int] = {}
    miss_traffic: dict[str, int] = {}
    for row in matches:
        match_traffic[row.url] = match_traffic.get(row.url, 0) + row.sampled_count
    for row in misses:
        miss_traffic[row.url] = miss_traffic.get(row.url, 0) + row.sampled_count
    all_urls = list(dict.fromkeys([*match_traffic, *miss_traffic]))
    results = dict(zip(all_urls, scorer.score_many(all_urls)))
    candidates: dict[str, CrawlCandidate] = {}
    for url, result in results.items():
        if result.needs_crawl:
            traffic = match_traffic.get(url, 0) + miss_traffic.get(url, 0)
            candidates[url] = CrawlCandidate(url, traffic, result.score, result.confidence, result.reason)
    sort_key = lambda item: (-item.sampled_count, item.url)
    match_candidates = sorted((candidates[url] for url in match_traffic if url in candidates), key=sort_key)
    miss_candidates = sorted((candidates[url] for url in miss_traffic if url in candidates), key=sort_key)
    quota = max(0, limit // 2)
    selected = {item.url: item for item in match_candidates[:quota]}
    selected.update({item.url: item for item in miss_candidates[:quota]})
    if len(selected) < limit:
        rest = sorted((item for url, item in candidates.items() if url not in selected), key=sort_key)
        selected.update({item.url: item for item in rest[: limit - len(selected)]})
    return sorted(selected.values(), key=sort_key)
