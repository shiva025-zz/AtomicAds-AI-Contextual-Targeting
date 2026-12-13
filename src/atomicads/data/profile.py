"""Dataset integrity checks and a compact, reproducible Phase 1 report."""

from __future__ import annotations

from collections import Counter, defaultdict
from atomicads.data.io import Dataset
from atomicads.data.urls import canonicalize_url, most_specific_match


def _duplicates(values: list[str]) -> int:
    return sum(count - 1 for count in Counter(values).values() if count > 1)


def profile_dataset(dataset: Dataset) -> dict[str, object]:
    """Summarize rows, duplicates, sampled volume and assignment-rule integrity."""
    target_by_domain: dict[str, list[str]] = defaultdict(list)
    for target in dataset.targets:
        target_by_domain[canonicalize_url(target).domain].append(target)

    match_failures = []
    for row in dataset.matches:
        candidates = target_by_domain.get(canonicalize_url(row.url).domain, [])
        if most_specific_match(candidates, row.url) is None:
            match_failures.append(row.url)

    miss_false_matches = []
    for row in dataset.misses:
        candidates = target_by_domain.get(canonicalize_url(row.url).domain, [])
        if most_specific_match(candidates, row.url) is not None:
            miss_false_matches.append(row.url)

    def log_summary(rows):
        return {
            "rows": len(rows),
            "duplicate_urls": _duplicates([row.url for row in rows]),
            "sampled_count_sum": sum(row.sampled_count for row in rows),
            "sampled_count_min": min((row.sampled_count for row in rows), default=None),
            "sampled_count_max": max((row.sampled_count for row in rows), default=None),
        }

    return {
        "targets": {
            "rows": len(dataset.targets),
            "duplicate_targets": _duplicates(dataset.targets),
            "unique_domains": len(target_by_domain),
        },
        "matches": log_summary(dataset.matches),
        "misses": log_summary(dataset.misses),
        "matching_rule_check": {
            "match_rows_without_target": len(match_failures),
            "miss_rows_matched_by_target": len(miss_false_matches),
            "match_failure_examples": match_failures[:10],
            "miss_false_match_examples": miss_false_matches[:10],
        },
    }

