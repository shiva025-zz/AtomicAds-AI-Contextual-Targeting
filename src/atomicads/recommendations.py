"""Traffic-weighted add/remove recommendations at site, section, or page level."""

from __future__ import annotations

import csv
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from atomicads.data.features import extract_url_features
from atomicads.data.urls import canonicalize_url, target_matches
from atomicads.investigation import ScoredPage

RECOMMENDATION_COLUMNS = ["target", "action", "level", "score", "url_count", "sampled_count", "reason"]


@dataclass(frozen=True)
class Recommendation:
    target: str
    action: str
    level: str
    score: int
    url_count: int
    sampled_count: int
    reason: str


def _weighted_score(pages: list[ScoredPage]) -> int:
    traffic = sum(page.sampled_count for page in pages)
    if traffic == 0:
        return round(sum(page.result.score for page in pages) / len(pages))
    return round(sum(page.result.score * page.sampled_count for page in pages) / traffic)


def _traffic_share(pages: list[ScoredPage], predicate) -> float:
    total = sum(page.sampled_count for page in pages)
    if not total:
        return 0.0
    return sum(page.sampled_count for page in pages if predicate(page)) / total


def _candidate_entries(domain: str, pages: list[ScoredPage], max_depth: int = 2):
    """Yield URL entries grouped by domain and first one/two path segments."""
    groups: dict[str, list[ScoredPage]] = defaultdict(list)
    domain_pages: list[ScoredPage] = []
    for page in pages:
        parsed = canonicalize_url(page.url)
        if parsed.domain != domain:
            continue
        segments = [part for part in parsed.path.split("/") if part]
        domain_pages.append(page)
        for depth in range(1, min(len(segments), max_depth) + 1):
            target = domain + "/" + "/".join(segments[:depth])
            groups[target].append(page)
    yield domain, domain_pages
    yield from groups.items()


def _level(target: str) -> str:
    return extract_url_features(target).inferred_level


def _target_key(target: str) -> tuple[str, str]:
    """Create a comparison key without changing the emitted target spelling."""
    parsed = canonicalize_url(target)
    return parsed.domain, parsed.path


def build_recommendations(
    targets: list[str], matches: list[ScoredPage], misses: list[ScoredPage]
) -> list[Recommendation]:
    """Generate conservative proposals from URL/content scores and sampled volume.

    Remove rules require repeated evidence, at least 80% of sampled traffic
    below 40, and no unresolved or review-band pages in the target's unique
    matched coverage. Any high-score pages in that coverage must be proposed as
    narrower replacements before the broad target can be removed. Site adds
    require 25 URLs and 90% relevant traffic; section adds require 3 URLs and
    80% relevant traffic. Thresholds are safeguards, not validated statistical
    cutoffs.
    """
    recommendations: list[Recommendation] = []
    targets_by_domain: dict[str, list[str]] = defaultdict(list)
    for target in targets:
        targets_by_domain[canonicalize_url(target).domain].append(target)

    matched_groups: dict[str, list[ScoredPage]] = defaultdict(list)
    for page in matches:
        if page.matched_target:
            matched_groups[page.matched_target].append(page)
    remove_targets: set[str] = set()
    for target, pages in matched_groups.items():
        traffic = sum(page.sampled_count for page in pages)
        low_share = _traffic_share(pages, lambda page: page.result.score < 40)
        unresolved = any(
            page.result.needs_crawl
            or page.result.scored_from == "crawl_failed"
            or 40 <= page.result.score < 70
            for page in pages
        )
        if len(pages) >= 5 and traffic >= 100 and low_share >= 0.80 and _weighted_score(pages) < 40 and not unresolved:
            remove_targets.add(target)
            target_scope = [page for page in matches if target_matches(target, page.url)]
            recommendations.append(Recommendation(
                target=target,
                action="remove",
                level=_level(target),
                score=_weighted_score(pages),
                url_count=len(target_scope),
                sampled_count=sum(page.sampled_count for page in target_scope),
                reason=(
                    f"{low_share:.0%} of unique sampled traffic across {len(pages)} matched URLs scored below 40; "
                    "no review-band, uncertain, or failed pages remain in this target's unique coverage."
                ),
            ))

    # If a broad entry is removed, preserve strongly relevant inventory under
    # it with narrower additions supported by the matched sample.
    existing_targets = {_target_key(target) for target in targets}
    for removed_target in sorted(remove_targets):
        pages = matched_groups[removed_target]
        domain = canonicalize_url(removed_target).domain
        candidates = list(_candidate_entries(domain, pages))
        candidates.sort(key=lambda item: (item[0].count("/"), item[0]))
        selected: list[str] = []
        for candidate, group in candidates:
            if candidate == removed_target or _target_key(candidate) in existing_targets:
                continue
            if not target_matches(removed_target, candidate):
                continue
            is_site = "/" not in candidate
            if is_site:
                continue
            relevant_share = _traffic_share(group, lambda page: page.result.score >= 70 and not page.result.needs_crawl)
            enough_support = len(group) >= 3 and relevant_share >= 0.80 and _weighted_score(group) >= 70
            individual_page = (
                _level(candidate) == "page"
                and len(group) == 1
                and group[0].result.score >= 70
                and not group[0].result.needs_crawl
            )
            if not enough_support and not individual_page:
                continue
            if any(target_matches(parent, candidate) for parent in selected):
                continue
            selected.append(candidate)
            traffic = sum(page.sampled_count for page in group)
            support_rows = [page for page in matches if target_matches(candidate, page.url)]
            recommendations.append(Recommendation(
                target=candidate,
                action="add",
                level="section" if enough_support else "page",
                score=_weighted_score(group),
                url_count=len(support_rows),
                sampled_count=sum(page.sampled_count for page in support_rows),
                reason=(
                    f"Narrow replacement supported by {len(group)} currently matched URLs ({traffic} sampled); "
                    f"{relevant_share:.0%} of that support scored at least 70."
                ),
            ))
        for page in pages:
            if page.result.score < 70 or page.result.needs_crawl:
                continue
            if any(target_matches(section, page.url) for section in selected):
                continue
            if _target_key(page.url) in existing_targets:
                continue
            page_support = [matched for matched in matches if target_matches(page.url, matched.url)]
            recommendations.append(Recommendation(
                target=page.url,
                action="add",
                level="page",
                score=page.result.score,
                url_count=len(page_support),
                sampled_count=sum(matched.sampled_count for matched in page_support),
                reason=(
                    f"Narrow page replacement supported by a matched URL scoring {page.result.score} "
                    f"with {page.sampled_count} sampled requests."
                ),
            ))

    misses_by_domain: dict[str, list[ScoredPage]] = defaultdict(list)
    for page in misses:
        misses_by_domain[canonicalize_url(page.url).domain].append(page)
    miss_domains = sorted(misses_by_domain)
    selected_pages: set[str] = set()
    for domain in miss_domains:
        domain_pages = misses_by_domain[domain]
        candidates = list(_candidate_entries(domain, domain_pages))
        # Prefer a qualifying site, then the broadest qualifying section.
        candidates.sort(key=lambda item: (item[0].count("/"), item[0]))
        selected_entries: list[tuple[str, list[ScoredPage]]] = []
        for target, pages in candidates:
            is_site = "/" not in target
            threshold_count = 25 if is_site else 3
            threshold_share = 0.90 if is_site else 0.80
            qualifying = (
                len(pages) >= threshold_count
                and _traffic_share(pages, lambda page: page.result.score >= 70 and not page.result.needs_crawl) >= threshold_share
                and _weighted_score(pages) >= 70
            )
            if not qualifying:
                continue
            # A broad proposal subsumes any later child proposals.
            if any(target_matches(existing, target) for existing, _ in selected_entries):
                continue
            if any(target_matches(target, existing) for existing, _ in selected_entries):
                selected_entries = [(existing, group) for existing, group in selected_entries if not target_matches(target, existing)]
            selected_entries.append((target, pages))
            for page in pages:
                if page.result.score >= 70 and not page.result.needs_crawl and target_matches(target, page.url):
                    selected_pages.add(page.url)
            traffic = sum(page.sampled_count for page in pages)
            relevant_share = _traffic_share(pages, lambda page: page.result.score >= 70 and not page.result.needs_crawl)
            recommendations.append(Recommendation(
                target=target,
                action="add",
                level="site" if is_site else "section",
                score=_weighted_score(pages),
                url_count=len(pages),
                sampled_count=traffic,
                reason=f"{relevant_share:.0%} of sampled traffic across {len(pages)} missed URLs scored at least 70.",
            ))

    # Page-level additions retain strong, unsupported pages without promoting
    # a sparse section or site.
    for page in misses:
        if page.result.score < 70 or page.result.needs_crawl or page.url in selected_pages:
            continue
        page_domain = canonicalize_url(page.url).domain
        if any(target_matches(target, page.url) for target in targets_by_domain.get(page_domain, [])):
            continue
        recommendations.append(Recommendation(
            target=page.url,
            action="add",
            level="page",
            score=page.result.score,
            url_count=1,
            sampled_count=page.sampled_count,
            reason=f"High-confidence URL score with page-specific evidence: {page.result.reason}.",
        ))

    # Stable ordering keeps files reproducible and puts high-volume changes first.
    recommendations.sort(key=lambda rec: (0 if rec.action == "remove" else 1, -rec.sampled_count, rec.target))
    return recommendations


def write_recommendations(recommendations: list[Recommendation], path: str | Path) -> Path:
    """Write exact assignment recommendation columns to a new output file."""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=RECOMMENDATION_COLUMNS)
        writer.writeheader()
        for recommendation in recommendations:
            writer.writerow({
                "target": recommendation.target,
                "action": recommendation.action,
                "level": recommendation.level,
                "score": recommendation.score,
                "url_count": recommendation.url_count,
                "sampled_count": recommendation.sampled_count,
                "reason": recommendation.reason,
            })
    return output
