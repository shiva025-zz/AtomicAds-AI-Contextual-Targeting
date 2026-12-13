"""Label-aware metrics and URL-only versus crawled-score agreement helpers."""

from __future__ import annotations

import csv
from pathlib import Path

from atomicads.investigation import ScoredPage

LABEL_COLUMNS = ["url", "true_relevant", "reviewer", "confidence", "notes"]


class LabelValidationError(ValueError):
    """Raised when a manual validation CSV is malformed or ambiguous."""


def read_labels(path: str | Path) -> dict[str, bool]:
    """Read human-reviewed binary labels with strict columns and no duplicates."""
    source = Path(path)
    result: dict[str, bool] = {}
    with source.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != LABEL_COLUMNS:
            raise LabelValidationError(f"Expected columns {LABEL_COLUMNS}, got {reader.fieldnames}")
        for line_number, row in enumerate(reader, start=2):
            url = (row.get("url") or "").strip()
            label = (row.get("true_relevant") or "").strip()
            if not url:
                raise LabelValidationError(f"Line {line_number}: url is blank")
            if label not in {"0", "1"}:
                raise LabelValidationError(f"Line {line_number}: true_relevant must be 0 or 1")
            if url in result:
                raise LabelValidationError(f"Line {line_number}: duplicate URL label {url!r}")
            if not (row.get("reviewer") or "").strip():
                raise LabelValidationError(f"Line {line_number}: reviewer is required")
            result[url] = label == "1"
    return result


def evaluate_labeled_pages(
    pages: list[ScoredPage], labels: dict[str, bool], threshold: int = 70,
    score_by_url: dict[str, int] | None = None,
) -> dict[str, object]:
    """Calculate binary metrics and retain false-positive/negative evidence."""
    by_url = {page.url: page for page in pages}
    used = [(by_url[url], label) for url, label in labels.items() if url in by_url]
    score = lambda page: (score_by_url or {}).get(page.url, page.result.score)
    tp = sum(score(page) >= threshold and label for page, label in used)
    fp = sum(score(page) >= threshold and not label for page, label in used)
    fn = sum(score(page) < threshold and label for page, label in used)
    tn = sum(score(page) < threshold and not label for page, label in used)
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = 2 * precision * recall / (precision + recall) if precision is not None and recall is not None and precision + recall else None
    false_positives = [
        {"url": page.url, "score": page.result.score, "sampled_count": page.sampled_count, "reason": page.result.reason}
        for page, label in used if score(page) >= threshold and not label
    ]
    false_negatives = [
        {"url": page.url, "score": page.result.score, "sampled_count": page.sampled_count, "reason": page.result.reason}
        for page, label in used if score(page) < threshold and label
    ]
    return {
        "status": "evaluated" if used else "no_matching_labels",
        "threshold": threshold,
        "label_count": len(labels),
        "evaluated_count": len(used),
        "unmatched_label_count": len(labels) - len(used),
        "confusion_matrix": {"true_positive": tp, "false_positive": fp, "false_negative": fn, "true_negative": tn},
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
    }


def compare_url_and_content_metrics(
    pages: list[ScoredPage], labels: dict[str, bool], url_scores: dict[str, int],
    content_scores: dict[str, int], threshold: int = 70,
) -> dict[str, object]:
    """Compare URL-only baseline with content-rescored pages on shared labels."""
    shared = {url: label for url, label in labels.items() if url in url_scores and url in content_scores}
    if not shared:
        return {"status": "requires_reviewed_labels_and_successful_crawls", "shared_labeled_pages": 0}
    baseline = evaluate_labeled_pages(pages, shared, threshold, url_scores)
    advanced = evaluate_labeled_pages(pages, shared, threshold, content_scores)
    deltas = {}
    for metric in ("precision", "recall", "f1"):
        before, after = baseline[metric], advanced[metric]
        deltas[metric] = round(after - before, 4) if before is not None and after is not None else None
    return {
        "status": "compared",
        "shared_labeled_pages": len(shared),
        "threshold": threshold,
        "url_only_baseline": baseline,
        "content_rescored": advanced,
        "metric_deltas": deltas,
    }


def compare_url_and_content_scores(url_scores: dict[str, int], pages: list[ScoredPage]) -> dict[str, object]:
    """Compare initial URL score with final content score for successful crawls."""
    rows = [
        (page, url_scores[page.url])
        for page in pages
        if page.result.scored_from == "crawl" and page.url in url_scores
    ]
    if not rows:
        return {"status": "no_successful_crawls", "page_count": 0, "mean_absolute_gap": None, "mean_signed_gap": None, "largest_gaps": []}
    gaps = [(page, prior, page.result.score - prior) for page, prior in rows]
    return {
        "status": "compared",
        "page_count": len(rows),
        "mean_absolute_gap": round(sum(abs(gap) for _, _, gap in gaps) / len(gaps), 2),
        "mean_signed_gap": round(sum(gap for _, _, gap in gaps) / len(gaps), 2),
        "largest_gaps": [
            {"url": page.url, "url_score": prior, "content_score": page.result.score, "gap": gap,
             "reason": page.result.reason}
            for page, prior, gap in sorted(gaps, key=lambda item: (-abs(item[2]), item[0].url))[:25]
        ],
    }
