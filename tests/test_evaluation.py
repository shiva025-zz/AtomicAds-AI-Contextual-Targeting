import csv

import pytest

from atomicads.data.features import extract_url_features
from atomicads.evaluation import LabelValidationError, compare_url_and_content_metrics, compare_url_and_content_scores, evaluate_labeled_pages, read_labels
from atomicads.investigation import ScoredPage
from atomicads.scoring import RelevanceResult


def make_page(url, score, source="url"):
    result = RelevanceResult(score, source, "test reason", 0.8, False, extract_url_features(url))
    return ScoredPage(url, 5, result)


def test_binary_metrics_and_error_examples_from_reviewed_labels():
    pages = [make_page(f"site.example/{name}", score) for name, score in (("tp", 90), ("fp", 80), ("fn", 60), ("tn", 20))]
    labels = {f"site.example/{name}": relevant for name, relevant in (("tp", True), ("fp", False), ("fn", True), ("tn", False))}
    report = evaluate_labeled_pages(pages, labels, threshold=70)
    assert report["confusion_matrix"] == {"true_positive": 1, "false_positive": 1, "false_negative": 1, "true_negative": 1}
    assert report["precision"] == report["recall"] == report["f1"] == 0.5
    assert report["false_positives"][0]["url"].endswith("/fp")
    assert report["false_negatives"][0]["url"].endswith("/fn")


def test_manual_label_reader_requires_unique_binary_reviewed_rows(tmp_path):
    path = tmp_path / "labels.csv"
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["url", "true_relevant", "reviewer", "confidence", "notes"])
        writer.writerow(["example.com/home", "1", "reviewer", "high", "US context"])
    assert read_labels(path) == {"example.com/home": True}

    path.write_text("url,true_relevant,reviewer,confidence,notes\nexample.com/a,2,r,high,bad\n", encoding="utf-8")
    with pytest.raises(LabelValidationError, match="must be 0 or 1"):
        read_labels(path)


def test_url_content_agreement_only_counts_successful_crawls():
    pages = [make_page("site.example/a", 70, "crawl"), make_page("site.example/b", 80, "crawl_failed")]
    result = compare_url_and_content_scores({"site.example/a": 30, "site.example/b": 50}, pages)
    assert result["page_count"] == 1
    assert result["mean_absolute_gap"] == 40
    assert result["mean_signed_gap"] == 40


def test_url_baseline_and_content_rescore_comparison_uses_shared_review_labels():
    pages = [make_page("site.example/a", 75, "crawl"), make_page("site.example/b", 45, "crawl")]
    result = compare_url_and_content_metrics(
        pages,
        {"site.example/a": True, "site.example/b": True},
        {"site.example/a": 60, "site.example/b": 45},
        {"site.example/a": 75, "site.example/b": 65},
    )
    assert result["status"] == "compared"
    assert result["shared_labeled_pages"] == 2
    assert result["metric_deltas"]["recall"] == 0.5


def test_model_comparison_stays_unavailable_without_shared_data():
    result = compare_url_and_content_metrics([], {}, {}, {})
    assert result["status"] == "requires_reviewed_labels_and_successful_crawls"
