import csv

from atomicads.data.features import extract_url_features
from atomicads.investigation import ScoredPage
from atomicads.recommendations import RECOMMENDATION_COLUMNS, build_recommendations, write_recommendations
from atomicads.scoring import RelevanceResult


def page(url, score, traffic, target=None, needs_crawl=False):
    result = RelevanceResult(
        score=score,
        scored_from="url",
        reason="test evidence",
        confidence=0.9,
        needs_crawl=needs_crawl,
        features=extract_url_features(url),
    )
    return ScoredPage(url, traffic, result, target)


def test_recommends_removing_a_high_volume_irrelevant_target():
    matches = [page(f"example.com/topic/{i}", 20, 20, "example.com") for i in range(7)]
    matches.append(page("example.com/topic/relevant", 80, 5, "example.com"))
    recs = build_recommendations(["example.com"], matches, [])
    remove = next(rec for rec in recs if rec.action == "remove")
    assert remove.target == "example.com"
    assert remove.level == "site"
    assert remove.url_count == 8
    assert remove.sampled_count == 145


def test_recommends_relevant_section_to_replace_broad_removed_site():
    matches = [page(f"example.com/sports/story-{i}", 10, 20, "example.com") for i in range(6)]
    matches.extend(
        page(f"example.com/home-buying/guide-{i}", 85, 10, "example.com") for i in range(3)
    )
    recs = build_recommendations(["example.com"], matches, [])
    assert any(rec.target == "example.com" and rec.action == "remove" for rec in recs)
    replacement = next(rec for rec in recs if rec.target == "example.com/home-buying")
    assert replacement.action == "add"
    assert replacement.level == "section"
    assert replacement.url_count == 3
    assert replacement.sampled_count == 30
    assert "supported by 3 currently matched URLs" in replacement.reason


def test_does_not_remove_target_with_unresolved_or_review_band_pages():
    matches = [page(f"example.com/topic/{i}", 20, 20, "example.com") for i in range(6)]
    matches[0] = page("example.com/topic/opaque", 20, 1, "example.com", needs_crawl=True)
    assert build_recommendations(["example.com"], matches, []) == []

    matches[0] = page("example.com/topic/review", 50, 1, "example.com", needs_crawl=True)
    assert build_recommendations(["example.com"], matches, []) == []


def test_remove_counts_all_currently_matching_urls_including_specific_overlaps():
    matches = [page(f"example.com/news/story-{i}", 10, 20, "example.com") for i in range(6)]
    matches.append(page("example.com/home/buying-guide", 80, 7, "example.com/home"))

    recs = build_recommendations(["example.com", "example.com/home"], matches, [])
    remove = next(rec for rec in recs if rec.action == "remove" and rec.target == "example.com")

    assert remove.url_count == 7
    assert remove.sampled_count == 127


def test_promotes_supported_miss_cluster_to_section():
    misses = [
        page("new.example/home-buying/mortgages/guide-1", 85, 20),
        page("new.example/home-buying/mortgages/guide-2", 82, 20),
        page("new.example/home-buying/mortgages/guide-3", 80, 20),
        page("new.example/home-buying/celebrity-home", 20, 1),
    ]
    recs = build_recommendations(["other.example"], [], misses)
    rec = next(rec for rec in recs if rec.target == "new.example/home-buying")
    assert rec.action == "add"
    assert rec.level == "section"
    assert rec.url_count == 4
    assert rec.sampled_count == 61


def test_keeps_ambiguous_pages_out_of_adds_but_allows_strong_page():
    misses = [
        page("new.example/article/opaque", 68, 100, needs_crawl=True),
        page("new.example/home-buying/mortgage-approval-guide", 82, 3),
    ]
    recs = build_recommendations([], [], misses)
    assert all(rec.target != misses[0].url for rec in recs)
    page_rec = next(rec for rec in recs if rec.target == misses[1].url)
    assert page_rec.level == "page"


def test_recommendation_csv_schema(tmp_path):
    recs = build_recommendations([], [], [page("new.example/home-buying", 80, 5)])
    output = write_recommendations(recs, tmp_path / "recommendations.csv")
    with output.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames == RECOMMENDATION_COLUMNS
        row = next(reader)
    assert row["action"] == "add"
    assert row["level"] == "page"
