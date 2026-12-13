import csv

from atomicads.data.io import Dataset, LogRow
from atomicads.crawler import CrawlResult, PageContent
from atomicads.scored_output import MATCH_COLUMNS, MISS_COLUMNS, write_scored_outputs
from atomicads.scoring import URLRelevanceScorer


def test_relevant_topics_score_above_conflicting_topics():
    scorer = URLRelevanceScorer()
    relevant = scorer.score("homes.example/real-estate/new-construction-floor-plans")
    irrelevant = scorer.score("news.example/recipes/celebrity-gossip")
    assert relevant.score > irrelevant.score
    assert "new construction" in relevant.reason
    assert "recipes and cooking" in irrelevant.reason


def test_keyword_trap_is_explained_and_sent_for_review():
    result = URLRelevanceScorer().score("news.example/celebrity/home-tour")
    assert "conflicting cues" in result.reason
    assert result.needs_crawl is True


def test_opaque_url_is_uncertain_not_silently_dropped():
    result = URLRelevanceScorer().score("publisher.example/article/8823491")
    assert 0 <= result.score <= 100
    assert result.needs_crawl is True
    assert result.scored_from == "url"
    assert "no clear" in result.reason


def test_content_score_marks_crawl_source_and_uses_page_text():
    result = URLRelevanceScorer().score_content(
        "publisher.example/article/1234567", "New homebuyer guide", "Mortgage financing and floor plans for new construction homes."
    )
    assert result.scored_from == "crawl"
    assert result.needs_crawl is False
    assert result.score >= 70
    assert "page content" in result.reason


def test_failed_crawl_retains_url_score_with_explicit_provenance():
    crawl = CrawlResult("publisher.example/article/1234567", "failed", 403, None, "http_403", False)
    result = URLRelevanceScorer().score_crawl_result(crawl)
    assert result.scored_from == "crawl_failed"
    assert "http_403" in result.reason


def test_robots_skip_is_reported_as_url_score_not_content_score():
    crawl = CrawlResult("publisher.example/article/1234567", "skipped", None, None, "robots_disallow_or_unavailable", False)
    result = URLRelevanceScorer().score_crawl_result(crawl)
    assert result.scored_from == "url"
    assert "crawl skipped" in result.reason


def test_non_us_country_domain_cannot_create_us_campaign_add():
    result = URLRelevanceScorer().score("rightmove.co.uk/new-homes-for-sale/find.html")
    assert result.score <= 35
    assert "non-US" in result.reason


def test_optional_semantic_provider_is_batched_and_explained():
    class FakeSemanticModel:
        model_name = "fake-local-encoder"

        def __init__(self):
            self.batch_sizes = []

        def score_texts(self, texts):
            self.batch_sizes.append(len(texts))
            return [(0.9, 0.1) for _ in texts]

    model = FakeSemanticModel()
    scorer = URLRelevanceScorer(semantic_model=model)
    results = scorer.score_many(["publisher.example/article/123456", "publisher.example/article/765432"])
    assert model.batch_sizes == [2]
    assert all("semantic reference similarity" in result.reason for result in results)
    assert all(result.score > URLRelevanceScorer().score(result.features.url).score for result in results)


def test_scores_assignment_csv_schemas_and_longest_target(tmp_path):
    dataset = Dataset(
        targets=["example.com", "example.com/real-estate"],
        matches=[LogRow("example.com/real-estate/new-homes", 5)],
        misses=[LogRow("other.example/recipes", 3)],
    )
    match_path, miss_path = write_scored_outputs(dataset, tmp_path)
    with match_path.open(encoding="utf-8", newline="") as stream:
        match_reader = csv.DictReader(stream)
        assert match_reader.fieldnames == MATCH_COLUMNS
        match_row = next(match_reader)
    with miss_path.open(encoding="utf-8", newline="") as stream:
        miss_reader = csv.DictReader(stream)
        assert miss_reader.fieldnames == MISS_COLUMNS
        miss_row = next(miss_reader)
    assert match_row["matched_target"] == "example.com/real-estate"
    assert match_row["url"] == "example.com/real-estate/new-homes"
    assert 0 <= int(match_row["score"]) <= 100
    assert miss_row["url"] == "other.example/recipes"
