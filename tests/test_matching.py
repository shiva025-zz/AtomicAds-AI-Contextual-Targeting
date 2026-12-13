import pytest

from atomicads.data.urls import canonicalize_url, most_specific_match, target_matches
from atomicads.data.features import extract_url_features


@pytest.mark.parametrize(
    ("target", "url", "expected"),
    [
        ("example.com", "example.com/news/story", True),
        ("example.com/news", "example.com/news/story", True),
        ("example.com/news", "example.com/news", True),
        ("example.com/news", "example.com/newsroom/story", False),
        ("example.com", "sub.example.com/news", False),
        ("example.com/news", "example.com/News/story", False),
        ("example.com/news", "https://example.com/news/story?ref=x", True),
        ("example.com/news", "www.example.com/news/story", False),
        ("example.com/news/", "example.com/news", False),
        ("example.com/news/", "example.com/news/story", True),
    ],
)
def test_assignment_matching_rule(target, url, expected):
    assert target_matches(target, url) is expected


def test_most_specific_match_returns_original_entry():
    targets = ["example.com", "example.com/home", "example.com/home/buying"]
    assert most_specific_match(targets, "example.com/home/buying/guide") == "example.com/home/buying"


def test_canonicalize_preserves_case_sensitive_path():
    assert canonicalize_url("example.com/News/?q=one") == canonicalize_url("example.com/News/")
    assert canonicalize_url("example.com/News") != canonicalize_url("example.com/news")
    assert canonicalize_url("www.example.com/News") != canonicalize_url("example.com/News")


def test_url_features_split_slug_expand_terms_and_preserve_source():
    url = "example.com/realestate/first-time_buyers-guide"
    features = extract_url_features(url)
    assert features.url == url
    assert features.domain == "example.com"
    assert features.tokens == ("real", "estate", "first", "time", "buyers", "guide")
    assert features.inferred_level == "section"


def test_url_features_split_assignment_style_compounds():
    features = extract_url_features("realtor.com/realestateandhomes-search/realestateforsale")
    assert features.tokens == ("real", "estate", "homes", "search", "real", "estate", "for", "sale")


def test_url_features_remove_dates_ids_and_extensions():
    features = extract_url_features("example.com/2026/11/home-reno/a29575988.html")
    assert features.has_date is True
    assert features.has_opaque_identifier is True
    assert features.file_extension == "html"
    assert "2026" not in features.tokens
    assert "29575988" not in features.tokens
    assert "renovation" in features.tokens
    assert features.inferred_level == "page"


def test_opaque_article_url_has_no_invented_content_words():
    features = extract_url_features("example.com/article/8823491")
    assert features.tokens == ("article",)
    assert features.has_opaque_identifier is True


def test_url_features_flag_non_us_country_domains():
    assert extract_url_features("rightmove.co.uk/new-homes-for-sale").geography_hint == "non_us"
    assert extract_url_features("example.com/usa/new-homes").geography_hint == "us"
    assert extract_url_features("example.com/new-homes").geography_hint == "unknown"

