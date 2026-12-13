from atomicads.crawl_selection import select_uncertain_candidates, select_uncertain_urls
from atomicads.data.io import LogRow
from atomicads.scoring import URLRelevanceScorer


def test_only_uncertain_urls_selected_and_traffic_aggregated():
    rows = [
        LogRow("publisher.example/article/8823491", 2),
        LogRow("publisher.example/article/8823491", 5),
        LogRow("homes.example/new-construction-floor-plans", 100),
        LogRow("news.example/celebrity/home-tour", 4),
        LogRow("sports.example/football/scores", 100),
    ]
    candidates = select_uncertain_urls(rows, URLRelevanceScorer())
    assert [candidate.url for candidate in candidates] == [
        "homes.example/new-construction-floor-plans",
        "publisher.example/article/8823491",
        "news.example/celebrity/home-tour",
    ]
    assert candidates[1].sampled_count == 7
    assert all(candidate.url != "sports.example/football/scores" for candidate in candidates)
    assert select_uncertain_urls(rows, URLRelevanceScorer(), limit=1) == candidates[:1]


def test_crawl_budget_reserves_slots_for_both_match_and_miss_logs():
    matches = [LogRow(f"match.example/article/{100000 + i}", 100 - i) for i in range(10)]
    misses = [LogRow(f"miss.example/article/{200000 + i}", 50 - i) for i in range(10)]
    selected = select_uncertain_candidates(matches, misses, URLRelevanceScorer(), limit=4)
    assert sum(item.url.startswith("match.example/") for item in selected) == 2
    assert sum(item.url.startswith("miss.example/") for item in selected) == 2
