from atomicads.data.io import Dataset, LogRow
from atomicads.investigation import audit_matches, discover_misses, evaluate_inventory, score_inventory


def test_match_audit_uses_target_and_sampled_traffic():
    dataset = Dataset(
        targets=["example.com"],
        matches=[
            LogRow("example.com/recipes/cooking", 20),
            LogRow("example.com/sports/news", 10),
        ],
        misses=[LogRow("new.example/home-buying/mortgage-guide", 5)],
    )
    matches, misses = score_inventory(dataset)
    audit = audit_matches(matches)[0]
    assert audit["target"] == "example.com"
    assert audit["url_count"] == 2
    assert audit["sampled_count"] == 30
    assert audit["irrelevant_sampled_count"] == 30
    assert audit["irrelevant_traffic_share"] == 1.0
    assert discover_misses(misses)[0].url == "new.example/home-buying/mortgage-guide"


def test_unlabeled_inventory_report_does_not_claim_accuracy():
    dataset = Dataset(
        targets=["example.com"],
        matches=[LogRow("example.com/sports", 5)],
        misses=[LogRow("other.example/home-buying", 4)],
    )
    matches, misses = score_inventory(dataset)
    report = evaluate_inventory(matches, misses)
    assert "no human relevance labels" in report["method"]
    assert "precision" not in report
    assert report["matches"]["url_count"] == 1
    assert report["misses"]["url_count"] == 1
