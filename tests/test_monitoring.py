from atomicads.monitoring import compare_reports, jensen_shannon_divergence, population_stability_index


def test_identical_distributions_have_zero_shift():
    values = {"not_relevant": 50, "review": 40, "relevant": 10}
    assert population_stability_index(values, values) == 0.0
    assert jensen_shannon_divergence({"home": 20, "sports": 5}, {"home": 20, "sports": 5}) == 0.0


def test_report_comparison_flags_large_score_and_topic_shift():
    baseline = {
        "matches": {"score_bands": {"not_relevant": 90, "review": 10, "relevant": 0}},
        "misses": {"score_bands": {"not_relevant": 80, "review": 20, "relevant": 0}},
        "topic_token_counts": {"sports": 90, "football": 60},
    }
    current = {
        "matches": {"score_bands": {"not_relevant": 10, "review": 10, "relevant": 80}},
        "misses": {"score_bands": {"not_relevant": 20, "review": 20, "relevant": 60}},
        "topic_token_counts": {"home": 90, "mortgage": 60},
    }
    result = compare_reports(baseline, current)
    assert result["status"] == "compared"
    assert result["alert"] is True
    assert result["comparisons"]["matches_score_psi"] > 0.25


def test_missing_baseline_is_not_reported_as_no_drift():
    assert compare_reports({}, {}) == {"status": "baseline_required", "alert": False}
