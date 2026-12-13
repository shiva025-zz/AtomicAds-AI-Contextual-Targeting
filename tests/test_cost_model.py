from atomicads.cost_model import build_cost_estimate


def test_cost_model_uses_explicit_volume_split_and_local_measurement():
    report = build_cost_estimate(
        measured_unique_urls=20_000,
        measured_runtime_seconds=4.0,
        project_pipeline_runtime_seconds=9.0,
    )
    baseline = report["baseline_monthly_scenario"]

    assert report["estimate_status"] == "assumption_based_not_measured_production_cost"
    assert report["measurement"]["measured_unique_url_scoring_per_second"] == 5_000
    assert report["measurement"]["url_scoring_stage_runtime_seconds"] == 4.0
    assert report["measurement"]["authoritative_pipeline_runtime_seconds"] == 9.0
    assert baseline["requests_per_month"] == 100_000_000
    assert baseline["matched_requests"] == 20_000_000
    assert baseline["missed_requests"] == 80_000_000
    assert baseline["estimated_unique_urls"] == 5_000_000
    assert baseline["estimated_crawl_pages_per_month"] == 5_000
    assert baseline["monthly_hosting_usd"] == 60.96
    assert baseline["monthly_infrastructure_total_usd"] == 62.96
    assert report["optional_paid_api"]["enabled_in_this_project"] is False


def test_optional_api_cost_is_only_calculated_with_explicit_prices():
    assumptions = {
        "optional_api_calls_per_url": 1,
        "optional_api_input_usd_per_million_tokens": 1.0,
        "optional_api_output_usd_per_million_tokens": 5.0,
        "api_input_tokens_per_call": 100,
        "api_output_tokens_per_call": 20,
    }
    report = build_cost_estimate(
        measured_unique_urls=10,
        measured_runtime_seconds=1,
        assumptions={**assumptions, "requests_per_month": 10, "unique_url_share": 0.5},
    )
    assert report["baseline_monthly_scenario"]["optional_api_calls"] == 5
    assert report["baseline_monthly_scenario"]["optional_api_cost_usd_if_prices_supplied"] == 0.001
