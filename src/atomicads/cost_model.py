"""Transparent, assumption-driven monthly infrastructure cost model."""

from __future__ import annotations

import math
from decimal import Decimal, ROUND_HALF_UP
from typing import Any


def _money(value: float) -> float:
    return float(Decimal(str(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


DEFAULT_ASSUMPTIONS: dict[str, Any] = {
    "requests_per_month": 100_000_000,
    "matched_share": 0.20,
    "missed_share": 0.80,
    "unique_url_share": 0.05,
    "production_throughput_fraction_of_measured": 0.50,
    "hosting_hours_per_month": 730,
    "instance": "AWS EC2 t3.large, Linux, us-east-1 reference price",
    "instance_vcpu": 2,
    "instance_memory_gib": 8,
    "instance_hourly_usd": 0.0835,
    "ebs_base_gb": 20,
    "record_storage_kb_per_unique_url": 1.0,
    "ebs_usd_per_gb_month": 0.08,
    "crawl_fraction_of_unique_urls_per_month": 0.001,
    "crawl_runs_per_month": 4,
    "mean_crawl_response_kb": 200,
    "crawl_requests_per_second_per_domain": 1,
    "estimated_internet_egress_gb_per_month": 20,
    "free_internet_egress_gb_per_month": 100,
    "internet_egress_usd_per_gb": 0.09,
    "optional_api_calls_per_url": 0,
    "optional_api_input_usd_per_million_tokens": None,
    "optional_api_output_usd_per_million_tokens": None,
    "api_input_tokens_per_call": 0,
    "api_output_tokens_per_call": 0,
}


def _scenario(requests: int, measured_throughput: float, assumptions: dict[str, Any]) -> dict[str, Any]:
    unique_urls = math.ceil(requests * assumptions["unique_url_share"])
    planning_throughput = measured_throughput * assumptions["production_throughput_fraction_of_measured"]
    scoring_hours = unique_urls / planning_throughput / 3600 if planning_throughput > 0 else None
    crawl_pages = math.ceil(unique_urls * assumptions["crawl_fraction_of_unique_urls_per_month"])
    crawl_gb = crawl_pages * assumptions["mean_crawl_response_kb"] / 1_000_000
    crawl_elapsed_hours = crawl_pages / assumptions["crawl_requests_per_second_per_domain"] / 3600
    log_gb = unique_urls * assumptions["record_storage_kb_per_unique_url"] / 1_000_000
    stored_gb = assumptions["ebs_base_gb"] + log_gb
    egress_billable_gb = max(
        0.0,
        assumptions["estimated_internet_egress_gb_per_month"] - assumptions["free_internet_egress_gb_per_month"],
    )
    host_usd = assumptions["hosting_hours_per_month"] * assumptions["instance_hourly_usd"]
    storage_usd = stored_gb * assumptions["ebs_usd_per_gb_month"]
    egress_usd = egress_billable_gb * assumptions["internet_egress_usd_per_gb"]
    api_calls = unique_urls * assumptions["optional_api_calls_per_url"]
    input_rate = assumptions["optional_api_input_usd_per_million_tokens"]
    output_rate = assumptions["optional_api_output_usd_per_million_tokens"]
    api_cost = None
    if input_rate is not None and output_rate is not None:
        api_cost = round(
            api_calls * (
                assumptions["api_input_tokens_per_call"] * input_rate
                + assumptions["api_output_tokens_per_call"] * output_rate
            ) / 1_000_000,
            6,
        )
    return {
        "requests_per_month": requests,
        "matched_requests": round(requests * assumptions["matched_share"]),
        "missed_requests": round(requests * assumptions["missed_share"]),
        "estimated_unique_urls": unique_urls,
        "estimated_score_throughput_urls_per_second": round(planning_throughput, 2),
        "estimated_scoring_cpu_wall_hours": round(scoring_hours, 3) if scoring_hours is not None else None,
        "estimated_crawl_pages_per_month": crawl_pages,
        "crawl_runs_per_month": assumptions["crawl_runs_per_month"],
        "estimated_crawl_pages_per_run": math.ceil(crawl_pages / assumptions["crawl_runs_per_month"]),
        "estimated_crawl_inbound_gb_per_month": round(crawl_gb, 3),
        "estimated_single_worker_crawl_elapsed_hours_per_month": round(crawl_elapsed_hours, 3),
        "estimated_retained_record_storage_gb": round(log_gb, 3),
        "estimated_ebs_storage_gb": round(stored_gb, 3),
        "estimated_internet_egress_gb": assumptions["estimated_internet_egress_gb_per_month"],
        "egress_billable_gb_after_allowance": round(egress_billable_gb, 3),
        "monthly_hosting_usd": _money(host_usd),
        "monthly_storage_usd": _money(storage_usd),
        "monthly_network_usd": _money(egress_usd),
        "monthly_infrastructure_total_usd": _money(host_usd + storage_usd + egress_usd),
        "batch_compute_equivalent_usd_included_in_hosting": round((scoring_hours or 0) * assumptions["instance_hourly_usd"], 3),
        "optional_api_calls": api_calls,
        "optional_api_cost_usd_if_prices_supplied": api_cost,
    }


def build_cost_estimate(
    *,
    measured_unique_urls: int,
    measured_runtime_seconds: float,
    project_pipeline_runtime_seconds: float | None = None,
    assumptions: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Estimate scale costs while keeping measurements and assumptions separate."""
    selected = dict(DEFAULT_ASSUMPTIONS)
    if assumptions:
        selected.update(assumptions)
    measured_throughput = measured_unique_urls / measured_runtime_seconds if measured_runtime_seconds > 0 else 0.0
    baseline = _scenario(selected["requests_per_month"], measured_throughput, selected)
    sensitivity = [
        _scenario(round(selected["requests_per_month"] * factor), measured_throughput, selected)
        for factor in (0.1, 1.0, 5.0)
    ]
    return {
        "estimate_status": "assumption_based_not_measured_production_cost",
        "currency": "USD",
        "measurement": {
            "unique_urls_scored_in_project_run": measured_unique_urls,
            "url_scoring_stage_runtime_seconds": round(measured_runtime_seconds, 6),
            "measured_unique_url_scoring_per_second": round(measured_throughput, 2),
            "authoritative_pipeline_runtime_seconds": round(project_pipeline_runtime_seconds if project_pipeline_runtime_seconds is not None else measured_runtime_seconds, 3),
            "measurement_scope": "Elapsed time around score_inventory on unique input URLs in the authoritative run, before crawl and output writing. The full authoritative pipeline runtime is reported separately. Neither measure is a production serving benchmark.",
        },
        "baseline_monthly_scenario": baseline,
        "traffic_sensitivity": sensitivity,
        "assumptions": selected,
        "equations": {
            "unique_urls": "monthly bid requests * assumed unique_url_share",
            "planning_throughput": "measured local unique-URL scoring/second * production_throughput_fraction_of_measured",
            "scoring_hours": "estimated unique URLs / planning throughput / 3600",
            "crawl_pages": "estimated unique URLs * crawl_fraction_of_unique_urls_per_month",
            "storage_gb": "ebs_base_gb + estimated unique URLs * record_storage_kb_per_unique_url / 1,000,000",
            "hosting": "hosting_hours_per_month * instance_hourly_usd",
            "storage_cost": "estimated_ebs_storage_gb * ebs_usd_per_gb_month",
            "network_cost": "max(0, estimated egress GB - free egress GB) * egress USD/GB",
            "optional_api": "estimated unique URLs * optional_api_calls_per_url * (input tokens * input USD/million + output tokens * output USD/million) / 1,000,000; no vendor rate is set and API calls are disabled.",
        },
        "pricing_sources": {
            "compute": "https://aws.amazon.com/ec2/instance-types/t3/",
            "storage": "https://aws.amazon.com/ebs/general-purpose/",
            "network": "https://aws.amazon.com/ec2/pricing/on-demand/",
            "price_region_and_scope": "US East (Northern Virginia) public on-demand reference values; regional variation, taxes, support, discounts, CPU surplus credits, load balancers, backup and managed databases excluded.",
        },
        "measured_local_runtime_is_not_a_cloud_cost": True,
        "memory_scalability_note": "Current project loads input rows in memory. The 8 GiB reference host and 5% URL-cardinality assumption are planning inputs only; profile memory and adopt streaming/partitioning before claiming this workload fits.",
        "optional_paid_api": {
            "enabled_in_this_project": False,
            "measured_calls": 0,
            "estimated_calls_if_enabled": baseline["optional_api_calls"],
            "estimated_cost_usd_if_prices_supplied": baseline["optional_api_cost_usd_if_prices_supplied"],
            "note": "No paid API is used. API cost remains unpriced until current vendor input/output prices and token assumptions are supplied.",
        },
        "excluded_costs": [
            "taxes, support plans, load balancers, managed databases, backups, monitoring add-ons, domain registration, model training, storage I/O above included EBS performance, and engineering labor",
            "crawl-host network transfer is modeled as internet ingress at $0/GB; third-party site access is subject to robots rules and site availability",
        ],
    }
