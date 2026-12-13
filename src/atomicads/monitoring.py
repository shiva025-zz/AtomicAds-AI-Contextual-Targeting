"""Distribution and topic drift comparisons across dated pipeline reports."""

from __future__ import annotations

import math


def _probabilities(counts: dict[str, int], keys: set[str]) -> dict[str, float]:
    total = sum(max(0, counts.get(key, 0)) for key in keys)
    if total == 0:
        return {key: 1 / max(1, len(keys)) for key in keys}
    epsilon = 1e-6
    adjusted = {key: max(epsilon, counts.get(key, 0) / total) for key in keys}
    norm = sum(adjusted.values())
    return {key: value / norm for key, value in adjusted.items()}


def population_stability_index(baseline: dict[str, int], current: dict[str, int]) -> float | None:
    """Compute PSI over pre-binned counts; intended as a monitoring signal."""
    if sum(baseline.values()) == 0 or sum(current.values()) == 0:
        return None
    keys = set(baseline) | set(current)
    base = _probabilities(baseline, keys)
    now = _probabilities(current, keys)
    return round(sum((now[k] - base[k]) * math.log(now[k] / base[k]) for k in keys), 4)


def jensen_shannon_divergence(baseline: dict[str, int], current: dict[str, int]) -> float | None:
    """Compare token frequency distributions on a 0-to-1 scale."""
    if sum(baseline.values()) == 0 or sum(current.values()) == 0:
        return None
    keys = set(baseline) | set(current)
    p = _probabilities(baseline, keys)
    q = _probabilities(current, keys)
    midpoint = {key: (p[key] + q[key]) / 2 for key in keys}
    divergence = 0.5 * sum(p[k] * math.log2(p[k] / midpoint[k]) for k in keys)
    divergence += 0.5 * sum(q[k] * math.log2(q[k] / midpoint[k]) for k in keys)
    return round(divergence, 4)


def compare_reports(baseline: dict[str, object], current: dict[str, object]) -> dict[str, object]:
    """Compare score bands and URL topic tokens; report insufficient history honestly."""
    if not baseline:
        return {"status": "baseline_required", "alert": False}
    comparisons = {}
    max_psi = 0.0
    for group in ("matches", "misses"):
        before = baseline.get(group, {}).get("score_bands", {})
        after = current.get(group, {}).get("score_bands", {})
        psi = population_stability_index(before, after)
        comparisons[f"{group}_score_psi"] = psi
        if psi is not None:
            max_psi = max(max_psi, psi)
    topic_js = jensen_shannon_divergence(
        baseline.get("topic_token_counts", {}), current.get("topic_token_counts", {})
    )
    comparisons["topic_token_jsd"] = topic_js
    alert = max_psi >= 0.25 or (topic_js is not None and topic_js >= 0.20)
    return {
        "status": "compared" if topic_js is not None else "insufficient_topic_history",
        "alert": alert,
        "thresholds": {"score_psi": 0.25, "topic_jsd": 0.20},
        "comparisons": comparisons,
        "interpretation": "Distribution shift is a review signal, not proof of model drift or relevance degradation.",
    }
