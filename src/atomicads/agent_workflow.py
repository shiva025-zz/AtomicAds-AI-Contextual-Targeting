"""Structured, deterministic agent workflow with tool calls and review gates.

The agents orchestrate auditable Python tools; no LLM is allowed to create
scores, facts, or target-list edits. This small fixed graph keeps the workflow
reproducible without making a model provider a runtime dependency.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
import uuid
from collections import Counter
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from atomicads.crawler import SelectiveCrawler
from atomicads.crawl_selection import select_uncertain_candidates
from atomicads.data.io import Dataset
from atomicads.feedback import DuplicateDecisionError, FeedbackStore
from atomicads.investigation import ScoredPage, audit_matches, discover_misses, evaluate_inventory, score_inventory
from atomicads.recommendations import Recommendation, build_recommendations
from atomicads.scoring import URLRelevanceScorer

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class AgentEvent:
    sequence: int
    agent: str
    status: str
    started_at: str
    duration_ms: int
    summary: str
    error: str | None = None


@dataclass
class AgentState:
    dataset: Dataset
    run_id: str = ""
    crawl_limit: int = 0
    scorer: URLRelevanceScorer = field(default_factory=URLRelevanceScorer)
    crawler: SelectiveCrawler | None = None
    scored_matches: list[ScoredPage] = field(default_factory=list)
    scored_misses: list[ScoredPage] = field(default_factory=list)
    crawl_results: dict[str, object] = field(default_factory=dict)
    match_audit: list[dict[str, object]] = field(default_factory=list)
    miss_candidates: list[ScoredPage] = field(default_factory=list)
    recommendations: list[Recommendation] = field(default_factory=list)
    evaluation: dict[str, object] = field(default_factory=dict)
    events: list[AgentEvent] = field(default_factory=list)
    approvals: dict[str, dict[str, str]] = field(default_factory=dict)
    status: str = "pending"
    error: str | None = None


class AgentToolbox:
    """Named callable tools used by specialized agents."""

    def validate(self, dataset: Dataset) -> dict[str, int]:
        return {"targets": len(dataset.targets), "matches": len(dataset.matches), "misses": len(dataset.misses)}

    def score(self, state: AgentState) -> tuple[list[ScoredPage], list[ScoredPage]]:
        return score_inventory(state.dataset, state.scorer)

    def research(self, state: AgentState) -> dict[str, object]:
        candidates = select_uncertain_candidates(state.dataset.matches, state.dataset.misses, state.scorer, state.crawl_limit)
        uncertain_count = sum(page.result.needs_crawl for page in state.scored_matches + state.scored_misses)
        selected = candidates
        if selected:
            crawler = state.crawler or SelectiveCrawler()
            for candidate in selected:
                state.crawl_results[candidate.url] = crawler.crawl(candidate.url)
            for collection in (state.scored_matches, state.scored_misses):
                for i, page in enumerate(collection):
                    if page.url in state.crawl_results:
                        collection[i] = replace(page, result=state.scorer.score_crawl_result(state.crawl_results[page.url]))
        return {
            "uncertain_url_count": uncertain_count,
            "selected_count": len(selected),
            "outcomes": dict(Counter(result.outcome for result in state.crawl_results.values())),
        }

    def audit(self, state: AgentState) -> list[dict[str, object]]:
        return audit_matches(state.scored_matches)

    def discover(self, state: AgentState) -> list[ScoredPage]:
        return discover_misses(state.scored_misses)

    def recommend(self, state: AgentState) -> list[Recommendation]:
        return build_recommendations(state.dataset.targets, state.scored_matches, state.scored_misses)

    def learn(self, state: AgentState) -> dict[str, object]:
        summary = evaluate_inventory(state.scored_matches, state.scored_misses)
        return {
            "score_summary": {"matches": summary["matches"], "misses": summary["misses"]},
            "label_status": "no human-reviewed labels supplied; no model update performed",
            "next_action": "collect reviewed examples before calibration or learning",
        }


def recommendation_id(recommendation: Recommendation) -> str:
    """Create a stable ID for a proposal with the same action and target."""
    raw = f"{recommendation.action}\0{recommendation.target}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def _run_node(state: AgentState, sequence: int, agent: str, action: Callable[[], object]) -> object | None:
    started = datetime.now(timezone.utc)
    timer = time.perf_counter()
    try:
        result = action()
        summary = result if isinstance(result, str) else json.dumps(result, default=str, ensure_ascii=False)
        state.events.append(AgentEvent(sequence, agent, "completed", started.isoformat(), round((time.perf_counter() - timer) * 1000), summary[:1200]))
        return result
    except Exception as exc:
        LOGGER.exception("Agent %s failed", agent)
        state.error = f"{agent}: {type(exc).__name__}: {exc}"
        state.status = "failed"
        state.events.append(AgentEvent(sequence, agent, "failed", started.isoformat(), round((time.perf_counter() - timer) * 1000), "Agent step failed", state.error))
        return None


def run_agent_workflow(
    dataset: Dataset,
    *,
    crawl_limit: int = 0,
    crawler: SelectiveCrawler | None = None,
    scorer: URLRelevanceScorer | None = None,
    run_id: str | None = None,
    precomputed_matches: list[ScoredPage] | None = None,
    precomputed_misses: list[ScoredPage] | None = None,
    crawl_results: dict[str, object] | None = None,
) -> AgentState:
    """Execute Orchestrator → research → relevance → audit → discovery → recommendation → learning → approval.

    The final approval node only marks proposals as pending. It cannot change
    `dataset.targets` or any external/live target list.
    """
    toolbox = AgentToolbox()
    generated_id = f"atomicads-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:8]}"
    reused_pipeline_results = precomputed_matches is not None and precomputed_misses is not None
    state = AgentState(
        dataset=dataset,
        run_id=run_id or generated_id,
        crawl_limit=crawl_limit,
        scorer=scorer or URLRelevanceScorer(),
        crawler=crawler,
        scored_matches=list(precomputed_matches or []),
        scored_misses=list(precomputed_misses or []),
        crawl_results=dict(crawl_results or {}),
    )
    state.status = "running"

    steps: list[tuple[str, Callable[[], object]]] = [
        ("Orchestrator Agent", lambda: toolbox.validate(state.dataset)),
        ("Relevance Agent", lambda: (
            {"matches_scored": len(state.scored_matches), "misses_scored": len(state.scored_misses), "same_run_results_reused": True}
            if reused_pipeline_results else _assign_scores(state, toolbox)
        )),
        ("Research Agent", lambda: (
            {
                "selected_count": len(state.crawl_results),
                "outcomes": dict(Counter(result.outcome for result in state.crawl_results.values())),
                "same_run_results_reused": True,
            }
            if crawl_results is not None else toolbox.research(state)
        )),
        ("Audit Agent", lambda: _assign_audit(state, toolbox)),
        ("Discovery Agent", lambda: _assign_discovery(state, toolbox)),
        ("Recommendation Agent", lambda: _assign_recommendations(state, toolbox)),
        ("Learning Agent", lambda: _assign_learning(state, toolbox)),
        ("Human Approval Gate", lambda: _approval_gate(state)),
    ]
    for sequence, (agent, action) in enumerate(steps, start=1):
        if state.status == "failed":
            break
        _run_node(state, sequence, agent, action)
    if state.status != "failed":
        state.status = "awaiting_human_approval" if state.recommendations else "completed"
    return state


def _assign_scores(state: AgentState, tools: AgentToolbox) -> dict[str, int]:
    state.scored_matches, state.scored_misses = tools.score(state)
    return {"matches_scored": len(state.scored_matches), "misses_scored": len(state.scored_misses)}


def _assign_audit(state: AgentState, tools: AgentToolbox) -> dict[str, int]:
    state.match_audit = tools.audit(state)
    return {"targets_audited": len(state.match_audit)}


def _assign_discovery(state: AgentState, tools: AgentToolbox) -> dict[str, int]:
    state.miss_candidates = tools.discover(state)
    return {"review_or_relevant_misses": len(state.miss_candidates)}


def _assign_recommendations(state: AgentState, tools: AgentToolbox) -> dict[str, int]:
    state.recommendations = tools.recommend(state)
    return {"proposals": len(state.recommendations)}


def _assign_learning(state: AgentState, tools: AgentToolbox) -> dict[str, object]:
    state.evaluation = tools.learn(state)
    return state.evaluation


def _approval_gate(state: AgentState) -> dict[str, object]:
    pending = [recommendation_id(item) for item in state.recommendations]
    return {"pending_recommendation_ids": pending, "live_target_list_modified": False}


def record_human_decision(
    state: AgentState,
    proposal_id: str,
    decision: str,
    reviewer: str,
    *,
    notes: str = "",
    store: FeedbackStore | None = None,
) -> None:
    """Record approve/reject; an optional store makes the decision durable."""
    if decision not in {"approved", "rejected"}:
        raise ValueError("decision must be 'approved' or 'rejected'")
    by_id = {recommendation_id(item): item for item in state.recommendations}
    if proposal_id not in by_id:
        raise KeyError(f"Unknown recommendation id: {proposal_id}")
    if proposal_id in state.approvals:
        raise DuplicateDecisionError("This proposal already has a decision in the current workflow state.")
    if store is not None:
        record = store.record(
            run_id=state.run_id,
            recommendation_id=proposal_id,
            recommendation=by_id[proposal_id],
            decision=decision,
            reviewer_id=reviewer,
            notes=notes,
        )
        timestamp = str(record["timestamp"])
    else:
        if not reviewer.strip():
            raise ValueError("reviewer must not be blank")
        timestamp = datetime.now(timezone.utc).isoformat()
    state.approvals[proposal_id] = {
        "decision": decision, "reviewer": reviewer.strip(), "at": timestamp, "notes": notes.strip(),
    }
    state.events.append(AgentEvent(
        sequence=len(state.events) + 1,
        agent="Human Approval Gate",
        status="decision_recorded",
        started_at=timestamp,
        duration_ms=0,
        summary=json.dumps({"recommendation_id": proposal_id, "decision": decision, "reviewer": reviewer.strip(), "notes": notes.strip()}),
    ))


def save_agent_run(state: AgentState, path: str | Path, run_metadata: dict[str, object] | None = None) -> Path:
    """Persist structured execution, evidence summaries, proposals and approvals."""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "run_id": state.run_id,
        "run": run_metadata or {"run_id": state.run_id, "authoritative": False},
        "status": state.status,
        "error": state.error,
        "events": [asdict(event) for event in state.events],
        "recommendations": [asdict(item) for item in state.recommendations],
        "match_audit": state.match_audit,
        "miss_candidates_top_100": [
            {"url": page.url, "score": page.result.score, "sampled_count": page.sampled_count, "reason": page.result.reason}
            for page in state.miss_candidates[:100]
        ],
        "crawl_results": [
            {"url": item.url, "outcome": item.outcome, "status_code": item.status_code, "reason": item.reason, "cache_hit": item.cache_hit}
            for item in state.crawl_results.values()
        ],
        "approvals": state.approvals,
        "evaluation": state.evaluation,
        "live_target_list_modified": False,
    }
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    return output
