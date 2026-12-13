import json

import pytest

from atomicads.agent_workflow import record_human_decision, run_agent_workflow, save_agent_run
from atomicads.data.io import Dataset, LogRow


def test_agent_run_produces_tools_logs_and_pending_review(tmp_path):
    targets = ["example.com"]
    dataset = Dataset(
        targets=targets,
        matches=[LogRow("example.com/sports/football", 5)],
        misses=[LogRow("new.example/new-construction-floor-plans/homebuyer-mortgage-guide", 4)],
    )
    state = run_agent_workflow(dataset)
    assert state.status == "awaiting_human_approval"
    assert len(state.events) == 8
    assert [event.agent for event in state.events][-2:] == ["Learning Agent", "Human Approval Gate"]
    assert state.recommendations
    assert state.approvals == {}
    assert dataset.targets == targets
    output = save_agent_run(state, tmp_path / "agent.json")
    saved = json.loads(output.read_text(encoding="utf-8"))
    assert saved["live_target_list_modified"] is False
    assert len(saved["events"]) == 8

    recommendation_id = next(iter({
        # Stable ID derivation is exposed through each approval gate summary.
        key for event in state.events if event.agent == "Human Approval Gate"
        for key in json.loads(event.summary)["pending_recommendation_ids"]
    }))
    record_human_decision(state, recommendation_id, "approved", "reviewer-1")
    assert state.approvals[recommendation_id]["decision"] == "approved"
    assert dataset.targets == targets


def test_agent_failure_is_logged_and_stops_graph():
    dataset = Dataset(targets=["example.com"], matches=[], misses=[LogRow("", 1)])
    state = run_agent_workflow(dataset)
    assert state.status == "failed"
    assert state.error is not None
    assert state.events[-1].status == "failed"
    assert len(state.events) == 2


def test_human_decision_validates_id_and_action():
    state = run_agent_workflow(Dataset(targets=[], matches=[], misses=[]))
    with pytest.raises(ValueError):
        record_human_decision(state, "not-real", "apply", "reviewer")
    with pytest.raises(KeyError):
        record_human_decision(state, "not-real", "approved", "reviewer")
