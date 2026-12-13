import csv

import pytest

from atomicads.agent_workflow import record_human_decision, run_agent_workflow
from atomicads.data.io import Dataset, LogRow
from atomicads.feedback import DuplicateDecisionError, FeedbackStore, summarize_decisions


def _state():
    return run_agent_workflow(Dataset(
        targets=["example.com"],
        matches=[LogRow("example.com/sports/football", 5)],
        misses=[LogRow("new.example/new-construction/homebuyer-mortgage-guide", 4)],
    ), run_id="run-test-1")


def _first_pending_id(state):
    import json
    return json.loads(state.events[-1].summary)["pending_recommendation_ids"][0]


def test_feedback_persists_across_store_restart_and_exports(tmp_path):
    db_path = tmp_path / "review.sqlite3"
    state = _state()
    before_targets = list(state.dataset.targets)
    proposal_id = _first_pending_id(state)
    store = FeedbackStore(db_path)

    record_human_decision(
        state, proposal_id, "approved", "reviewer@example.test",
        notes="Evidence checked", store=store,
    )
    reopened = FeedbackStore(db_path)
    rows = reopened.list_decisions()

    assert len(rows) == 1
    assert rows[0]["run_id"] == "run-test-1"
    assert rows[0]["recommendation_id"] == proposal_id
    assert rows[0]["proposed_action"] == state.recommendations[0].action
    assert rows[0]["decision"] == "approved"
    assert rows[0]["reviewer_id"] == "reviewer@example.test"
    assert rows[0]["notes"] == "Evidence checked"
    assert rows[0]["timestamp"]
    assert state.dataset.targets == before_targets

    exported = reopened.export_csv(tmp_path / "history.csv")
    with exported.open(encoding="utf-8", newline="") as stream:
        csv_rows = list(csv.DictReader(stream))
    assert len(csv_rows) == 1
    assert csv_rows[0]["decision"] == "approved"
    assert b"reviewer@example.test" in reopened.export_csv_bytes()
    evaluation = summarize_decisions(rows)
    assert evaluation["reviewed_proposals"] == 1
    assert evaluation["by_action"][state.recommendations[0].action]["approved"] == 1


def test_duplicate_or_conflicting_decision_does_not_overwrite_history(tmp_path):
    state = _state()
    proposal_id = _first_pending_id(state)
    store = FeedbackStore(tmp_path / "review.sqlite3")
    record_human_decision(state, proposal_id, "approved", "reviewer", store=store)

    with pytest.raises(DuplicateDecisionError):
        record_human_decision(state, proposal_id, "rejected", "reviewer", store=store)

    record = store.get("run-test-1", proposal_id)
    assert record is not None and record["decision"] == "approved"
    assert len(store.list_decisions()) == 1


def test_feedback_requires_valid_reviewer_and_decision(tmp_path):
    state = _state()
    proposal_id = _first_pending_id(state)
    store = FeedbackStore(tmp_path / "review.sqlite3")
    with pytest.raises(ValueError, match="decision"):
        record_human_decision(state, proposal_id, "maybe", "reviewer", store=store)
    with pytest.raises(ValueError, match="reviewer"):
        record_human_decision(state, proposal_id, "approved", " ", store=store)
    assert store.list_decisions() == []
