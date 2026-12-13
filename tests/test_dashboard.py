import json
from pathlib import Path

from streamlit.testing.v1 import AppTest

from atomicads.agent_workflow import AgentState
from atomicads.data.io import Dataset
from atomicads.feedback import FeedbackStore
from atomicads.recommendations import Recommendation


def test_dashboard_renders_initial_upload_state(monkeypatch, tmp_path):
    monkeypatch.setenv("ATOMICADS_FEEDBACK_DB", str(tmp_path / "feedback.sqlite3"))
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py").run(timeout=30)
    assert not app.exception
    assert any("AtomicAds AI" in title.value for title in app.title)
    assert len(app.file_uploader) == 4
    manifest = json.loads((Path(__file__).resolve().parents[1] / "reports" / "run_manifest.json").read_text(encoding="utf-8"))
    assert app.session_state["aa_summary"]["run_id"] == manifest["run_id"]
    assert len(app.session_state["aa_downloads"]["scored_matches.csv"]) > 100_000


def test_all_dashboard_screens_render_without_data_errors(monkeypatch, tmp_path):
    monkeypatch.setenv("ATOMICADS_FEEDBACK_DB", str(tmp_path / "feedback.sqlite3"))
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py").run(timeout=30)
    app.session_state["aa_analysis"] = {
        "matches": {"url_count": 1, "sampled_count": 4, "score_mean": 55, "score_bands": {"not_relevant": 0, "review": 1, "relevant": 0}},
        "misses": {"url_count": 1, "sampled_count": 3, "score_mean": 35, "score_bands": {"not_relevant": 1, "review": 0, "relevant": 0}},
        "match_audits": [], "miss_candidates": [],
        "crawl": {"outcomes": {}, "scored_from": {"url": 2}},
    }
    app.session_state["aa_summary"] = {}
    app.session_state["aa_downloads"] = {
        "scored_matches.csv": b"url,score,scored_from,reason,matched_target\n",
        "scored_misses.csv": b"url,score,scored_from,reason\n",
        "recommendations.csv": b"target,action,level,score,url_count,sampled_count,reason\n",
    }
    app.run(timeout=30)
    for page in (
        "Overview", "URL Explorer", "Match Audit", "Miss Discovery",
        "AI Agent Control Center", "Recommendation Manager", "Model Evaluation",
        "Monitoring", "Reports",
    ):
        app.sidebar.radio[0].set_value(page).run(timeout=30)
        assert not app.exception, f"Screen failed: {page}"


def test_populated_saved_run_has_reports_and_review_controls(monkeypatch, tmp_path):
    monkeypatch.setenv("ATOMICADS_FEEDBACK_DB", str(tmp_path / "feedback.sqlite3"))
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py").run(timeout=30)
    assert not app.exception
    assert app.session_state["aa_analysis"]["matches"]["url_count"] == 10000

    app.sidebar.radio[0].set_value("Recommendation Manager").run(timeout=30)
    assert not app.exception
    assert len(app.dataframe) >= 2
    assert any(button.label == "Export complete review history CSV" for button in app.get("download_button"))
    assert any("no proposals passed the evidence gates" in item.value.lower() for item in app.info)

    app.sidebar.radio[0].set_value("Reports").run(timeout=30)
    assert not app.exception
    assert any(button.label == "Scored matches CSV" for button in app.get("download_button"))
    assert any(button.label == "Technical write-up PDF" for button in app.get("download_button"))
    assert any(button.label == "Technical write-up Markdown" for button in app.get("download_button"))


def test_recommendation_approval_persists_through_dashboard_restart(monkeypatch, tmp_path):
    feedback_path = tmp_path / "feedback.sqlite3"
    monkeypatch.setenv("ATOMICADS_FEEDBACK_DB", str(feedback_path))
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py").run(timeout=30)
    recommendation = Recommendation(
        target="new.example/home-buying",
        action="add",
        level="page",
        score=82,
        url_count=1,
        sampled_count=7,
        reason="Reviewed test proposal evidence",
    )
    app.session_state["aa_agent_state"] = AgentState(
        dataset=Dataset([], [], []),
        run_id="atomicads-dashboard-approval-test",
        recommendations=[recommendation],
        status="awaiting_human_approval",
    )
    app.session_state["aa_downloads"]["recommendations.csv"] = (
        b"target,action,level,score,url_count,sampled_count,reason\n"
        b"new.example/home-buying,add,page,82,1,7,Reviewed test proposal evidence\n"
    )
    app.sidebar.radio[0].set_value("Recommendation Manager").run(timeout=30)
    approve = next(button for button in app.button if button.label == "Approve proposal")
    approve.click().run(timeout=30)
    assert not app.exception
    stored = FeedbackStore(feedback_path).list_decisions()
    assert len(stored) == 1
    assert stored[0]["decision"] == "approved"
    assert stored[0]["reviewer_id"] == "media buyer"

    restarted = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py").run(timeout=30)
    restarted.sidebar.radio[0].set_value("Recommendation Manager").run(timeout=30)
    assert not restarted.exception
    assert any("1 append-only decisions" in item.value for item in restarted.caption)
