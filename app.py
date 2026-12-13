"""AtomicAds AI local review dashboard (source CSVs are never modified)."""

from __future__ import annotations

import csv
import json
import os
import tempfile
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

from atomicads.agent_workflow import AgentEvent, AgentState, record_human_decision, recommendation_id
from atomicads.dashboard_data import DashboardRunError, load_authoritative_run
from atomicads.data.io import load_dataset
from atomicads.evaluation import read_labels
from atomicads.feedback import DuplicateDecisionError, FeedbackStore, latest_decisions, summarize_decisions
from atomicads.recommendations import Recommendation
from atomicads.pipeline import run_pipeline
from atomicads.monitoring import compare_reports
from atomicads.embeddings import SentenceTransformerSemanticScorer
from atomicads.scoring import URLRelevanceScorer


st.set_page_config(page_title="AtomicAds AI", page_icon="◎", layout="wide")
st.markdown(
    """
    <style>
      .block-container {padding-top: 1.5rem; max-width: 1500px;}
      [data-testid="stMetric"] {background:#f4f7fb; padding:14px 18px; border-radius:12px; border:1px solid #e5eaf2;}
      .aa-muted {color:#667085; font-size:.92rem;}
    </style>
    """,
    unsafe_allow_html=True,
)
st.title("AtomicAds AI")
st.caption("Contextual targeting feedback loop · local review workspace")

PROJECT_ROOT = Path(__file__).resolve().parent
if "aa_saved_run_initialized" not in st.session_state:
    st.session_state["aa_saved_run_initialized"] = True
    try:
        saved_run = load_authoritative_run(PROJECT_ROOT)
    except DashboardRunError as exc:
        st.session_state["aa_saved_run_error"] = str(exc)
    else:
        if saved_run is not None:
            st.session_state["aa_summary"] = saved_run.summary
            st.session_state["aa_downloads"] = saved_run.downloads
            st.session_state["aa_analysis"] = saved_run.analysis
            st.session_state["aa_report_downloads"] = saved_run.report_downloads
            st.session_state["aa_agent_state"] = saved_run.agent_state

if st.session_state.get("aa_saved_run_error"):
    st.error(f"The saved run could not be loaded safely: {st.session_state['aa_saved_run_error']}")

with st.sidebar:
    st.subheader("Campaign data")
    targets_file = st.file_uploader("Target list CSV", type="csv", key="targets_upload")
    matches_file = st.file_uploader("Match log CSV", type="csv", key="matches_upload")
    misses_file = st.file_uploader("Miss log CSV", type="csv", key="misses_upload")
    labels_file = st.file_uploader("Optional human-reviewed labels CSV", type="csv", key="labels_upload")
    enable_crawl = st.checkbox("Crawl uncertain URLs", value=False, help="Contacts external sites only after the robots.txt check. The crawler caches every response and limits requests per domain.")
    crawl_limit = st.number_input("Maximum pages to crawl", min_value=1, max_value=250, value=20, disabled=not enable_crawl)
    enable_semantic = st.checkbox("Use local Sentence Transformer embeddings", value=False, help="Optional local model; the first run downloads model weights. No paid API is used.")
    semantic_name = st.text_input("Embedding model", value="sentence-transformers/all-MiniLM-L6-v2", disabled=not enable_semantic)
    run_clicked = st.button("Run feedback loop", type="primary", width="stretch")

if run_clicked:
    if not all((targets_file, matches_file, misses_file)):
        st.error("Upload all three CSV files before running.")
    else:
        try:
            with tempfile.TemporaryDirectory(prefix="atomicads-") as temp_dir:
                root = Path(temp_dir)
                paths = []
                for uploaded, filename in (
                    (targets_file, "target_list.csv"),
                    (matches_file, "match_log.csv"),
                    (misses_file, "miss_log.csv"),
                ):
                    path = root / filename
                    path.write_bytes(uploaded.getvalue())
                    paths.append(path)
                dataset = load_dataset(*paths)
                labels = None
                if labels_file:
                    labels_path = root / "labels.csv"
                    labels_path.write_bytes(labels_file.getvalue())
                    labels = read_labels(labels_path)
                semantic = SentenceTransformerSemanticScorer(semantic_name) if enable_semantic else None
                scorer = URLRelevanceScorer(semantic_model=semantic)
                summary = run_pipeline(
                    dataset,
                    root / "outputs",
                    root / "reports",
                    crawl_limit=int(crawl_limit) if enable_crawl else 0,
                    labels=labels,
                    scorer=scorer,
                    input_files={"target_list": paths[0], "match_log": paths[1], "miss_log": paths[2]},
                )
                downloads = {
                    name: (root / "outputs" / name).read_bytes()
                    for name in ("scored_matches.csv", "scored_misses.csv", "recommendations.csv")
                }
                analysis = json.loads((root / "reports" / "inventory_analysis.json").read_text(encoding="utf-8"))
                agent_payload = json.loads((root / "reports" / "agent_run.json").read_text(encoding="utf-8"))
                recommendations = []
                with (root / "outputs" / "recommendations.csv").open(encoding="utf-8", newline="") as stream:
                    for item in csv.DictReader(stream):
                        recommendations.append(Recommendation(
                            target=item["target"], action=item["action"], level=item["level"],
                            score=int(item["score"]), url_count=int(item["url_count"]),
                            sampled_count=int(item["sampled_count"]), reason=item["reason"],
                        ))
                agent_state = AgentState(
                    dataset=dataset,
                    run_id=str(summary["run_id"]),
                    recommendations=recommendations,
                    events=[AgentEvent(**event) for event in agent_payload["events"]],
                    approvals=dict(agent_payload.get("approvals", {})),
                    status=str(agent_payload["status"]),
                    error=agent_payload.get("error"),
                )
                report_names = (
                    "inventory_analysis.json", "agent_run.json", "crawl_log.csv",
                    "crawl_summary.json", "cost_estimate.json", "run_manifest.json",
                )
                report_downloads = {
                    name: (root / "reports" / name).read_bytes()
                    for name in report_names
                    if (root / "reports" / name).is_file()
                }
            st.session_state["aa_summary"] = summary
            st.session_state["aa_downloads"] = downloads
            st.session_state["aa_analysis"] = analysis
            st.session_state["aa_report_downloads"] = report_downloads
            st.session_state["aa_agent_state"] = agent_state
            st.success("Feedback loop complete. Source files were read only.")
        except Exception as exc:  # Keep UI failures visible without losing the diagnostic.
            st.exception(exc)

page = st.sidebar.radio(
    "Workspace",
    ["Overview", "URL Explorer", "Match Audit", "Miss Discovery", "AI Agent Control Center", "Recommendation Manager", "Model Evaluation", "Monitoring", "Reports"],
)
analysis = st.session_state.get("aa_analysis")
downloads = st.session_state.get("aa_downloads", {})
report_downloads = st.session_state.get("aa_report_downloads", {})
summary = st.session_state.get("aa_summary", {})
feedback_db = Path(os.environ.get("ATOMICADS_FEEDBACK_DB", str(PROJECT_ROOT / "data" / "reviewer_feedback.sqlite3"))).expanduser()
if not feedback_db.is_absolute():
    feedback_db = PROJECT_ROOT / feedback_db
feedback_store = FeedbackStore(feedback_db)

if summary.get("run_id"):
    mode = f" · {summary['mode']}" if summary.get("mode") else ""
    st.info(f"Authoritative run **{summary['run_id']}**{mode} · {summary.get('crawl', {}).get('selected_count', 0)} selected crawl URLs · downloads are tied to its manifest.")
    if summary.get("missing_optional_artifacts"):
        missing = ", ".join(summary["missing_optional_artifacts"])
        st.warning(f"Optional run artifacts are not present in this checkout: {missing}. Scored outputs remain verified; crawl replay requires the run cache snapshot.")


def read_download(name: str) -> list[dict[str, str]]:
    payload = downloads.get(name)
    if not payload:
        return []
    return list(csv.DictReader(payload.decode("utf-8-sig").splitlines()))


def score_distribution_chart():
    if not analysis:
        return
    bands = ["not_relevant", "review", "relevant"]
    fig = go.Figure()
    for group, label, color in (("matches", "Matched URLs", "#4169e1"), ("misses", "Missed URLs", "#e28a36")):
        values = analysis[group]["score_bands"]
        fig.add_bar(name=label, x=["<40", "40–69", "70+"], y=[values.get(b, 0) for b in bands], marker_color=color)
    fig.update_layout(barmode="group", height=330, margin=dict(l=10, r=10, t=20, b=10), yaxis_title="URL count", legend_title="Inventory")
    st.plotly_chart(
        fig,
        width="stretch",
        key="score_distribution",
        alt="Score bands show that matched URLs have higher average relevance scores than missed URLs.",
    )


def show_rows(rows: list[dict], key: str, max_rows: int = 500):
    query = st.text_input("Search URLs", key=key + "_search").strip().lower()
    min_score = st.slider("Minimum score", 0, 100, 0, key=key + "_score")
    filtered = [row for row in rows if int(row.get("score", 0) or 0) >= min_score and query in json.dumps(row, ensure_ascii=False).lower()]
    st.caption(f"Showing {min(len(filtered), max_rows):,} of {len(filtered):,} matching rows")
    st.dataframe(
        filtered[:max_rows],
        width="stretch",
        hide_index=True,
        alt=f"Filtered scored URL inventory: {len(filtered)} rows match the selected search and score range.",
    )


if not analysis:
    st.info("No saved authoritative run was found. Upload the three assignment CSVs in the sidebar, then run the feedback loop. Uploaded data stays in this local session; generated files are available under Reports.")
else:
    if page == "Overview":
        st.subheader("Inventory overview")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Matched URLs", f"{analysis['matches']['url_count']:,}")
        c2.metric("Missed URLs", f"{analysis['misses']['url_count']:,}")
        c3.metric("Match sampled traffic", f"{analysis['matches']['sampled_count']:,}")
        c4.metric("Miss sampled traffic", f"{analysis['misses']['sampled_count']:,}")
        score_distribution_chart()
        st.caption("Score bands are unsupervised URL/content scores. They are not validated precision or recall.")

    elif page == "URL Explorer":
        st.subheader("URL Explorer")
        source = st.selectbox("Inventory", ["Matched URLs", "Missed URLs"])
        filename = "scored_matches.csv" if source == "Matched URLs" else "scored_misses.csv"
        show_rows(read_download(filename), "url_explorer")

    elif page == "Match Audit":
        st.subheader("Match Audit")
        audits = analysis.get("match_audits", [])
        query = st.text_input("Filter target entries", key="audit_filter").lower()
        rows = [row for row in audits if query in str(row["target"]).lower()]
        st.dataframe(rows, width="stretch", hide_index=True, alt="Matched target audit with URL counts, sampled traffic, weighted scores, and low-score traffic share.")
        top = rows[:20]
        if top:
            fig = go.Figure(go.Bar(x=[r["irrelevant_sampled_count"] for r in top], y=[r["target"] for r in top], orientation="h", marker_color="#d66754"))
            fig.update_layout(height=max(300, 25 * len(top)), yaxis={"autorange": "reversed"}, xaxis_title="Sampled count scoring below 40", margin=dict(l=10, r=10, t=20, b=10))
            st.plotly_chart(fig, width="stretch", key="match_audit_chart", alt="Sampled traffic from the highest displayed targets whose matched pages scored below 40.")

    elif page == "Miss Discovery":
        st.subheader("Missed opportunities")
        rows = analysis.get("miss_candidates", [])
        st.caption("Review candidates come from URL evidence. Confirm content and US geography before accepting a proposal.")
        show_rows(rows, "miss_discovery")

    elif page == "AI Agent Control Center":
        st.subheader("AI Agent Control Center")
        st.caption("The workflow uses deterministic tools. It reuses the authoritative run's scores and crawl results; no model invents evidence.")
        state = st.session_state.get("aa_agent_state")
        if state:
            st.write(f"Workflow status: **{state.status}** · run `{state.run_id}`")
            st.dataframe([event.__dict__ for event in state.events], width="stretch", hide_index=True, alt="Ordered workflow events with agent status, duration, summary, and any error.")
            st.caption("Review decisions are stored separately and never apply to the target list.")
            if "agent_run.json" in report_downloads:
                st.download_button("Download agent execution log", report_downloads["agent_run.json"], file_name="agent_run.json", mime="application/json")
        else:
            st.info("Upload the three assignment CSVs in the sidebar, then run the feedback loop.")

    elif page == "Recommendation Manager":
        st.subheader("Recommendation Manager")
        proposals = read_download("recommendations.csv")
        st.dataframe(proposals, width="stretch", hide_index=True, alt="Add or remove recommendations with traffic counts and supporting reasons.")
        state = st.session_state.get("aa_agent_state")
        if state and state.recommendations:
            ids = [recommendation_id(rec) for rec in state.recommendations]
            labels = [f"{rec.action.upper()} · {rec.target} · {rec.sampled_count} sampled" for rec in state.recommendations]
            index = st.selectbox("Proposal to review", range(len(labels)), format_func=lambda idx: labels[idx])
            selected_rec = state.recommendations[index]
            selected_id = ids[index]
            st.write({
                "target": selected_rec.target,
                "proposed_action": selected_rec.action,
                "level": selected_rec.level,
                "score": selected_rec.score,
                "url_count": selected_rec.url_count,
                "sampled_count": selected_rec.sampled_count,
                "reason": selected_rec.reason,
            })
            previous = latest_decisions(feedback_store.list_decisions()).get(selected_id)
            if previous:
                st.caption(f"Previous decision: {previous['decision']} by {previous['reviewer_id']} in run {previous['run_id']}.")
            current_decision = feedback_store.get(state.run_id, selected_id)
            reviewer = st.text_input("Reviewer identifier", value="media buyer")
            notes = st.text_area("Review notes", key="review_notes")
            d1, d2 = st.columns(2)
            if d1.button("Approve proposal", disabled=current_decision is not None):
                try:
                    record_human_decision(state, selected_id, "approved", reviewer, notes=notes, store=feedback_store)
                    st.success("Approval saved to the local audit database. No target list was edited.")
                except (ValueError, DuplicateDecisionError) as exc:
                    st.error(str(exc))
            if d2.button("Reject proposal", disabled=current_decision is not None):
                try:
                    record_human_decision(state, selected_id, "rejected", reviewer, notes=notes, store=feedback_store)
                    st.info("Rejection saved to the local audit database.")
                except (ValueError, DuplicateDecisionError) as exc:
                    st.error(str(exc))
        else:
            st.info("No proposals passed the evidence gates for this authoritative run.")
        history = feedback_store.list_decisions()
        st.subheader("Persistent review history")
        st.caption(f"{len(history):,} append-only decisions stored locally at {feedback_store.path}.")
        st.dataframe(history, width="stretch", hide_index=True, alt="Append-only history of recommendation decisions, reviewers, timestamps, and notes.")
        st.download_button(
            "Export complete review history CSV",
            feedback_store.export_csv_bytes(),
            file_name="human_feedback_history.csv",
            mime="text/csv",
        )

    elif page == "Model Evaluation":
        st.subheader("Model Evaluation")
        labeled = analysis.get("labeled_evaluation", {})
        if labeled.get("status") == "evaluated":
            st.success(f"Evaluated {labeled['evaluated_count']} reviewed URLs at score threshold {labeled['threshold']}.")
            m1, m2, m3 = st.columns(3)
            m1.metric("Precision", labeled["precision"])
            m2.metric("Recall", labeled["recall"])
            m3.metric("F1", labeled["f1"])
            st.write("Confusion matrix", labeled["confusion_matrix"])
            st.write("False positives")
            st.dataframe(labeled["false_positives"], width="stretch", hide_index=True, alt="Reviewed URLs the scorer marked relevant but the reviewer labeled irrelevant.")
            st.write("False negatives")
            st.dataframe(labeled["false_negatives"], width="stretch", hide_index=True, alt="Reviewed URLs the scorer marked not relevant but the reviewer labeled relevant.")
        else:
            st.warning("No matching human-reviewed labels were provided. Precision, recall, and F1 are unavailable.")
        left, right = st.columns(2)
        for column, group in ((left, "matches"), (right, "misses")):
            column.metric(f"{group.title()} mean URL score", analysis[group].get("score_mean"))
            column.write("Score bands")
            column.json(analysis[group]["score_bands"])
        st.metric("Observed score-mean difference (match − miss)", round(analysis["matches"]["score_mean"] - analysis["misses"]["score_mean"], 2))
        agreement = analysis.get("url_vs_content", {})
        st.write("URL-only versus crawled content", agreement)
        st.write("Baseline versus content-rescored metrics", analysis.get("baseline_vs_advanced", {}))
        st.subheader("Human review signal for recommendation quality")
        st.json(summarize_decisions(feedback_store.list_decisions()))
        st.caption("Approve/reject choices are evaluated as proposal feedback. They are not URL relevance labels and do not update or calibrate the scorer.")

    elif page == "Monitoring":
        st.subheader("Run Monitoring")
        st.json(summary)
        st.write("Score provenance", analysis.get("crawl", {}).get("scored_from", {"url": analysis["matches"]["url_count"] + analysis["misses"]["url_count"]}))
        st.write("Crawl outcomes", analysis.get("crawl", {}).get("outcomes", {}))
        baseline_upload = st.file_uploader("Optional previous analysis JSON", type="json", key="monitoring_baseline")
        if baseline_upload:
            try:
                drift = compare_reports(json.loads(baseline_upload.getvalue()), analysis)
                st.warning("Distribution shift crossed a review threshold.") if drift["alert"] else st.success("No configured distribution threshold crossed.")
                st.json(drift)
            except (json.JSONDecodeError, TypeError, AttributeError) as exc:
                st.error(f"Could not read baseline report: {exc}")
        else:
            st.caption("Upload a previous analysis JSON to compare score bands and URL topic tokens. A shift is a review signal, not proof of model drift.")

    elif page == "Reports":
        st.subheader("Download generated outputs")
        for filename, label in (
            ("scored_matches.csv", "Scored matches CSV"),
            ("scored_misses.csv", "Scored misses CSV"),
            ("recommendations.csv", "Recommendations CSV"),
        ):
            if filename in downloads:
                st.download_button(label, downloads[filename], file_name=filename, mime="text/csv", key=filename)
        for filename, label, mime in (
            ("inventory_analysis.json", "Analysis report JSON", "application/json"),
            ("crawl_log.csv", "Crawl log CSV", "text/csv"),
            ("crawl_summary.json", "Crawl summary JSON", "application/json"),
            ("cost_estimate.json", "Production cost estimate JSON", "application/json"),
            ("agent_run.json", "Agent execution log JSON", "application/json"),
            ("run_manifest.json", "Authoritative run manifest JSON", "application/json"),
            ("output_validation.json", "Output validation report JSON", "application/json"),
            ("offline_reproducibility.json", "Offline reproducibility report JSON", "application/json"),
            ("pdf_validation.json", "PDF validation report JSON", "application/json"),
        ):
            if filename in report_downloads:
                st.download_button(label, report_downloads[filename], file_name=filename, mime=mime, key="report_" + filename)
        if "submission_writeup.pdf" in report_downloads:
            st.download_button("Technical write-up PDF", report_downloads["submission_writeup.pdf"], file_name="submission_writeup.pdf", mime="application/pdf")
        if "submission_writeup.md" in report_downloads:
            st.download_button("Technical write-up Markdown", report_downloads["submission_writeup.md"], file_name="submission_writeup.md", mime="text/markdown")
        st.download_button(
            "Human review history CSV",
            feedback_store.export_csv_bytes(),
            file_name="human_feedback_history.csv",
            mime="text/csv",
        )
