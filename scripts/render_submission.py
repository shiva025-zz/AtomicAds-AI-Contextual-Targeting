"""Render the run-aware Markdown write-up to a compact, page-limited PDF."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from datetime import datetime
from html import escape
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import BaseDocTemplate, Frame, PageTemplate, Paragraph, Spacer

from atomicads.pipeline import add_artifacts_to_manifest


PAGE_OBJECT = re.compile(rb"/Type\s*/Page\b")


def count_pdf_pages(path: str | Path) -> int:
    """Count page objects in a ReportLab PDF and reject malformed/empty files."""
    data = Path(path).read_bytes()
    if not data.startswith(b"%PDF-"):
        raise ValueError("Output is not a PDF document")
    count = len(PAGE_OBJECT.findall(data))
    if count < 1:
        raise ValueError("PDF contains no page objects")
    return count


def _format_bands(report: dict, group: str) -> str:
    bands = report[group]["score_bands"]
    return " / ".join(str(bands.get(key, 0)) for key in ("not_relevant", "review", "relevant"))


def _replacements(root: Path) -> dict[str, str]:
    analysis = json.loads((root / "reports" / "inventory_analysis.json").read_text(encoding="utf-8"))
    cost = json.loads((root / "reports" / "cost_estimate.json").read_text(encoding="utf-8"))
    crawl = json.loads((root / "reports" / "crawl_summary.json").read_text(encoding="utf-8"))
    with (root / "reports" / "crawl_log.csv").open(encoding="utf-8", newline="") as stream:
        crawl_log = list(csv.DictReader(stream))
    run = analysis["run"]
    started = datetime.fromisoformat(run["started_at"])
    outcomes = crawl.get("outcomes", {})
    cache_hits = sum(
        row.get("outcome") == "crawled" and row.get("cache_hit", "").lower() == "true"
        for row in crawl_log
    )
    outcome_parts = []
    if outcomes.get("crawled"):
        outcome_parts.append(f"{outcomes['crawled']} successful content outcomes ({cache_hits} page-cache hits)")
    if outcomes.get("skipped"):
        outcome_parts.append(f"{outcomes['skipped']} robots-gated skips")
    if outcomes.get("failed"):
        outcome_parts.append(f"{outcomes['failed']} failures")
    outcome_text = ", ".join(outcome_parts) or "no URLs were selected (offline)"
    outcome_text += f"; {crawl['http_requests']} new HTTP requests"
    if crawl["http_requests"] == 0 and outcomes.get("crawled"):
        live_limit = f"The final run made no live HTTP requests; {cache_hits} successful content response(s) were replayed from cache. This does not verify current external page or robots behavior."
    elif crawl["http_requests"] == 0:
        live_limit = "The final run made no live HTTP requests. Mocked tests do not prove current external site-policy behavior."
    else:
        live_limit = "Live network evidence is limited to this selected sample; mocked tests do not prove universal site-policy compliance."
    gap = analysis.get("url_vs_content", {})
    if gap.get("status") == "compared":
        gap_text = (
            f"Across {gap['page_count']} successfully crawled pages, the mean absolute URL-to-content score gap was "
            f"{gap['mean_absolute_gap']} points and the mean signed change was {gap['mean_signed_gap']} points."
        )
    else:
        gap_text = "No successful crawls were available for a URL-to-content comparison."
    traps = analysis.get("potential_keyword_traps", [])
    if traps:
        trap = traps[0]
        trap_text = (
            f"A potential URL keyword trap moved from {trap['url_score']} by URL to {trap['content_score']} by content "
            f"for {trap['url']}; this is a sample observation, not a labeled error."
        )
    else:
        trap_text = "No 15-point-or-greater URL-high/content-low example appeared in this crawl sample."
    scenario = cost["baseline_monthly_scenario"]
    top_audit = analysis.get("match_audits", [])
    if top_audit:
        audit = top_audit[0]
        target = audit["target"]
        with (root / "outputs" / "scored_matches.csv").open(encoding="utf-8-sig", newline="") as stream:
            target_rows = [row for row in csv.DictReader(stream) if row.get("matched_target") == target]
        review_rows = sum(40 <= int(row["score"]) < 70 for row in target_rows)
        audit_finding = (
            f"The strongest broad-target audit candidate was {target}: {audit['url_count']} matched URLs and "
            f"{audit['sampled_count']:,} sampled requests; {audit['irrelevant_sampled_count']:,} sampled requests "
            f"({audit['irrelevant_traffic_share']:.2%}) came from scores below 40. However, {review_rows} URLs "
            "under that target remain in the 40–69 review band, so the removal gate withheld a change."
        )
    else:
        audit_finding = "No matched target had sufficient support for a removal audit candidate."
    miss_candidates = analysis.get("miss_candidates", [])
    if miss_candidates:
        highest_miss = max(miss_candidates, key=lambda row: (row["score"], row["sampled_count"], row["url"]))
        miss_finding = (
            f"Miss discovery found {analysis['misses']['score_bands'].get('review', 0):,} review-band URLs and "
            f"{analysis['misses']['score_bands'].get('relevant', 0):,} scores at 70+. The highest review candidate "
            f"was {highest_miss['url']} at {highest_miss['score']} ({highest_miss['sampled_count']} sampled requests)."
        )
    else:
        miss_finding = "No missed URL had enough topical evidence to surface as a review candidate."
    with (root / "outputs" / "recommendations.csv").open(encoding="utf-8-sig", newline="") as stream:
        recommendations = list(csv.DictReader(stream))
    add_count = sum(row.get("action") == "add" for row in recommendations)
    remove_count = sum(row.get("action") == "remove" for row in recommendations)
    return {
        "{{RUN_ID}}": str(run["run_id"]),
        "{{RUN_MODE}}": str(crawl["mode"]),
        "{{RUN_DATE}}": started.strftime("%Y-%m-%d %H:%M UTC"),
        "{{CRAWL_OUTCOME_TEXT}}": outcome_text,
        "{{LIVE_CRAWL_LIMITATION}}": live_limit,
        "{{HTTP_REQUESTS}}": str(crawl["http_requests"]),
        "{{MATCH_ROWS}}": str(analysis["matches"]["url_count"]),
        "{{MISS_ROWS}}": str(analysis["misses"]["url_count"]),
        "{{MATCH_MEAN}}": str(analysis["matches"]["score_mean"]),
        "{{MISS_MEAN}}": str(analysis["misses"]["score_mean"]),
        "{{MATCH_BANDS}}": _format_bands(analysis, "matches"),
        "{{MISS_BANDS}}": _format_bands(analysis, "misses"),
        "{{CONTENT_GAP_TEXT}}": gap_text,
        "{{KEYWORD_TRAP_TEXT}}": trap_text,
        "{{AUDIT_FINDING}}": audit_finding,
        "{{MISS_FINDING}}": miss_finding,
        "{{RECOMMENDATION_FINDING}}": (
            f"The authoritative output contains {add_count} Add and {remove_count} Remove proposals. "
            "Proposals below the evidence gates remain review findings rather than target-list edits."
        ),
        "{{RUNTIME}}": str(analysis["runtime_seconds"]),
        "{{SCORE_RUNTIME}}": str(analysis["url_scoring_runtime_seconds"]),
        "{{UNIQUE_URLS}}": str(analysis["unique_url_count"]),
        "{{THROUGHPUT}}": str(analysis["measured_unique_urls_per_second"]),
        "{{COST_TOTAL}}": f"{scenario['monthly_infrastructure_total_usd']:.2f}",
        "{{COST_HOST}}": f"{scenario['monthly_hosting_usd']:.2f}",
        "{{COST_STORAGE}}": f"{scenario['monthly_storage_usd']:.2f}",
        "{{COST_NETWORK}}": f"{scenario['monthly_network_usd']:.2f}",
    }


def _markdown_story(source: str, replacements: dict[str, str]):
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        name="AtomicTitle", parent=styles["Title"], fontName="Helvetica-Bold",
        fontSize=17, leading=20, textColor=colors.HexColor("#183153"),
        alignment=TA_LEFT, spaceAfter=4,
    ))
    styles.add(ParagraphStyle(
        name="AtomicMeta", parent=styles["Normal"], fontName="Helvetica",
        fontSize=7.5, leading=9, textColor=colors.HexColor("#52647A"), spaceAfter=10,
    ))
    styles.add(ParagraphStyle(
        name="AtomicHeading", parent=styles["Heading2"], fontName="Helvetica-Bold",
        fontSize=10.5, leading=12, textColor=colors.HexColor("#176B70"),
        spaceBefore=6, spaceAfter=3, keepWithNext=True,
    ))
    styles.add(ParagraphStyle(
        name="AtomicBody", parent=styles["BodyText"], fontName="Helvetica",
        fontSize=8.2, leading=10.4, textColor=colors.HexColor("#263445"),
        spaceAfter=5,
    ))
    story = []
    paragraphs: list[str] = []

    def inline(text: str) -> str:
        for marker, value in replacements.items():
            text = text.replace(marker, value)
        text = escape(text, quote=False)
        text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
        text = re.sub(r"`([^`]+)`", r'<font name="Courier">\1</font>', text)
        return text

    def flush() -> None:
        if paragraphs:
            story.append(Paragraph(inline(" ".join(paragraphs)), styles["AtomicBody"]))
            paragraphs.clear()

    for raw in source.splitlines():
        line = raw.strip()
        if not line:
            flush()
        elif line.startswith("# "):
            flush()
            story.append(Paragraph(inline(line[2:]), styles["AtomicTitle"]))
        elif line.startswith("**Authoritative run:**"):
            flush()
            story.append(Paragraph(inline(line), styles["AtomicMeta"]))
        elif line.startswith("## "):
            flush()
            story.append(Paragraph(inline(line[3:]), styles["AtomicHeading"]))
        else:
            paragraphs.append(line)
    flush()
    return story


def render(source_path: Path, output_path: Path, project_root: Path, max_pages: int = 2) -> int:
    manifest = json.loads((project_root / "reports" / "run_manifest.json").read_text(encoding="utf-8"))
    replacements = _replacements(project_root)
    source = source_path.read_text(encoding="utf-8")
    for marker, value in replacements.items():
        source = source.replace(marker, value)
    if source_path.read_text(encoding="utf-8") != source:
        source_path.write_text(source, encoding="utf-8", newline="\n")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc = BaseDocTemplate(
        str(output_path), pagesize=letter,
        leftMargin=0.58 * inch, rightMargin=0.58 * inch,
        topMargin=0.62 * inch, bottomMargin=0.57 * inch,
        title="AtomicAds AI Technical Submission",
        author="AtomicAds AI project",
        subject=f"Authoritative run {manifest['run_id']}",
    )
    frame = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="body", showBoundary=0)

    def footer(canvas, document):
        canvas.saveState()
        canvas.setStrokeColor(colors.HexColor("#CBD5E1"))
        canvas.setLineWidth(0.5)
        canvas.line(doc.leftMargin, 0.43 * inch, letter[0] - doc.rightMargin, 0.43 * inch)
        canvas.setFont("Helvetica", 7)
        canvas.setFillColor(colors.HexColor("#52647A"))
        canvas.drawString(doc.leftMargin, 0.28 * inch, f"AtomicAds AI | {manifest['run_id']}")
        canvas.drawRightString(letter[0] - doc.rightMargin, 0.28 * inch, f"Page {document.page}")
        canvas.restoreState()

    doc.addPageTemplates([PageTemplate(id="submission", frames=[frame], onPage=footer)])
    doc.build(_markdown_story(source, {}))
    page_count = count_pdf_pages(output_path)
    if page_count > max_pages:
        output_path.unlink(missing_ok=True)
        raise ValueError(f"Technical write-up rendered to {page_count} pages; maximum is {max_pages}")
    validation = {
        "run_id": manifest["run_id"],
        "pdf_path": "docs/submission_writeup.pdf",
        "page_count": page_count,
        "maximum_pages": max_pages,
        "page_count_check": "passed",
        "verification_method": "Counted ReportLab PDF page objects programmatically and required a non-empty PDF.",
        "pdf_sha256": hashlib.sha256(output_path.read_bytes()).hexdigest(),
        "pdf_size_bytes": output_path.stat().st_size,
        "markdown_source_sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
    }
    validation_path = project_root / "reports" / "pdf_validation.json"
    validation_path.write_text(json.dumps(validation, indent=2) + "\n", encoding="utf-8")
    add_artifacts_to_manifest(
        project_root / "reports",
        {
            "submission_writeup_pdf": output_path,
            "submission_writeup_markdown": source_path,
            "pdf_validation.json": validation_path,
        },
    )
    return page_count


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--source", type=Path, default=Path("docs/submission_writeup.md"))
    parser.add_argument("--output", type=Path, default=Path("docs/submission_writeup.pdf"))
    parser.add_argument("--max-pages", type=int, default=2)
    args = parser.parse_args()
    root = args.root.resolve()
    source = args.source if args.source.is_absolute() else root / args.source
    output = args.output if args.output.is_absolute() else root / args.output
    pages = render(source, output, root, args.max_pages)
    print(json.dumps({"pdf": str(output), "page_count": pages, "max_pages": args.max_pages}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
