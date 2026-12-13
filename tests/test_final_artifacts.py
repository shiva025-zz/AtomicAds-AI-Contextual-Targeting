import hashlib
import json
import zipfile
from pathlib import Path

import pytest
from reportlab.pdfgen import canvas

from scripts.package_submission import build_submission_zip
from scripts.render_submission import count_pdf_pages


def test_pdf_page_counter_counts_pages_and_rejects_non_pdf(tmp_path):
    pdf_path = tmp_path / "sample.pdf"
    document = canvas.Canvas(str(pdf_path))
    document.drawString(50, 750, "First page")
    document.showPage()
    document.drawString(50, 750, "Second page")
    document.save()

    assert count_pdf_pages(pdf_path) == 2
    invalid = tmp_path / "bad.pdf"
    invalid.write_text("not a pdf", encoding="utf-8")
    with pytest.raises(ValueError, match="not a PDF"):
        count_pdf_pages(invalid)


def test_submission_zip_contains_manifest_outputs_and_excludes_private_inputs(tmp_path):
    root = tmp_path / "project"
    artifacts = [
        "outputs/scored_matches.csv", "outputs/scored_misses.csv", "outputs/recommendations.csv",
        "reports/inventory_analysis.json", "reports/agent_run.json", "reports/crawl_log.csv",
        "reports/crawl_summary.json", "reports/cost_estimate.json", "reports/output_validation.json",
        "reports/offline_reproducibility.json", "reports/pdf_validation.json",
    ]
    fixed = [
        "CHANGELOG.md", "README.md", ".env.example", ".gitignore", "app.py", "pyproject.toml", "requirements.txt",
        ".streamlit/config.toml", "docs/architecture.md", "docs/submission_writeup.md", "docs/submission_writeup.pdf",
        "src/atomicads/pipeline.py", "tests/test_pipeline.py",
        "data/validation/README.md", "data/validation/labels_template.csv",
        "scripts/render_submission.py", "scripts/package_submission.py",
    ]
    contents = {}
    for relative in fixed + artifacts:
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"%PDF-sample" if relative.endswith(".pdf") else relative.encode())
        contents[relative] = path.read_bytes()
    (root / "target_list.csv").write_text("target\nprivate.example", encoding="utf-8")
    (root / "match_log.csv").write_text("url,sampled_count\nprivate.example,1", encoding="utf-8")
    (root / ".env").write_text("SECRET=do-not-copy", encoding="utf-8")
    manifest = {
        "run_id": "atomicads-test-run",
        "authoritative": True,
        "artifacts": {
            Path(name).name: {
                "path": name,
                "sha256": hashlib.sha256(contents[name]).hexdigest(),
            }
            for name in artifacts
        },
    }
    reports_manifest = root / "reports" / "run_manifest.json"
    reports_manifest.write_text(json.dumps(manifest), encoding="utf-8")

    result = build_submission_zip(root, root / "dist" / "AtomicAdsAI_Final_Submission.zip")
    archive_path = Path(result["archive"])
    with zipfile.ZipFile(archive_path) as archive:
        assert archive.testzip() is None
        names = set(archive.namelist())
        assert set(artifacts).issubset(names)
        assert "reports/run_manifest.json" in names
        assert "README.md" in names and "docs/submission_writeup.pdf" in names
        assert not any(Path(name).name in {".env", "target_list.csv", "match_log.csv", "miss_log.csv"} for name in names)
        assert not any("venv" in name.lower() for name in names)
    assert result["integrity"] == "passed"
