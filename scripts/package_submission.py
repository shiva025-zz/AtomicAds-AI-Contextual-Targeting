"""Build a private-data-safe, manifest-verified submission archive."""

from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path, PurePosixPath


FORBIDDEN_NAMES = {".env", "target_list.csv", "match_log.csv", "miss_log.csv"}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _safe_relative(root: Path, raw: str) -> tuple[Path, str]:
    posix = PurePosixPath(raw)
    if posix.is_absolute() or ".." in posix.parts or "\\" in raw:
        raise ValueError(f"Unsafe archive path: {raw!r}")
    source = (root / Path(*posix.parts)).resolve()
    if not source.is_relative_to(root.resolve()):
        raise ValueError(f"Archive path escapes project root: {raw!r}")
    member = posix.as_posix()
    if any(part in {".git", ".venv", "__pycache__", ".pytest_cache"} for part in posix.parts):
        raise ValueError(f"Transient file cannot be packaged: {raw!r}")
    if any(part in FORBIDDEN_NAMES for part in posix.parts):
        raise ValueError(f"Private source or secret cannot be packaged: {raw!r}")
    return source, member


def collect_submission_files(project_root: str | Path) -> list[tuple[Path, str]]:
    """Collect source/docs plus exactly the outputs named by the final manifest."""
    root = Path(project_root).resolve()
    manifest_path = root / "reports" / "run_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError("reports/run_manifest.json is required before packaging")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("authoritative") is not True or not manifest.get("run_id"):
        raise ValueError("Run manifest is missing an authoritative run ID")

    members: dict[str, Path] = {}
    fixed = [
        "CHANGELOG.md", "README.md", ".env.example", ".gitignore", "app.py", "pyproject.toml", "requirements.txt",
        ".streamlit/config.toml", "docs/architecture.md", "docs/submission_writeup.md", "docs/submission_writeup.pdf",
        "data/validation/README.md", "data/validation/labels_template.csv",
        "scripts/render_submission.py", "scripts/package_submission.py", "scripts/check_reproducibility.py", "scripts/validate_outputs.py",
    ]
    fixed.extend(path.relative_to(root).as_posix() for path in (root / "src" / "atomicads").rglob("*.py"))
    fixed.extend(path.relative_to(root).as_posix() for path in (root / "tests").rglob("*.py"))
    workflow = root / ".github" / "workflows"
    if workflow.is_dir():
        fixed.extend(path.relative_to(root).as_posix() for path in workflow.rglob("*.yml"))
        fixed.extend(path.relative_to(root).as_posix() for path in workflow.rglob("*.yaml"))

    for raw in fixed:
        path, member = _safe_relative(root, raw)
        if path.is_file():
            members[member] = path

    required = {
        "CHANGELOG.md", "README.md", ".env.example", "requirements.txt", "pyproject.toml", "app.py",
        ".streamlit/config.toml", "docs/architecture.md", "docs/submission_writeup.md", "docs/submission_writeup.pdf",
        "src/atomicads/pipeline.py", "tests/test_pipeline.py",
        "outputs/scored_matches.csv", "outputs/scored_misses.csv", "outputs/recommendations.csv",
        "reports/inventory_analysis.json", "reports/agent_run.json", "reports/crawl_log.csv",
        "reports/crawl_summary.json", "reports/cost_estimate.json",
        "reports/output_validation.json", "reports/offline_reproducibility.json", "reports/pdf_validation.json",
    }
    for artifact_name, item in manifest.get("artifacts", {}).items():
        path, member = _safe_relative(root, str(item["path"]))
        if not path.is_file():
            raise FileNotFoundError(f"Manifest artifact is missing: {member}")
        if _sha256(path) != item.get("sha256"):
            raise ValueError(f"Manifest hash does not match artifact: {member}")
        members[member] = path
    manifest_source, manifest_member = _safe_relative(root, "reports/run_manifest.json")
    members[manifest_member] = manifest_source
    missing_fixed = required - members.keys()
    if missing_fixed:
        raise FileNotFoundError(f"Required submission files are missing: {sorted(missing_fixed)}")

    for member in members:
        parts = PurePosixPath(member).parts
        if any(part in FORBIDDEN_NAMES for part in parts) or member.lower().endswith(".pdf") and "assignment" in member.lower():
            raise ValueError(f"Forbidden private assignment file in package set: {member}")
    return sorted(((path, member) for member, path in members.items()), key=lambda item: item[1])


def build_submission_zip(project_root: str | Path, output_path: str | Path) -> dict[str, object]:
    root = Path(project_root).resolve()
    output = Path(output_path).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    temporary.unlink(missing_ok=True)
    files = collect_submission_files(root)
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for path, member in files:
            archive.write(path, member)
    with zipfile.ZipFile(temporary, "r") as archive:
        corrupt = archive.testzip()
        if corrupt is not None:
            temporary.unlink(missing_ok=True)
            raise zipfile.BadZipFile(f"Archive integrity check failed at {corrupt}")
        names = set(archive.namelist())
        if any(Path(name).name in FORBIDDEN_NAMES for name in names):
            temporary.unlink(missing_ok=True)
            raise ValueError("Archive contains a forbidden original input or secret")
    temporary.replace(output)
    return {
        "archive": str(output),
        "sha256": _sha256(output),
        "size_bytes": output.stat().st_size,
        "file_count": len(files),
        "contents": [member for _, member in files],
        "integrity": "passed",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, default=Path("dist/AtomicAdsAI_Final_Submission.zip"))
    args = parser.parse_args()
    output = args.output if args.output.is_absolute() else args.root.resolve() / args.output
    print(json.dumps(build_submission_zip(args.root, output), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
