"""Validate final assignment CSV schemas, order, scores, matching, and provenance."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

from atomicads.data.io import load_dataset
from atomicads.data.urls import canonicalize_url, most_specific_match, target_matches
from atomicads.pipeline import add_artifacts_to_manifest
from atomicads.recommendations import RECOMMENDATION_COLUMNS
from atomicads.scored_output import MATCH_COLUMNS, MISS_COLUMNS


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        return list(reader.fieldnames or []), list(reader)


def validate_outputs(
    project_root: str | Path,
    targets_path: str | Path,
    matches_path: str | Path,
    misses_path: str | Path,
) -> dict[str, object]:
    root = Path(project_root)
    source = {"target_list": Path(targets_path), "match_log": Path(matches_path), "miss_log": Path(misses_path)}
    dataset = load_dataset(source["target_list"], source["match_log"], source["miss_log"])
    errors: list[str] = []
    outputs = {
        "matches": (root / "outputs" / "scored_matches.csv", MATCH_COLUMNS, dataset.matches),
        "misses": (root / "outputs" / "scored_misses.csv", MISS_COLUMNS, dataset.misses),
        "recommendations": (root / "outputs" / "recommendations.csv", RECOMMENDATION_COLUMNS, None),
    }
    parsed = {}
    for name, (path, expected_columns, input_rows) in outputs.items():
        columns, rows = _read(path)
        parsed[name] = rows
        if columns != expected_columns:
            errors.append(f"{name}: columns {columns} do not equal {expected_columns}")
        if input_rows is not None and len(rows) != len(input_rows):
            errors.append(f"{name}: expected {len(input_rows)} rows, got {len(rows)}")

    crawl_rows = _read(root / "reports" / "crawl_log.csv")[1]
    crawl_by_url = {row["url"]: row for row in crawl_rows}
    targets_by_domain: dict[str, list[str]] = {}
    for target in dataset.targets:
        targets_by_domain.setdefault(canonicalize_url(target).domain, []).append(target)

    for name, source_rows in (("matches", dataset.matches), ("misses", dataset.misses)):
        output_rows = parsed[name]
        source_urls = [row.url for row in source_rows]
        output_urls = [row.get("url", "") for row in output_rows]
        if source_urls != output_urls:
            errors.append(f"{name}: URL order/content does not match the source log")
        for index, row in enumerate(output_rows, start=1):
            try:
                score = int(row["score"])
                if str(score) != row["score"] or not 0 <= score <= 100:
                    errors.append(f"{name} row {index}: score is not an integer in 0..100")
            except (KeyError, ValueError):
                errors.append(f"{name} row {index}: invalid score")
            if not row.get("reason", "").strip():
                errors.append(f"{name} row {index}: reason is empty")
            provenance = row.get("scored_from", "")
            if provenance not in {"url", "crawl", "crawl_failed"}:
                errors.append(f"{name} row {index}: invalid scored_from={provenance!r}")
            crawl = crawl_by_url.get(row.get("url", ""))
            if provenance == "crawl" and (crawl is None or crawl["outcome"] != "crawled"):
                errors.append(f"{name} row {index}: crawl score lacks successful crawl evidence")
            if provenance == "crawl_failed" and (crawl is None or crawl["outcome"] != "failed"):
                errors.append(f"{name} row {index}: crawl_failed lacks a failed crawl record")
            if provenance == "url" and crawl is not None and crawl["outcome"] not in {"skipped"}:
                errors.append(f"{name} row {index}: URL-only score conflicts with crawl outcome {crawl['outcome']!r}")
            if name == "matches":
                expected = most_specific_match(targets_by_domain.get(canonicalize_url(row.get("url", "")).domain, []), row.get("url", ""))
                if row.get("matched_target") != expected:
                    errors.append(f"matches row {index}: matched_target is not the longest matching target")

    recommendation_rows = parsed["recommendations"]
    valid_actions = {"add", "remove"}
    valid_levels = {"site", "section", "page"}
    target_keys = {
        (canonicalize_url(target).domain, canonicalize_url(target).path): target
        for target in dataset.targets
    }
    recommendation_keys: set[tuple[str, str]] = set()
    for index, row in enumerate(recommendation_rows, start=1):
        target = (row.get("target") or "").strip()
        try:
            parsed_target = canonicalize_url(target)
        except ValueError:
            errors.append(f"recommendations row {index}: invalid target URL")
            continue
        key = (parsed_target.domain, parsed_target.path)
        if key in recommendation_keys:
            errors.append(f"recommendations row {index}: duplicate or conflicting target proposal")
        recommendation_keys.add(key)
        if row.get("action") not in valid_actions:
            errors.append(f"recommendations row {index}: invalid action {row.get('action')!r}")
        if row.get("level") not in valid_levels:
            errors.append(f"recommendations row {index}: invalid level {row.get('level')!r}")
        if not row.get("reason", "").strip():
            errors.append(f"recommendations row {index}: reason is empty")
        for field in ("score", "url_count", "sampled_count"):
            try:
                number = int(row[field])
                if str(number) != row[field] or number < 0 or field == "score" and number > 100:
                    errors.append(f"recommendations row {index}: invalid integer {field}={row[field]!r}")
            except (KeyError, ValueError):
                errors.append(f"recommendations row {index}: invalid integer {field}")
        action = row.get("action")
        if action == "remove" and key not in target_keys:
            errors.append(f"recommendations row {index}: remove target is not in target_list.csv")
        if action == "add" and key in target_keys:
            errors.append(f"recommendations row {index}: add target already exists in target_list.csv")
        if action in {"add", "remove"}:
            is_replacement = action == "add" and "replacement supported by" in row.get("reason", "").lower()
            supporting_rows = dataset.matches if action == "remove" or is_replacement else dataset.misses
            matching_rows = [source_row for source_row in supporting_rows if target_matches(target, source_row.url)]
            try:
                expected_count = len(matching_rows)
                expected_traffic = sum(source_row.sampled_count for source_row in matching_rows)
                actual_count = int(row["url_count"])
                actual_traffic = int(row["sampled_count"])
                if (actual_count, actual_traffic) != (expected_count, expected_traffic):
                    errors.append(
                        f"recommendations row {index}: url_count/sampled_count do not match the "
                        f"{action} scope in its source log"
                    )
                if action == "add" and not matching_rows:
                    support_kind = "matched replacement" if is_replacement else "missed URL"
                    errors.append(f"recommendations row {index}: add target matches no {support_kind} evidence")
            except (KeyError, ValueError):
                pass

    manifest_path = root / "reports" / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    source_hashes = manifest.get("input_files", {})
    for name, path in source.items():
        expected = source_hashes.get(name, {}).get("sha256")
        if expected != _sha256(path):
            errors.append(f"source input {name} hash differs from run manifest")
    for filename, item in manifest.get("artifacts", {}).items():
        artifact = root / Path(*Path(item["path"]).parts)
        if not artifact.is_file() or _sha256(artifact) != item.get("sha256"):
            errors.append(f"manifest artifact {filename} is missing or hash-mismatched")

    return {
        "run_id": manifest.get("run_id"),
        "passed": not errors,
        "errors": errors,
        "row_counts": {
            "targets": len(dataset.targets), "matches_input": len(dataset.matches),
            "matches_output": len(parsed["matches"]), "misses_input": len(dataset.misses),
            "misses_output": len(parsed["misses"]), "recommendations": len(recommendation_rows),
            "crawl_log": len(crawl_rows),
        },
        "schemas": {
            "scored_matches": MATCH_COLUMNS,
            "scored_misses": MISS_COLUMNS,
            "recommendations": RECOMMENDATION_COLUMNS,
        },
        "crawl_provenance_counts": {
            group: {source_name: sum(row.get("scored_from") == source_name for row in rows)
                    for source_name in ("url", "crawl", "crawl_failed")}
            for group, rows in (("matches", parsed["matches"]), ("misses", parsed["misses"]))
        },
        "original_inputs_hashes_match_manifest": not any("source input" in error for error in errors),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--targets", required=True, type=Path)
    parser.add_argument("--matches", required=True, type=Path)
    parser.add_argument("--misses", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("reports/output_validation.json"))
    args = parser.parse_args()
    report = validate_outputs(args.root, args.targets, args.matches, args.misses)
    output = args.output if args.output.is_absolute() else args.root / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    add_artifacts_to_manifest(args.root / "reports", {"output_validation.json": output})
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
