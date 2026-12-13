"""Run the offline pipeline twice and compare emitted artifacts byte-for-byte."""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

from atomicads.data.io import load_dataset
from atomicads.pipeline import add_artifacts_to_manifest, run_pipeline


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_offline_reproducibility(
    targets: Path,
    matches: Path,
    misses: Path,
    *,
    reference_run_id: str | None = None,
) -> dict[str, object]:
    dataset = load_dataset(targets, matches, misses)
    sources = {"target_list": targets, "match_log": matches, "miss_log": misses}
    with tempfile.TemporaryDirectory(prefix="atomicads-repro-") as temporary:
        root = Path(temporary)
        first_root = root / "run_a"
        second_root = root / "run_b"
        first = run_pipeline(dataset, first_root / "outputs", first_root / "reports", input_files=sources)
        second = run_pipeline(dataset, second_root / "outputs", second_root / "reports", input_files=sources)
        files = (
            "outputs/scored_matches.csv", "outputs/scored_misses.csv", "outputs/recommendations.csv",
            "reports/inventory_analysis.json", "reports/agent_run.json", "reports/crawl_log.csv",
            "reports/crawl_summary.json", "reports/cost_estimate.json", "reports/run_manifest.json",
        )
        comparisons = {}
        for relative in files:
            first_path = first_root / relative
            second_path = second_root / relative
            comparisons[relative] = {
                "byte_identical": first_path.read_bytes() == second_path.read_bytes(),
                "first_sha256": _sha256(first_path),
                "second_sha256": _sha256(second_path),
                "size_bytes_first": first_path.stat().st_size,
                "size_bytes_second": second_path.stat().st_size,
            }
        return {
            "reference_authoritative_run_id": reference_run_id,
            "mode": "offline",
            "inputs": {
                name: {"file_name": path.name, "sha256": _sha256(path), "size_bytes": path.stat().st_size}
                for name, path in sources.items()
            },
            "run_a_id": first["run_id"],
            "run_b_id": second["run_id"],
            "run_a_runtime_seconds": first["runtime_seconds"],
            "run_b_runtime_seconds": second["runtime_seconds"],
            "comparisons": comparisons,
            "byte_identical_required_csvs": all(comparisons[name]["byte_identical"] for name in files[:3]),
            "byte_identical_all_artifacts": all(item["byte_identical"] for item in comparisons.values()),
            "interpretation": "Required scored/recommendation CSVs are compared exactly. Run-specific JSON reports include run IDs, UTC timestamps, and measured timings, so they are expected to differ byte-for-byte even when their deterministic score content agrees.",
        }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--targets", required=True, type=Path)
    parser.add_argument("--matches", required=True, type=Path)
    parser.add_argument("--misses", required=True, type=Path)
    parser.add_argument("--reference-run-id")
    parser.add_argument("--output", type=Path, default=Path("reports/offline_reproducibility.json"))
    args = parser.parse_args()
    report = verify_offline_reproducibility(
        args.targets, args.matches, args.misses, reference_run_id=args.reference_run_id,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    manifest_path = Path("reports/run_manifest.json")
    if args.output.resolve() != manifest_path.resolve() and manifest_path.is_file():
        add_artifacts_to_manifest(manifest_path.parent, {"offline_reproducibility.json": args.output})
    print(json.dumps(report, indent=2))
    return 0 if report["byte_identical_required_csvs"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
