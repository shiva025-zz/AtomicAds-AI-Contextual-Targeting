import csv

from atomicads.data.io import load_dataset
from atomicads.pipeline import add_artifacts_to_manifest, run_pipeline
from scripts.validate_outputs import validate_outputs


def _write(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def test_output_validator_checks_order_longest_match_and_hashes(tmp_path):
    inputs = tmp_path / "inputs"
    targets = inputs / "target_list.csv"
    matches = inputs / "match_log.csv"
    misses = inputs / "miss_log.csv"
    _write(targets, ["target"], [["example.com"], ["example.com/home"]])
    _write(matches, ["url", "sampled_count"], [["example.com/home/mortgage-guide", 7]])
    _write(misses, ["url", "sampled_count"], [["new.example/first-time-home-buyer", 4]])
    dataset = load_dataset(targets, matches, misses)
    run_pipeline(
        dataset,
        tmp_path / "outputs",
        tmp_path / "reports",
        input_files={"target_list": targets, "match_log": matches, "miss_log": misses},
    )

    result = validate_outputs(tmp_path, targets, matches, misses)
    assert result["passed"] is True
    assert result["row_counts"]["matches_output"] == 1
    assert result["row_counts"]["misses_output"] == 1
    assert result["original_inputs_hashes_match_manifest"] is True

    scored = tmp_path / "outputs" / "scored_matches.csv"
    with scored.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    rows[0]["matched_target"] = "example.com"
    with scored.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    invalid = validate_outputs(tmp_path, targets, matches, misses)
    assert invalid["passed"] is False
    assert any("longest matching target" in error for error in invalid["errors"])
    assert any("hash-mismatched" in error for error in invalid["errors"])


def test_output_validator_rejects_keep_actions_and_wrong_recommendation_scope_counts(tmp_path):
    inputs = tmp_path / "inputs"
    targets = inputs / "target_list.csv"
    matches = inputs / "match_log.csv"
    misses = inputs / "miss_log.csv"
    _write(targets, ["target"], [["example.com"]])
    _write(matches, ["url", "sampled_count"], [["example.com/home-buying-guide", 7]])
    _write(misses, ["url", "sampled_count"], [["new.example/recipe", 4]])
    dataset = load_dataset(targets, matches, misses)
    run_pipeline(
        dataset,
        tmp_path / "outputs",
        tmp_path / "reports",
        input_files={"target_list": targets, "match_log": matches, "miss_log": misses},
    )

    recommendations = tmp_path / "outputs" / "recommendations.csv"
    recommendations.write_text(
        "target,action,level,score,url_count,sampled_count,reason\n"
        "example.com,keep,site,35,1,7,Test invalid keep action\n",
        encoding="utf-8",
    )
    invalid_action = validate_outputs(tmp_path, targets, matches, misses)
    assert any("invalid action" in error for error in invalid_action["errors"])

    recommendations.write_text(
        "target,action,level,score,url_count,sampled_count,reason\n"
        "example.com,remove,site,35,99,999,Test incorrect match scope counts\n",
        encoding="utf-8",
    )
    invalid_counts = validate_outputs(tmp_path, targets, matches, misses)
    assert any("do not match the remove scope" in error for error in invalid_counts["errors"])


def test_output_validator_counts_matched_evidence_for_narrow_replacement_add(tmp_path):
    inputs = tmp_path / "inputs"
    targets = inputs / "target_list.csv"
    matches = inputs / "match_log.csv"
    misses = inputs / "miss_log.csv"
    _write(targets, ["target"], [["example.com"]])
    _write(matches, ["url", "sampled_count"], [["example.com/home/buying-guide", 7]])
    _write(misses, ["url", "sampled_count"], [["new.example/recipe", 4]])
    dataset = load_dataset(targets, matches, misses)
    run_pipeline(
        dataset,
        tmp_path / "outputs",
        tmp_path / "reports",
        input_files={"target_list": targets, "match_log": matches, "miss_log": misses},
    )

    recommendations = tmp_path / "outputs" / "recommendations.csv"
    recommendations.write_text(
        "target,action,level,score,url_count,sampled_count,reason\n"
        "example.com/home,add,section,80,1,7,Narrow replacement supported by one matched URL\n",
        encoding="utf-8",
    )
    add_artifacts_to_manifest(tmp_path / "reports", {"recommendations.csv": recommendations})

    result = validate_outputs(tmp_path, targets, matches, misses)
    assert not any("recommendations row" in error for error in result["errors"])

    recommendations.write_text(
        "target,action,level,score,url_count,sampled_count,reason\n"
        "example.com/home,add,section,80,1,4,Narrow replacement supported by one matched URL\n",
        encoding="utf-8",
    )
    add_artifacts_to_manifest(tmp_path / "reports", {"recommendations.csv": recommendations})
    invalid = validate_outputs(tmp_path, targets, matches, misses)
    assert any("do not match the add scope" in error for error in invalid["errors"])
