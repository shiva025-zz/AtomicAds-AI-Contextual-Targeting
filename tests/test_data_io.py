import csv

import pytest

from atomicads.data.io import InputValidationError, load_log, load_targets


def write_csv(path, headers, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(headers)
        writer.writerows(rows)


def test_load_log_preserves_url_and_parses_count(tmp_path):
    path = tmp_path / "matches.csv"
    write_csv(path, ["url", "sampled_count"], [["Example.com/a?x=1", "7"]])
    rows = load_log(path)
    assert rows[0].url == "Example.com/a?x=1"
    assert rows[0].sampled_count == 7


@pytest.mark.parametrize("count", ["x", "-1", ""])
def test_load_log_rejects_invalid_count(tmp_path, count):
    path = tmp_path / "matches.csv"
    write_csv(path, ["url", "sampled_count"], [["example.com/a", count]])
    with pytest.raises(InputValidationError):
        load_log(path)


def test_rejects_wrong_header(tmp_path):
    path = tmp_path / "targets.csv"
    write_csv(path, ["url"], [["example.com"]])
    with pytest.raises(InputValidationError, match="expected columns"):
        load_targets(path)


def test_rejects_extra_csv_field(tmp_path):
    path = tmp_path / "targets.csv"
    path.write_text("target\nexample.com,extra\n", encoding="utf-8")
    with pytest.raises(InputValidationError, match="too many"):
        load_targets(path)

