"""Strict, read-only ingestion for the three assignment CSV files."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

from atomicads.data.urls import canonicalize_url


class InputValidationError(ValueError):
    """Raised when an input file does not meet the documented CSV contract."""


@dataclass(frozen=True)
class LogRow:
    url: str
    sampled_count: int


@dataclass(frozen=True)
class Dataset:
    targets: list[str]
    matches: list[LogRow]
    misses: list[LogRow]


def _read_rows(path: Path, expected: list[str]) -> list[dict[str, str]]:
    if not path.is_file():
        raise InputValidationError(f"Input file does not exist: {path}")
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream, restkey="__extra__")
            if reader.fieldnames != expected:
                raise InputValidationError(
                    f"{path.name}: expected columns {expected}, got {reader.fieldnames}"
                )
            rows: list[dict[str, str]] = []
            for line_number, row in enumerate(reader, start=2):
                if row.get("__extra__") is not None:
                    raise InputValidationError(
                        f"{path.name}:{line_number}: too many CSV fields"
                    )
                if any(value is None for value in row.values()):
                    raise InputValidationError(
                        f"{path.name}:{line_number}: too few CSV fields"
                    )
                rows.append({key: value for key, value in row.items() if key != "__extra__"})
            return rows
    except UnicodeDecodeError as exc:
        raise InputValidationError(f"{path.name}: file is not valid UTF-8") from exc
    except csv.Error as exc:
        raise InputValidationError(f"{path.name}: malformed CSV: {exc}") from exc


def load_targets(path: str | Path) -> list[str]:
    """Load target strings exactly as stored and validate their domains."""
    source = Path(path)
    rows = _read_rows(source, ["target"])
    targets: list[str] = []
    for line_number, row in enumerate(rows, start=2):
        target = row["target"]
        if not target.strip():
            raise InputValidationError(f"{source.name}:{line_number}: target is blank")
        try:
            canonicalize_url(target)
        except ValueError as exc:
            raise InputValidationError(f"{source.name}:{line_number}: {exc}") from exc
        targets.append(target)
    return targets


def load_log(path: str | Path) -> list[LogRow]:
    """Load a match or miss log, validating URL and sampled traffic values."""
    source = Path(path)
    rows = _read_rows(source, ["url", "sampled_count"])
    result: list[LogRow] = []
    for line_number, row in enumerate(rows, start=2):
        url = row["url"]
        if not url.strip():
            raise InputValidationError(f"{source.name}:{line_number}: url is blank")
        try:
            canonicalize_url(url)
        except ValueError as exc:
            raise InputValidationError(f"{source.name}:{line_number}: {exc}") from exc
        try:
            sampled_count = int(row["sampled_count"].strip())
        except (ValueError, AttributeError) as exc:
            raise InputValidationError(
                f"{source.name}:{line_number}: sampled_count must be an integer"
            ) from exc
        if sampled_count < 0:
            raise InputValidationError(
                f"{source.name}:{line_number}: sampled_count cannot be negative"
            )
        result.append(LogRow(url=url, sampled_count=sampled_count))
    return result


def load_dataset(target_path: str | Path, match_path: str | Path, miss_path: str | Path) -> Dataset:
    """Load the three files without modifying or rewriting any source data."""
    return Dataset(
        targets=load_targets(target_path),
        matches=load_log(match_path),
        misses=load_log(miss_path),
    )

