"""Validate independent sufficiency ratings against the exported bundle IDs."""

import argparse
import csv
import json

from resolveai import ROOT

LABELS = {"sufficient", "incomplete", "irrelevant"}


def validate(bundle_path, ratings_path):
    expected = {
        json.loads(line)["id"]
        for line in bundle_path.read_text(encoding="utf8").splitlines()
    }
    seen = set()
    with ratings_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"id", "label", "reason"} <= set(reader.fieldnames or []):
            raise ValueError("Expected id, label and reason columns")
        for row in reader:
            key = row["id"]
            if key in seen or key not in expected:
                raise ValueError(
                    f"Unknown or duplicate bundle ID at line {reader.line_num}"
                )
            if (row["label"] or "").strip().lower() not in LABELS or not (
                row["reason"] or ""
            ).strip():
                raise ValueError(
                    f"Valid label and reason required at line {reader.line_num}"
                )
            seen.add(key)
    if seen != expected:
        raise ValueError(f"Missing ratings for {len(expected - seen)} bundles")
    return len(seen)


if __name__ == "__main__":
    from pathlib import Path

    parser = argparse.ArgumentParser()
    parser.add_argument("ratings", type=Path)
    args = parser.parse_args()
    print(
        validate(ROOT / "data/sufficiency_review/bundles.jsonl", args.ratings),
        "complete ratings",
    )
