"""Compare two blinded reviews and merge explicit adjudications."""

import argparse
import csv
import json
from pathlib import Path

from resolveai import ROOT
from scripts.validate_sufficiency import LABELS, validate

FOLDER = ROOT / "data/sufficiency_review"


def read_ratings(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        row["label"] = row["label"].strip().lower()
        row["reason"] = row["reason"].strip()
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("reviewer_a", type=Path)
    parser.add_argument("reviewer_b", type=Path)
    parser.add_argument("--adjudications", type=Path)
    parser.add_argument("--output", type=Path, help="Path for the merged ratings CSV")
    args = parser.parse_args()
    bundle_path = FOLDER / "bundles.jsonl"
    if args.reviewer_a.resolve() == args.reviewer_b.resolve():
        parser.error("Use two separate reviewer exports")
    for path in (args.reviewer_a, args.reviewer_b):
        validate(bundle_path, path)
    a, b = [
        {row["id"]: row for row in read_ratings(path)}
        for path in (args.reviewer_a, args.reviewer_b)
    ]
    disagreements = {key for key in a if a[key]["label"] != b[key]["label"]}
    agreed = {}
    for key in sorted(a.keys() - disagreements):
        agreed[key] = dict(
            id=key,
            label=a[key]["label"],
            reason=f"A: {a[key]['reason']} | B: {b[key]['reason']}",
        )
    if args.adjudications:
        rows = read_ratings(args.adjudications)
        if {r["id"] for r in rows} != disagreements or len(rows) != len(disagreements):
            parser.error(
                "Provide exactly one adjudication for every disputed bundle ID"
            )
        for row in rows:
            if row["label"] not in LABELS or not row["reason"]:
                parser.error("Adjudications require a supported label and a reason")
            agreed[row["id"]] = row
    output_path = (
        (args.output or FOLDER / "adjudicated.csv") if len(agreed) == len(a) else None
    )
    if output_path and output_path.exists():
        parser.error("Merged output already exists. Choose a new path with --output.")
    report = dict(
        merged_ratings=str(output_path) if output_path else None,
        total=len(a),
        agreed=len(a) - len(disagreements),
        agreement_rate=(len(a) - len(disagreements)) / len(a),
        reviewer_a=args.reviewer_a.name,
        reviewer_b=args.reviewer_b.name,
        disagreements=[
            dict(id=key, reviewer_a=a[key], reviewer_b=b[key])
            for key in sorted(disagreements)
        ],
    )
    (FOLDER / "disagreements.json").write_text(
        json.dumps(report, indent=2), encoding="utf8"
    )
    if output_path:
        with output_path.open("x", encoding="utf8", newline="") as stream:
            writer = csv.DictWriter(
                stream, fieldnames=["id", "label", "reason"], extrasaction="ignore"
            )
            writer.writeheader()
            writer.writerows(agreed[key] for key in sorted(agreed))
        validate(bundle_path, output_path)
    print(f"{len(disagreements)} of {len(a)} bundles disagree")


if __name__ == "__main__":
    main()
