"""Export blinded natural retrieval bundles for independent sufficiency review."""

import csv
import json

from resolveai import ROOT
from src.retrieval import Retrieval, read


def main():
    folder = ROOT / "data/sufficiency_review"
    folder.mkdir(exist_ok=True)
    index = Retrieval()
    rows = []
    for key, ticket in sorted(read("tickets").items()):
        if ticket["split"] != "validation":
            continue
        passages = [index.passages[k] for k, _ in index.search(ticket["question"], k=3)]
        rows.append({"id": key, "question": ticket["question"], "passages": passages})
    (folder / "bundles.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf8"
    )
    template = folder / "blank_ratings.csv"
    with template.open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "label", "reason"])
        writer.writerows((row["id"], "", "") for row in rows)
    print(len(rows), "validation bundles")


if __name__ == "__main__":
    main()
