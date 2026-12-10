"""Build a self-contained, blinded local evidence-annotation page."""

import hashlib
import json

from resolveai import ROOT

FOLDER = ROOT / "data/sufficiency_review"


def main():
    dataset = (FOLDER / "bundles.jsonl").read_bytes()
    bundles = [
        {key: row[key] for key in ("id", "question", "passages")}
        for row in map(json.loads, dataset.splitlines())
    ]
    if not bundles or len({row["id"] for row in bundles}) != len(bundles):
        raise ValueError("Review bundles must have distinct IDs")
    payload = json.dumps(
        dict(revision=hashlib.sha256(dataset).hexdigest(), bundles=bundles)
    )
    template = (ROOT / "frontend/annotation/review.html").read_text(
        encoding="utf-8-sig"
    )
    output = FOLDER / "review.html"
    output.write_text(
        template.replace("__BUNDLES__", payload.replace("<", "\\u003c")),
        encoding="utf8",
    )
    print(output)


if __name__ == "__main__":
    main()
