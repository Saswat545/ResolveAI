"""Trace historical IBM false abstentions and compare segmentation in isolation."""

import json
import os
from collections import Counter
from unittest.mock import patch

from resolveai import ROOT
from src.evaluate_ibm import token_f1
from src.pipeline import Pipeline, extract
from src.retrieval import read


def main():
    if os.environ.get("RESOLVEAI_PROVIDER") == "gemini":
        raise RuntimeError("This diagnostic requires the local extractive provider")
    reports = ROOT / "reports"
    historical = json.loads((reports / "ibm_gold.json").read_text())["rows"]
    originals = {}
    for split in ("training", "dev"):
        path = ROOT / "data/ibm" / f"{split}_Q_A.json"
        originals.update(
            {r["QUESTION_ID"]: r for r in json.loads(path.read_text(encoding="utf8"))}
        )
    tickets = read("tickets")
    pipeline = Pipeline()
    original_check = pipeline.check
    rows = []
    for row in historical:

        def compare(claims, passages):
            with patch("src.pipeline.claim_sentences", side_effect=lambda text: [text]):
                unsplit.extend(original_check(claims, passages))
            return original_check(claims, passages)

        unsplit = []
        ticket = tickets[row["qid"]]
        question = ticket["question"]
        with patch.object(pipeline, "check", side_effect=compare):
            result = pipeline.run(question)
        last = [s for s in result["trace"] if s["stage"] == "retrieval"][-1]
        verified = [s for s in result["trace"] if s["stage"] == "verification"]
        relevant = set(ticket["relevant"])
        selected = {p["id"]: p["text"] for p in result["passages"]}
        broader = set(selected) | {p["id"] for p in last["rejected"]}
        candidate = extract(question, selected)
        references = [
            originals[i]["ANSWER"]
            for i in row["original_ids"]
            if originals[i]["ANSWERABLE"] == "Y"
        ]
        overlap = max(
            (token_f1(" ".join(c["text"] for c in candidate), r) for r in references),
            default=0.0,
        )
        if not relevant:
            stage = "no labeled relevant passage"
        elif not relevant.intersection(selected):
            stage = (
                "relevant passage below cutoff"
                if relevant.intersection(broader)
                else "relevant passage outside ranked candidates"
            )
        elif not verified:
            stage = "evidence gate despite relevant passage"
        elif not candidate:
            stage = "no extractive candidate"
        elif not any(c["citation"] in relevant for c in candidate):
            stage = "extractor selected a different passage"
        elif not overlap:
            stage = "candidate has zero reference token overlap"
        elif result["status"] != "answered":
            stage = "verification rejected candidate with reference overlap"
        else:
            stage = "answered"
        historical_miss = row["answerable"] and not row["delivered"]
        rows.append(
            dict(
                qid=row["qid"],
                original_ids=row["original_ids"],
                historical_false_abstention=historical_miss,
                stage=stage,
                evidence=last["evidence"],
                candidate_token_f1=overlap,
                answerable=row["answerable"],
                segmented_delivered=result["status"] == "answered",
                unsplit_delivered=bool(unsplit)
                and all(c["supported"] for c in unsplit),
                segmented_checks=sum(len(s["checks"]) for s in verified),
                unsplit_checks=len(unsplit),
            )
        )
    result = dict(
        protocol="Historical IBM test for diagnostics only. Stage inferred from labels and traces. Relevance does not prove sufficiency, and overlap does not prove correctness.",
        historical_false_abstentions=dict(
            Counter(r["stage"] for r in rows if r["historical_false_abstention"])
        ),
        segmentation_disagreements=sum(
            r["segmented_delivered"] != r["unsplit_delivered"] for r in rows
        ),
        rows=rows,
    )
    (reports / "ibm-abstention-diagnostics.json").write_text(
        json.dumps(result, indent=2)
    )
    print(result["historical_false_abstentions"], result["segmentation_disagreements"])


if __name__ == "__main__":
    main()
