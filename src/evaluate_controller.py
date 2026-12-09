"""Local controller ablations on identical tickets, using citation relevance as a proxy."""

import json
from collections import defaultdict

import numpy as np

from resolveai import ROOT
from src.pipeline import Pipeline, extract
from src.retrieval import read


def main():
    pipe = Pipeline()
    systems = defaultdict(list)
    traces = []
    for qid, t in read("tickets").items():
        if t["split"] != "test":
            continue
        answer = pipe.run(t["question"])
        retrieval = [s for s in answer["trace"] if s["stage"] == "retrieval"]
        targets = set(t["relevant"])
        first = {
            p["id"]: pipe.retrieval.passages[p["id"]]
            for p in retrieval[0]["candidates"]
        }
        final = {p["id"]: p["text"] for p in answer["passages"]}
        initial = extract(t["question"], first)
        for policy, claims in [
            ("unfiltered_extract", initial),
            ("no_correction", answer["claims"] if len(retrieval) == 1 else []),
            (
                "no_verification",
                extract(t["question"], final)
                if any(s["stage"] == "routing" for s in answer["trace"])
                else [],
            ),
            ("full", answer["claims"]),
        ]:
            systems[policy].append(
                (bool(claims), any(c["citation"] in targets for c in claims))
            )
        traces.append(
            dict(
                qid=qid,
                attempts=len(retrieval),
                latency_ms=answer["latency_ms"],
                status=answer["status"],
                initial_relevant=bool(targets.intersection(first)),
                final_relevant=bool(targets.intersection(final)),
            )
        )
    summary = {}
    for k, rows in systems.items():
        delivered, relevant = np.array(rows).sum(axis=0)
        summary[k] = dict(
            tickets=len(rows),
            delivered=int(delivered),
            coverage=delivered / len(rows),
            relevant_citation_per_ticket=relevant / len(rows),
            relevant_citation_among_delivered=relevant / delivered
            if delivered
            else None,
        )
    retries = [r for r in traces if r["attempts"] == 2]
    report = dict(
        systems=summary,
        corrected=len(retries),
        recovered=sum(
            not r["initial_relevant"] and r["final_relevant"] for r in retries
        ),
        lost=sum(r["initial_relevant"] and not r["final_relevant"] for r in retries),
        p95_ms=float(np.quantile([r["latency_ms"] for r in traces], 0.95)),
        threshold=pipe.threshold,
        traces=traces,
    )
    (ROOT / "reports/controller.json").write_text(json.dumps(report, indent=2))
    print(summary)


if __name__ == "__main__":
    main()
