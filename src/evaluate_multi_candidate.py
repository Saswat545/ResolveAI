"""Compare the existing controller with bounded multi-candidate answer selection."""

import json
import os
import time

import numpy as np
import pyarrow.parquet as pq

from resolveai import DATA, ROOT
from src.evaluate_ibm import token_f1
from src.multi_candidate import select_answer
from src.pipeline import Pipeline
from src.prepare import digest
from src.retrieval import read


def main():
    if os.environ.get("RESOLVEAI_PROVIDER") == "gemini":
        raise RuntimeError("This experiment requires local inference")
    originals = json.loads(
        (ROOT / "data/ibm/training_Q_A.json").read_text(encoding="utf8")
    )
    originals = {r["QUESTION_ID"]: r for r in originals}
    tickets = read("tickets")
    refs = {}
    for row in pq.read_table(DATA, columns=["id", "question"]).to_pylist():
        key = digest(" ".join(row["question"].split()).casefold())
        native = originals.get(row["id"].removeprefix("techqa_"))
        if native and key in tickets and tickets[key]["split"] == "validation":
            spans = refs.setdefault(key, set())
            if native["ANSWERABLE"] == "Y":
                spans.add(native["ANSWER"])
    pipeline = Pipeline()
    rows = []
    for key, spans in refs.items():
        ticket = tickets[key]
        baseline = pipeline.run(ticket["question"])
        passages = {p["id"]: p["text"] for p in baseline["passages"]}
        start = time.perf_counter()
        eligible = any(step["stage"] == "routing" for step in baseline["trace"])
        answer, trace = (
            select_answer(pipeline, ticket["question"], passages)
            if eligible
            else ([], [])
        )
        selection_ms = 1000 * (time.perf_counter() - start)
        row = dict(
            qid=key,
            answerable=bool(spans),
            selection_ms=selection_ms,
            baseline_ms=baseline["latency_ms"],
            trace=trace,
        )
        for name, claims in (("single", baseline["claims"]), ("bounded_multi", answer)):
            text = " ".join(c["text"] for c in claims)
            row[name] = dict(
                delivered=bool(claims),
                claim_count=len(claims),
                relevant_citation=any(
                    c["citation"] in ticket["relevant"] for c in claims
                ),
                token_f1=max((token_f1(text, span) for span in spans), default=0.0),
            )
        rows.append(row)
    systems = {}
    yes = [r for r in rows if r["answerable"]]
    no = [r for r in rows if not r["answerable"]]
    for name in ("single", "bounded_multi"):
        systems[name] = dict(
            answerable=len(yes),
            unanswerable=len(no),
            answerable_delivered=sum(r[name]["delivered"] for r in yes),
            unanswerable_abstained=sum(not r[name]["delivered"] for r in no),
            relevant_citations=sum(r[name]["relevant_citation"] for r in rows),
            answerable_mean_token_f1=sum(r[name]["token_f1"] for r in yes) / len(yes),
            multi_claim_deliveries=sum(r[name]["claim_count"] > 1 for r in rows),
        )
    report = dict(
        split="TechQA internal validation",
        systems=systems,
        rows=rows,
        added_selection_p95_ms=float(
            np.quantile([r["selection_ms"] for r in rows], 0.95)
        ),
        limitations="Reference overlap and query-term coverage are proxies. Technical correctness and completeness require independent review. Selection time is measured after the existing controller run.",
    )
    (ROOT / "reports/multi-candidate-validation.json").write_text(
        json.dumps(report, indent=2)
    )
    print(systems)
    print("Selection-only p95 ms", report["added_selection_p95_ms"])


if __name__ == "__main__":
    main()
