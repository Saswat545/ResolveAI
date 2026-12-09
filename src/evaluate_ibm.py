"""Crosswalk archived examples by original IBM question ID and evaluate human answer spans."""

import json
from collections import Counter

import pyarrow.parquet as pq

from resolveai import DATA, ROOT, tokens
from src.pipeline import Pipeline
from src.prepare import digest
from src.retrieval import read


def token_f1(predicted, reference):
    left, right = Counter(tokens(predicted)), Counter(tokens(reference))
    common = sum((left & right).values())
    return 2 * common / (left.total() + right.total()) if common else 0.0


def main():
    ibm = ROOT / "data/ibm"
    original = {}
    counts = {}
    for name in ("training", "dev"):
        rows = json.loads((ibm / f"{name}_Q_A.json").read_text(encoding="utf8"))
        counts[name] = dict(
            rows=len(rows), answerable=sum(r["ANSWERABLE"] == "Y" for r in rows)
        )
        original.update({r["QUESTION_ID"]: r for r in rows})
    tickets = read("tickets")
    linked = {}
    for row in pq.read_table(DATA, columns=["id", "question"]).to_pylist():
        qid = digest(" ".join(row["question"].split()).casefold())
        native = row["id"].removeprefix("techqa_")
        if qid in tickets and native in original:
            linked.setdefault(qid, set()).add(native)
    pipe = Pipeline()
    scores = []
    for qid, ids in linked.items():
        ticket = tickets[qid]
        if ticket["split"] != "test":
            continue
        response = pipe.run(ticket["question"])
        delivered = response["status"] == "answered"
        answer = " ".join(c["text"] for c in response["claims"])
        references = [
            original[i]["ANSWER"] for i in ids if original[i]["ANSWERABLE"] == "Y"
        ]
        score = max((token_f1(answer, ref) for ref in references), default=0.0)
        scores.append(
            dict(
                qid=qid,
                original_ids=sorted(ids),
                answerable=bool(references),
                delivered=delivered,
                token_f1=score,
            )
        )
    answerable = [r for r in scores if r["answerable"]]
    report = dict(
        ibm_splits=counts,
        profile_questions_linked=len(linked),
        internal_test=len(scores),
        answerable=len(answerable),
        delivered=sum(r["delivered"] for r in scores),
        answerable_mean_token_f1=sum(r["token_f1"] for r in answerable)
        / max(len(answerable), 1),
        unanswerable_correct_abstentions=sum(
            not r["answerable"] and not r["delivered"] for r in scores
        ),
        rows=scores,
    )
    (ROOT / "reports/ibm_gold.json").write_text(json.dumps(report, indent=2))
    print({k: v for k, v in report.items() if k != "rows"})


if __name__ == "__main__":
    main()
