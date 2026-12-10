"""Measure a separate question-to-answer relevance gate on TechQA validation."""

import json
import os

import pyarrow.parquet as pq

from resolveai import DATA, ROOT
from src.evaluate_ibm import token_f1
from src.pipeline import Pipeline, extract
from src.prepare import digest
from src.retrieval import read

# An MS MARCO logit of zero is the predeclared relevance cutoff.
RELEVANCE_CUTOFF = 0.0


def main():
    if os.environ.get("RESOLVEAI_PROVIDER") == "gemini":
        raise RuntimeError("This experiment requires the local extractive provider")
    tickets = read("tickets")
    source = ROOT / "data/ibm/training_Q_A.json"
    original = {
        r["QUESTION_ID"]: r for r in json.loads(source.read_text(encoding="utf8"))
    }
    refs = {}
    for row in pq.read_table(DATA, columns=["id", "question"]).to_pylist():
        qid = digest(" ".join(row["question"].split()).casefold())
        if qid in tickets and tickets[qid]["split"] == "validation":
            native = original.get(row["id"].removeprefix("techqa_"))
            if native:
                ref = refs.setdefault(qid, set())
                if native["ANSWERABLE"] == "Y":
                    ref.add(native["ANSWER"])
    pipeline = Pipeline()
    rows = []
    for qid, references in refs.items():
        question = tickets[qid]["question"]
        result = pipeline.run(question)
        passages = {p["id"]: p["text"] for p in result["passages"]}
        baseline = result["claims"]
        options = [
            candidate
            for key, text in passages.items()
            for candidate in extract(question, {key: text})
        ]
        candidate_scores = (
            pipeline.retrieval.reranker.predict(
                [question] * len(options), [r["text"] for r in options]
            ).ravel()
            if options
            else []
        )
        attempts = []
        gated = []
        # Evaluate alternative candidates only when the existing evidence stage accepted the bundle.
        if any(step["stage"] == "routing" for step in result["trace"]):
            ranked = sorted(zip(candidate_scores, options), key=lambda pair: -pair[0])
            for score, candidate in ranked:
                if score < RELEVANCE_CUTOFF:
                    break
                checked = pipeline.check([candidate], passages)
                accepted = bool(checked) and all(c["supported"] for c in checked)
                attempts.append(
                    dict(
                        relevance=float(score),
                        citation=candidate["citation"],
                        entailed=accepted,
                    )
                )
                if accepted:
                    gated = checked
                    break
        row = dict(qid=qid, answerable=bool(references), attempts=attempts)
        for name, claims in (("baseline", baseline), ("relevance_then_nli", gated)):
            text = " ".join(c["text"] for c in claims)
            row[name] = dict(
                delivered=bool(claims),
                token_f1=max((token_f1(text, ref) for ref in references), default=0.0),
            )
        rows.append(row)
    report = dict(
        split="TechQA internal validation",
        cutoff=RELEVANCE_CUTOFF,
        rows=rows,
        systems={},
    )
    for name in ("baseline", "relevance_then_nli"):
        answerable = [r for r in rows if r["answerable"]]
        unanswerable = [r for r in rows if not r["answerable"]]
        report["systems"][name] = dict(
            answerable=len(answerable),
            unanswerable=len(unanswerable),
            answerable_delivered=sum(r[name]["delivered"] for r in answerable),
            unanswerable_abstained=sum(not r[name]["delivered"] for r in unanswerable),
            answerable_mean_token_f1=sum(r[name]["token_f1"] for r in answerable)
            / len(answerable),
        )
    (ROOT / "reports/answer-relevance-validation.json").write_text(
        json.dumps(report, indent=2)
    )
    print(report["systems"])


if __name__ == "__main__":
    main()
