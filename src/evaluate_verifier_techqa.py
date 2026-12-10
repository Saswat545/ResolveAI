"""Check out-of-domain MiniLM calibration on local TechQA validation tickets."""

import json
import os

import pyarrow.parquet as pq

from resolveai import DATA, ROOT
from src.evaluate_ibm import token_f1
from src.pipeline import Pipeline
from src.prepare import digest
from src.retrieval import NeuralModel, read


def main():
    if os.environ.get("RESOLVEAI_PROVIDER") == "gemini":
        raise RuntimeError("This experiment requires the local extractive provider")
    folder = ROOT / "reports"
    prior = json.loads((folder / "answer-relevance-validation.json").read_text())
    benchmark = json.loads((folder / "verifier-models.json").read_text())
    choice = benchmark["models"]["verifier_minilm"]
    originals = json.loads(
        (ROOT / "data/ibm/training_Q_A.json").read_text(encoding="utf8")
    )
    answers = {
        r["QUESTION_ID"]: r["ANSWER"] for r in originals if r["ANSWERABLE"] == "Y"
    }
    tickets = read("tickets")
    refs = {}
    for row in pq.read_table(DATA, columns=["id", "question"]).to_pylist():
        answer = answers.get(row["id"].removeprefix("techqa_"))
        if answer:
            key = digest(" ".join(row["question"].split()).casefold())
            refs.setdefault(key, set()).add(answer)
    candidate = Pipeline()
    candidate.verifier = NeuralModel("verifier_minilm")
    candidate.threshold = choice["calibration"]["threshold"]
    rows = []
    for row in prior["rows"]:
        key = row["qid"]
        result = candidate.run(tickets[key]["question"])
        text = " ".join(c["text"] for c in result["claims"])
        rows.append(
            dict(
                qid=key,
                answerable=row["answerable"],
                delivered=bool(result["claims"]),
                token_f1=max(
                    (token_f1(text, r) for r in refs.get(key, ())), default=0.0
                ),
            )
        )
    yes = [r for r in rows if r["answerable"]]
    no = [r for r in rows if not r["answerable"]]
    report = dict(
        split=prior["split"],
        revision=choice["revision"],
        threshold=candidate.threshold,
        protocol="RAGTruth calibration cutoff plus entailment argmax as required by the runtime check",
        baseline=prior["systems"]["baseline"],
        candidate=dict(
            answerable=len(yes),
            unanswerable=len(no),
            answerable_delivered=sum(r["delivered"] for r in yes),
            unanswerable_abstained=sum(not r["delivered"] for r in no),
            answerable_mean_token_f1=sum(r["token_f1"] for r in yes) / len(yes),
        ),
        rows=rows,
    )
    (folder / "verifier-techqa-validation.json").write_text(
        json.dumps(report, indent=2)
    )
    print(report["candidate"])


if __name__ == "__main__":
    main()
