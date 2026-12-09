"""Evaluate span-overlap hallucination detection on a deterministic QA sample."""

import json
import re

import torch
from sklearn.metrics import classification_report, confusion_matrix

from resolveai import ROOT, tokens
from scripts.ragtruth import fetch
from src.retrieval import NeuralModel


def main():
    torch.set_num_threads(3)
    folder = fetch()

    def records(name):
        with (folder / f"{name}.jsonl").open(encoding="utf8") as f:
            yield from (json.loads(line) for line in f)

    sources = {
        r["source_id"]: r for r in records("source_info") if r["task_type"] == "QA"
    }
    used = set()
    examples = []
    strata = {False: 0, True: 0}
    import random

    responses = list(records("response"))
    random.Random(42).shuffle(responses)
    for r in responses:
        sid = r["source_id"]
        if (
            r["split"] != "test"
            or sid in used
            or sid not in sources
            or r["quality"] != "good"
        ):
            continue
        stratum = bool(r["labels"])
        if strata[stratum] >= 25:
            continue
        strata[stratum] += 1
        used.add(sid)
        passages = sources[sid]["source_info"]["passages"].split("\n\n")
        for m in re.finditer(r"[^.!?]+(?:[.!?]+|$)", r["response"]):
            text = m.group().strip()
            if len(text.split()) < 5:
                continue
            unsupported = any(
                span["start"] < m.end() and span["end"] > m.start()
                for span in r["labels"]
            )
            words = set(tokens(text))
            premise = max(passages, key=lambda p: len(words.intersection(tokens(p))))
            examples.append((premise, text, unsupported))
        if len(used) >= 50:
            break
    verifier = NeuralModel("verifier")
    logits = verifier.predict([e[0] for e in examples], [e[1] for e in examples])
    prob = torch.tensor(logits).softmax(-1).numpy()
    pred = prob[:, verifier.model.config.label2id["entailment"]] < 0.75
    truth = [e[2] for e in examples]
    report = dict(
        source_revision=folder.name,
        source_questions=len(used),
        sentences=len(truth),
        protocol="One response per source, seed 42, 25 labeled and 25 unlabeled responses from distinct good QA test sources. Highest lexical-overlap passage per sentence.",
        confusion=confusion_matrix(truth, pred, labels=[False, True]).tolist(),
        classification=classification_report(
            truth, pred, output_dict=True, zero_division=0
        ),
    )
    (ROOT / "reports/ragtruth.json").write_text(json.dumps(report, indent=2))
    print(report["confusion"])


if __name__ == "__main__":
    main()
