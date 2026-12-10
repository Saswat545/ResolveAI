"""Compare verifier premise selection on development sources only."""

import json
import random
import re

import numpy as np
import torch
from sklearn.metrics import confusion_matrix

from resolveai import ROOT, tokens
from scripts.ragtruth import fetch
from src.retrieval import NeuralModel


def main():
    torch.set_num_threads(3)
    folder = fetch()

    def records(name):
        with (folder / f"{name}.jsonl").open(encoding="utf8") as stream:
            return [json.loads(line) for line in stream]

    sources = {
        x["source_id"]: x["source_info"]["passages"]
        for x in records("source_info")
        if x["task_type"] == "QA"
    }
    rows = records("response")
    random.Random(57).shuffle(rows)
    used = set()
    counts = {True: 0, False: 0}
    premises, claims, truth = [], [], []
    for row in rows:
        sid = row["source_id"]
        stratum = bool(row["labels"])
        if (
            row["split"] != "train"
            or sid in used
            or sid not in sources
            or row["quality"] != "good"
            or counts[stratum] >= 15
        ):
            continue
        docs = [s for s in sources[sid].split("\n\n") if s.strip()]
        if not docs:
            continue
        counts[stratum] += 1
        used.add(sid)
        for match in re.finditer(r"[^.!?]+(?:[.!?]+|$)", row["response"]):
            claim = match.group().strip()
            if len(claim.split()) < 5:
                continue
            words = set(tokens(claim))
            ranked = sorted(
                docs, key=lambda p: len(words.intersection(tokens(p))), reverse=True
            )
            premises.extend((ranked[0], ranked[min(1, len(ranked) - 1)]))
            claims.extend((claim, claim))
            truth.append(
                any(
                    span["start"] < match.end() and span["end"] > match.start()
                    for span in row["labels"]
                )
            )
        if len(used) == 30:
            break
    model = NeuralModel("verifier")
    probs = (
        torch.tensor(model.predict(premises, claims))
        .softmax(-1)
        .numpy()[:, model.model.config.label2id["entailment"]]
        .reshape(-1, 2)
    )
    results = {}
    for name, scores in [
        ("first", probs[:, 0]),
        ("best_of_two", np.max(probs, axis=1)),
    ]:
        tn, fp, fn, tp = (
            confusion_matrix(truth, scores < 0.75, labels=[False, True])
            .ravel()
            .tolist()
        )
        results[name] = dict(
            tn=tn,
            fp=fp,
            fn=fn,
            tp=tp,
            false_positive_rate=fp / (fp + tn),
            recall=tp / (tp + fn),
        )
    report = dict(
        split="upstream train",
        seed=57,
        source_count=len(used),
        claims=len(truth),
        threshold=0.75,
        results=results,
    )
    (ROOT / "reports/verifier-development.json").write_text(
        json.dumps(report, indent=2)
    )
    print(report)


if __name__ == "__main__":
    main()
