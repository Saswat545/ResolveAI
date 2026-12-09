"""Select an entailment cutoff using validation-only in-domain annotated claims."""

import json

import numpy as np
import pyarrow.parquet as pq
import torch
from sklearn.metrics import f1_score

from resolveai import DATA, ROOT, tokens
from src.prepare import digest
from src.retrieval import NeuralModel, read


def main():
    torch.set_num_threads(3)
    tickets = read("tickets")
    pairs = {}
    cols = [
        "question",
        "documents_sentences",
        "response_sentences",
        "sentence_support_information",
        "unsupported_response_sentence_keys",
    ]
    for row in pq.read_table(DATA, columns=cols).to_pylist():
        ticket = tickets.get(digest(" ".join(row["question"].split()).casefold()))
        if not ticket or ticket["split"] != "validation":
            continue
        source = {k: s for doc in row["documents_sentences"] for k, s in doc}
        response = dict(row["response_sentences"])
        unsupported = set(row["unsupported_response_sentence_keys"] or [])
        for info in row["sentence_support_information"] or []:
            key = info["response_sentence_key"]
            if key not in response or not source:
                continue
            claim = response[key]
            references = [
                source[k] for k in info["supporting_sentence_keys"] or [] if k in source
            ]
            if not references:
                words = set(tokens(claim))
                references = [
                    max(
                        source.values(),
                        key=lambda s: len(words.intersection(tokens(s))),
                    )
                ]
            pairs[(" ".join(references), claim)] = key not in unsupported
    verifier = NeuralModel("verifier")
    logits = verifier.predict([p for p, c in pairs], [c for p, c in pairs])
    prob = torch.tensor(logits).softmax(-1).numpy()
    entail = verifier.model.config.label2id["entailment"]
    scores = []
    for threshold in np.arange(0.50, 0.96, 0.05):
        pred = (prob.argmax(1) == entail) & (prob[:, entail] >= threshold)
        scores.append(
            (
                float(f1_score(list(pairs.values()), pred, average="macro")),
                round(float(threshold), 2),
            )
        )
    f1, cutoff = max(scores)
    report = dict(
        threshold=cutoff,
        macro_f1=f1,
        examples=len(pairs),
        supported=sum(pairs.values()),
        split="validation",
        protocol="Annotated support sentences; lexical fallback when no supporting sentence is annotated.",
        scores=scores,
    )
    (ROOT / "artifacts/calibration.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    main()
