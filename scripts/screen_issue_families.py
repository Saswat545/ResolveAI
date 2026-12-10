"""Screen reserved tickets for similar query families without scoring answers."""

import json

import pyarrow.parquet as pq
import torch

from resolveai import DATA, ROOT
from scripts.freeze_expansion import normalize, shingles
from src.prepare import digest
from src.retrieval import NeuralModel


def main():
    torch.set_num_threads(2)
    manifest = json.loads((ROOT / "artifacts/frozen-expansion.json").read_text())
    rev = json.loads((ROOT / "artifacts/models.json").read_text())["encoder"][
        "revision"
    ]

    def questions(path):
        return sorted(
            {
                normalize(q)
                for q in pq.read_table(path, columns=["question"])[
                    "question"
                ].to_pylist()
            }
        )

    training = questions(DATA)
    reserved = set(manifest["ids"])
    candidates = [
        q
        for q in questions(ROOT / "data/expansion/validation.parquet")
        if digest(q) in reserved
    ]
    if len(candidates) != len(reserved):
        raise ValueError("Reserved question manifest does not match the dataset")
    encoder = NeuralModel("encoder")
    vectors = encoder.predict(training + candidates)
    flags = []
    for index, question in enumerate(candidates, len(training)):
        similarities = vectors[:index] @ vectors[index]
        match = int(similarities.argmax())
        prior = (training + candidates)[match]
        grams = shingles(question)
        lexical = len(grams & shingles(prior)) / len(grams | shingles(prior))
        flags.append(
            dict(
                id=digest(question),
                neighbor=digest(prior),
                cosine=float(similarities[match]),
                lexical_jaccard=lexical,
                needs_review=bool(similarities[match] >= 0.82),
            )
        )
    result = dict(
        encoder_revision=rev,
        source_revision=manifest["revision"],
        threshold=0.82,
        flagged=sum(r["needs_review"] for r in flags),
        screened=len(flags),
        rows=flags,
    )
    (ROOT / "reports/semantic-leakage-screen.json").write_text(
        json.dumps(result, indent=2)
    )
    print(result["flagged"], "of", len(flags), "flagged for issue-family review")


if __name__ == "__main__":
    main()
