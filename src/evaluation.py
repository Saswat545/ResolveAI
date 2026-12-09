"""Paired retrieval comparison with grouped-bootstrap intervals on the frozen internal test."""

import json
import random

import numpy as np

from resolveai import ROOT
from src.retrieval import Retrieval, read


def main():
    index = Retrieval()
    tickets = read("tickets")
    records = []
    for qid, t in tickets.items():
        if t["split"] != "test" or not t["relevant"]:
            continue
        targets = set(t["relevant"])
        row = dict(qid=qid, group=t["group"], systems={})
        for mode in ("bm25", "dense", "hybrid", "rerank"):
            keys = [k for k, _ in index.search(t["question"], mode)]
            ranks = [i for i, k in enumerate(keys, 1) if k in targets]
            row["systems"][mode] = [
                len(ranks) / len(targets),
                1 / ranks[0] if ranks else 0,
            ]
        records.append(row)
    rng = random.Random(42)
    groups = sorted({r["group"] for r in records})
    scores = {}
    for mode in records[0]["systems"]:
        means = np.mean([r["systems"][mode] for r in records], axis=0)
        draws = []
        for _ in range(1000):
            sample = [
                r
                for g in rng.choices(groups, k=len(groups))
                for r in records
                if r["group"] == g
            ]
            draws.append(
                np.mean(
                    [r["systems"][mode][0] - r["systems"]["bm25"][0] for r in sample]
                )
            )
        scores[mode] = dict(
            recall_at_5=means[0],
            mrr_at_5=means[1],
            recall_change_vs_bm25_ci95=np.quantile(draws, [0.025, 0.975]).tolist(),
        )
    (ROOT / "reports/retrieval.json").write_text(
        json.dumps(
            dict(questions=len(records), scores=scores, records=records), indent=2
        )
    )
    print(scores)


if __name__ == "__main__":
    main()
