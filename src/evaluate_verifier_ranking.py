"""Source-disjoint development evaluation of passage ranking and NLI thresholds."""

import json
import random
import re

import numpy as np
import torch
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
)

from resolveai import BM25, ROOT, tokens
from scripts.ragtruth import fetch
from src.retrieval import NeuralModel

DEPTHS = (1, 2, 3, 5)
THRESHOLDS = np.linspace(0.05, 0.99, 95)


def sample(folder):
    def read(name):
        with (folder / f"{name}.jsonl").open(encoding="utf8") as stream:
            return [json.loads(line) for line in stream]

    sources = {
        row["source_id"]: row["source_info"]
        for row in read("source_info")
        if row["task_type"] == "QA"
    }
    rows = read("response")
    reserved = {row["source_id"] for row in rows if row["split"] != "train"}
    random.Random(57).shuffle(rows)
    counts = {False: 0, True: 0}
    used = set()
    examples = []
    for row in rows:
        sid = row["source_id"]
        stratum = bool(row["labels"])
        if (
            sid in reserved
            or sid in used
            or sid not in sources
            or row["quality"] != "good"
            or counts[stratum] >= 60
        ):
            continue
        docs = list(
            dict.fromkeys(
                p.strip() for p in sources[sid]["passages"].split("\n\n") if p.strip()
            )
        )
        if not docs:
            continue
        counts[stratum] += 1
        used.add(sid)
        fold = "calibration" if counts[stratum] <= 30 else "comparison"
        for match in re.finditer(r"[^.!?]+(?:[.!?]+|$)", row["response"]):
            claim = match.group().strip()
            if len(claim.split()) >= 5:
                label = any(
                    span["start"] < match.end() and span["end"] > match.start()
                    for span in row["labels"]
                )
                examples.append(
                    (sid, fold, row["id"], sources[sid]["question"], claim, docs, label)
                )
        if len(used) == 120:
            break
    return examples


def metrics(truth, scores, threshold):
    pred = scores < threshold
    tp = int(np.sum(truth & pred))
    fp = int(np.sum(~truth & pred))
    fn = int(np.sum(truth & ~pred))
    tn = int(np.sum(~truth & ~pred))
    return dict(
        threshold=float(threshold),
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        recall=tp / max(tp + fn, 1),
        false_positive_rate=fp / max(fp + tn, 1),
        precision=tp / max(tp + fp, 1),
        f1=2 * tp / max(2 * tp + fp + fn, 1),
        claim_acceptance=(tn + fn) / len(truth),
    )


def evaluate(examples):
    encoder, reranker = NeuralModel("encoder"), NeuralModel("reranker")
    verifier = NeuralModel("verifier")
    questions, claims, docs = [], [], []
    offsets = [0]
    for _, _, _, question, claim, passages, _ in examples:
        questions.extend([question] * len(passages))
        claims.extend([claim] * len(passages))
        docs.extend(passages)
        offsets.append(len(docs))
    unique_docs = list(dict.fromkeys(docs))
    vectors = dict(zip(unique_docs, encoder.predict(unique_docs), strict=True))
    claim_vectors = encoder.predict(
        [
            "Represent this sentence for searching relevant passages: " + e[4]
            for e in examples
        ]
    )
    passage_relevance = reranker.predict(claims, docs).ravel()
    question_relevance = reranker.predict(questions, docs).ravel()
    probabilities = torch.tensor(verifier.predict(docs, claims)).softmax(-1).numpy()
    entails = probabilities[:, verifier.model.config.label2id["entailment"]]
    scores = {}
    for i, (_, _, _, _, claim, passages, _) in enumerate(examples):
        start, end = offsets[i : i + 2]
        words = set(tokens(claim))
        lexical = [len(words.intersection(tokens(p))) for p in passages]
        bm25 = dict(BM25(dict(enumerate(passages))).search(claim, k=len(passages)))
        rankings = dict(
            overlap=lexical,
            bm25=[bm25.get(j, 0) for j in range(len(passages))],
            dense=[vectors[p] @ claim_vectors[i] for p in passages],
            cross_encoder=passage_relevance[start:end],
            relevance_plus_nli=0.5
            * (
                1 / (1 + np.exp(-np.clip(question_relevance[start:end], -30, 30)))
                + entails[start:end]
            ),
        )
        for name, ranking in rankings.items():
            ordered = np.argsort(-np.asarray(ranking), kind="stable")
            for depth in DEPTHS:
                score = entails[start:end][ordered[:depth]].max()
                scores.setdefault(f"{name}_top{depth}", []).append(float(score))
    return scores


def main():
    torch.set_num_threads(3)
    folder = fetch()
    examples = sample(folder)
    print(
        "Sampled",
        len(examples),
        "claims across",
        len({e[0] for e in examples}),
        "sources",
        flush=True,
    )
    scores = evaluate(examples)
    truth = np.asarray([e[-1] for e in examples])
    calibration = np.asarray([e[1] == "calibration" for e in examples])
    comparison = ~calibration
    comparisons = {}
    for name, values in scores.items():
        values = np.asarray(values)
        sweep = [
            metrics(truth[calibration], values[calibration], t) for t in THRESHOLDS
        ]
        eligible = [row for row in sweep if row["recall"] >= 0.85]
        selected = (
            min(eligible, key=lambda row: (row["false_positive_rate"], -row["f1"]))
            if eligible
            else max(sweep, key=lambda row: row["recall"])
        )
        y, confidence = truth[comparison], 1 - values[comparison]
        precision, recall, _ = precision_recall_curve(y, confidence)
        comparisons[name] = dict(
            calibration=selected,
            comparison=metrics(y, values[comparison], selected["threshold"]),
            reference_cutoff=metrics(y, values[comparison], 0.75),
            auroc=roc_auc_score(y, confidence),
            auprc=average_precision_score(y, confidence),
            curve=dict(precision=precision.tolist(), recall=recall.tolist()),
        )
    result = dict(
        dataset_revision=folder.name,
        seed=57,
        threshold_rule="Minimize calibration FPR at recall >= 0.85, then maximize F1. Fall back to maximum recall if infeasible.",
        models={
            k: v
            for k, v in json.loads((ROOT / "artifacts/models.json").read_text()).items()
            if k in {"encoder", "reranker", "verifier"}
        },
        folds={
            fold: dict(
                sources=len({e[0] for e in examples if e[1] == fold}),
                claims=sum(e[1] == fold for e in examples),
                annotated_claims=sum(e[1] == fold and e[-1] for e in examples),
            )
            for fold in ("calibration", "comparison")
        },
        comparisons=comparisons,
    )
    path = ROOT / "reports/verifier-ranking.json"
    path.write_text(json.dumps(result, indent=2))
    print(path)


if __name__ == "__main__":
    main()
