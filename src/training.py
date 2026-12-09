"""Fit classifiers on grouped training tickets and select on validation macro F1."""

import json
import random
import re
import time

import joblib
import pyarrow.parquet as pq
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from xgboost import XGBClassifier

from resolveai import DATA, ROOT, tokens
from src.prepare import digest

FEATURES = [
    "question_words",
    "unique_terms",
    "technical_identifiers",
    "passage_count",
    "max_term_coverage",
    "mean_term_coverage",
    "evidence_words",
    "numeric_agreement",
]


def features(question, passages):
    terms = tokens(question)
    vocabulary = set(terms)
    coverage = [
        len(vocabulary.intersection(tokens(p))) / max(len(vocabulary), 1)
        for p in passages
    ]
    numbers = set(re.findall(r"\d+(?:\.\d+)*", question))
    found = set(re.findall(r"\d+(?:\.\d+)*", " ".join(passages)))
    return [
        len(terms),
        len(vocabulary),
        sum(any(c.isdigit() for c in t) for t in terms),
        len(passages),
        max(coverage, default=0),
        sum(coverage) / max(len(coverage), 1),
        sum(len(p.split()) for p in passages),
        len(numbers & found) / max(1, len(numbers)),
    ]


def fit(name, rows, qonly=False):
    width = 3 if qonly else len(FEATURES)
    train = [r for r in rows if r[0] == "train"]
    val = [r for r in rows if r[0] == "validation"]
    encoder = LabelEncoder().fit([r[2] for r in train])

    def xy(records):
        return [r[1][:width] for r in records], encoder.transform(
            [r[2] for r in records]
        )

    x, y = xy(train)
    vx, vy = xy(val)
    candidates = {
        "logistic": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced")
        ),
        "xgboost": XGBClassifier(
            n_estimators=50, max_depth=2, n_jobs=2, random_state=42
        ),
    }
    scores = {}
    for kind, model in candidates.items():
        started = time.perf_counter()
        model.fit(x, y)
        duration = time.perf_counter() - started
        pred = model.predict(vx)
        scores[kind] = dict(
            fit_seconds=duration,
            macro_f1=float(f1_score(vy, pred, average="macro", zero_division=0)),
            confusion=confusion_matrix(
                vy, pred, labels=range(len(encoder.classes_))
            ).tolist(),
        )
    winner = max(scores, key=lambda kind: scores[kind]["macro_f1"])
    joblib.dump((candidates[winner], encoder), ROOT / f"artifacts/{name}.joblib")
    return dict(
        training_examples=len(train),
        validation_examples=len(val),
        features=FEATURES[:width],
        classes=encoder.classes_.tolist(),
        selected=winner,
        candidates=scores,
    )


def main():
    folder = ROOT / "data/prepared"
    tickets = json.loads((folder / "tickets.json").read_text())
    passages = json.loads((folder / "passages.json").read_text())
    rng = random.Random(42)
    evidence = []
    ownership = {doc: t["split"] for t in tickets.values() for doc in t["documents"]}
    for t in tickets.values():
        if t["split"] == "test":
            continue
        positives = t["relevant"]
        if not positives:
            continue
        others = [
            p
            for p in passages
            if ownership[p.split(":")[0]] == t["split"]
            and p.split(":")[0] not in t["documents"]
        ]
        size = min(3, len(positives))
        examples = [
            ("sufficient", rng.sample(positives, size)),
            ("irrelevant", rng.sample(others, size)),
        ]
        if size > 1:
            examples.append(
                ("incomplete", rng.sample(positives, 1) + rng.sample(others, size - 1))
            )
        for label, ids in examples:
            evidence.append(
                (t["split"], features(t["question"], [passages[p] for p in ids]), label)
            )
    archive = pq.read_table(
        DATA,
        columns=["question", "documents", "generation_model_name", "adherence_score"],
    ).to_pylist()
    pairs = {}
    for row in archive:
        q = " ".join(row["question"].split())
        ticket = tickets.get(digest(q.casefold()))
        if not ticket or ticket["split"] == "test" or row["adherence_score"] is None:
            continue
        context = tuple(row["documents"])
        pairs.setdefault((q, context), {})[row["generation_model_name"]] = row[
            "adherence_score"
        ]
    router = []
    pair_manifest = []
    for (q, docs), outcomes in pairs.items():
        if len(outcomes) != 2:
            continue
        label = (
            "economical"
            if outcomes["claude-3-haiku-20240307"]
            else "advanced"
            if outcomes["gpt-3.5-turbo-0125"]
            else "abstain"
        )
        pair_manifest.append(
            dict(
                qid=digest(q.casefold()),
                documents=[digest(" ".join(d.split())) for d in docs],
                split=tickets[digest(q.casefold())]["split"],
                outcomes=outcomes,
                label=label,
            )
        )
        router.append(
            (tickets[digest(q.casefold())]["split"], features(q, docs), label)
        )
    (ROOT / "artifacts/archive_pairs.json").write_text(
        json.dumps(pair_manifest, indent=2)
    )
    report = {
        "evidence": fit("evidence", evidence),
        "archive_router": fit("archive_router", router),
        "question_router": fit("question_router", router, True),
        "limitations": [
            "Evidence classes are synthetic relevance proxies.",
            "Archive routing outcomes indicate annotated adherence, not correctness.",
            "These two archive generators differ from deployed Gemini models.",
        ],
    }
    (ROOT / "reports/training.json").write_text(json.dumps(report, indent=2))
    print(
        json.dumps({k: v["selected"] for k, v in report.items() if isinstance(v, dict)})
    )


if __name__ == "__main__":
    main()
