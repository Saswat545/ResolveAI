"""Compare two CPU NLI models with identical BM25-selected premises."""

import json

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from resolveai import BM25, ROOT
from scripts.ragtruth import fetch
from src.evaluate_verifier_ranking import THRESHOLDS, metrics, sample
from src.retrieval import NeuralModel


def main():
    torch.set_num_threads(2)
    folder = fetch()
    examples = sample(folder)
    truth = np.array([e[-1] for e in examples])
    calibration = np.array([e[1] == "calibration" for e in examples])
    docs = []
    for _, _, _, _, claim, passages, _ in examples:
        ranked = BM25(dict(enumerate(passages))).search(claim, k=1)
        docs.append(passages[ranked[0][0]] if ranked else passages[0])
    claims = [e[4] for e in examples]
    manifest = json.loads((ROOT / "artifacts/models.json").read_text())
    models = {}
    for role in ("verifier", "verifier_minilm"):
        model = NeuralModel(role)
        scores = (
            torch.tensor(model.predict(docs, claims))
            .softmax(-1)
            .numpy()[:, model.model.config.label2id["entailment"]]
        )
        del model
        sweep = [
            metrics(truth[calibration], scores[calibration], t) for t in THRESHOLDS
        ]
        eligible = [row for row in sweep if row["recall"] >= 0.85]
        choice = (
            min(eligible, key=lambda r: (r["false_positive_rate"], -r["f1"]))
            if eligible
            else max(sweep, key=lambda r: r["recall"])
        )
        y, score = truth[~calibration], scores[~calibration]
        models[role] = dict(
            revision=manifest[role]["revision"],
            calibration=choice,
            comparison=metrics(y, score, choice["threshold"]),
            auroc=roc_auc_score(y, 1 - score),
            auprc=average_precision_score(y, 1 - score),
        )
    (ROOT / "reports/verifier-models.json").write_text(
        json.dumps(
            dict(
                dataset_revision=folder.name,
                seed=57,
                selection="BM25 top one",
                models=models,
            ),
            indent=2,
        )
    )
    print({role: r["comparison"] for role, r in models.items()})


if __name__ == "__main__":
    main()
