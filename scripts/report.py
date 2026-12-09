import json
import os

import matplotlib

matplotlib.use("Agg")
import joblib
import matplotlib.pyplot as plt

from resolveai import ROOT


def main():
    folder = ROOT / "reports"
    training = json.loads((folder / "training.json").read_text())
    routing = json.loads((folder / "routing.json").read_text())
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
    evidence = training["evidence"]
    matrix = evidence["candidates"][evidence["selected"]]["confusion"]
    axes[0].imshow(matrix, cmap="Blues")
    for i, row in enumerate(matrix):
        for j, n in enumerate(row):
            axes[0].text(j, i, n, ha="center", va="center")
    axes[0].set(
        xticks=range(3),
        xticklabels=evidence["classes"],
        yticks=range(3),
        yticklabels=evidence["classes"],
        xlabel="Predicted",
        ylabel="Constructed label",
        title="Evidence validation",
    )
    model, _ = joblib.load(ROOT / "artifacts/evidence.joblib")
    axes[1].barh(evidence["features"], model.feature_importances_)
    axes[1].set(title="Evidence classifier", xlabel="XGBoost feature importance")
    curve = routing["curve"]
    axes[2].plot(
        [r["illustrative_units_per_ticket"] for r in curve],
        [r["adherent_per_ticket"] for r in curve],
        ".-",
    )
    axes[2].set(
        title="Archived model replay",
        xlabel="Illustrative cost units per ticket",
        ylabel="Adherent responses per ticket",
    )
    fig.savefig(folder / "experiments.png", dpi=165)
    import mlflow

    os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
    mlflow.set_tracking_uri((ROOT / "data/mlruns").as_uri())
    mlflow.set_experiment("ResolveAI")
    with mlflow.start_run(run_name="techqa-cpu-profile"):
        mlflow.log_params(
            dict(
                seed=42,
                questions=180,
                chunk_words=300,
                stride=240,
                rrf_k=60,
                source_revision=json.loads(
                    (ROOT / "artifacts/splits.json").read_text()
                )["source_revision"],
            )
        )
        for name in ("evidence", "archive_router", "question_router"):
            for family, result in training[name]["candidates"].items():
                mlflow.log_metric(
                    name + "_" + family + "_validation_f1", result["macro_f1"]
                )
        mlflow.log_artifacts(str(ROOT / "artifacts"), artifact_path="artifacts")
        mlflow.log_artifacts(str(folder), artifact_path="reports")


if __name__ == "__main__":
    main()
