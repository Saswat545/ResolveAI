"""Render precision-recall curves from the verifier comparison report."""

import json

import matplotlib.pyplot as plt

from resolveai import ROOT


def main():
    reports = ROOT / "reports"
    comparison = json.loads((reports / "verifier-ranking.json").read_text())
    figure, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    for name in (
        "overlap_top1",
        "bm25_top1",
        "dense_top1",
        "cross_encoder_top1",
        "relevance_plus_nli_top1",
        "cross_encoder_top5",
    ):
        row = comparison["comparisons"][name]
        curve = row["curve"]
        ax.step(
            curve["recall"],
            curve["precision"],
            where="post",
            label=f"{name.replace('_', ' ')} ({row['auprc']:.3f} AP)",
        )
    fold = comparison["folds"]["comparison"]
    ax.axhline(
        fold["annotated_claims"] / fold["claims"],
        color="gray",
        ls=":",
        label="Annotated-span prevalence",
    )
    ax.set(
        xlabel="Hallucination recall",
        ylabel="Hallucination precision",
        xlim=(0, 1.01),
        ylim=(0, 1.01),
        title="Verifier precision and recall on the RAGTruth comparison fold",
    )
    ax.legend(fontsize=8)
    figure.savefig(reports / "verifier-precision-recall.png", dpi=160)


if __name__ == "__main__":
    main()
