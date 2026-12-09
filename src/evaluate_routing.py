"""Replay archived generator outcomes with explicitly illustrative unit costs."""

import json

import joblib
import numpy as np
import pyarrow.parquet as pq

from resolveai import DATA, ROOT
from src.pipeline import predict
from src.prepare import digest
from src.training import features


def main():
    tickets = json.loads((ROOT / "data/prepared/tickets.json").read_text())
    pairs = {}
    for r in pq.read_table(
        DATA,
        columns=["question", "documents", "generation_model_name", "adherence_score"],
    ).to_pylist():
        q = " ".join(r["question"].split())
        t = tickets.get(digest(q.casefold()))
        if t and t["split"] == "test" and r["adherence_score"] is not None:
            pairs.setdefault((q, tuple(r["documents"])), {})[
                r["generation_model_name"]
            ] = r["adherence_score"]
    routers = {
        k: joblib.load(ROOT / f"artifacts/{k}.joblib")
        for k in ("archive_router", "question_router")
    }
    records = []
    for (q, docs), outcomes in pairs.items():
        if len(outcomes) != 2:
            continue
        x = features(q, docs)
        scores = {
            name: predict(model, x[:3] if name == "question_router" else x)
            for name, model in routers.items()
        }
        records.append(
            (
                outcomes["claude-3-haiku-20240307"],
                outcomes["gpt-3.5-turbo-0125"],
                scores,
            )
        )

    def summarize(actions):
        correct = delivered = cost = 0
        for action, (cheap, advanced, _) in zip(actions, records, strict=True):
            if action != "abstain":
                delivered += 1
                correct += cheap if action == "economical" else advanced
                cost += 1 if action == "economical" else 10
        return dict(
            coverage=delivered / len(actions),
            adherent_per_ticket=correct / len(actions),
            adherent_among_delivered=correct / delivered if delivered else None,
            illustrative_units_per_ticket=cost / len(actions),
        )

    strategies = {k: summarize([k] * len(records)) for k in ("economical", "advanced")}
    for name in routers:
        strategies[name] = summarize(
            [max(s[name], key=s[name].get) for _, _, s in records]
        )
    strategies["oracle"] = summarize(
        ["economical" if a else "advanced" if b else "abstain" for a, b, _ in records]
    )
    curve = []
    for threshold in np.linspace(0, 1, 21):
        curve.append(
            dict(
                threshold=threshold,
                **summarize(
                    [
                        "economical"
                        if s["archive_router"]["economical"] >= threshold
                        else "advanced"
                        for _, _, s in records
                    ]
                ),
            )
        )
    (ROOT / "reports/routing.json").write_text(
        json.dumps(
            dict(
                pairs=len(records),
                strategies=strategies,
                curve=curve,
                cost_assumption="One illustrative unit per economical response and ten per advanced response. No billing data.",
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
