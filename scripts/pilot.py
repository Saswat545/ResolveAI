"""Collect paired, budgeted generations and train a router from blinded reviewer judgments."""

import argparse
import csv
import hashlib
import json
import os

from resolveai import ROOT
from src.pipeline import gemini
from src.retrieval import Retrieval, read
from src.training import features, fit

FOLDER = ROOT / "data/pilot"


def identities():
    return {
        tier: os.environ[f"GEMINI_{tier.upper()}_MODEL"]
        for tier in ("economical", "advanced")
    }


def collect(split, limit):
    FOLDER.mkdir(exist_ok=True)
    index = Retrieval()
    models = identities()
    if len(set(models.values())) != 2:
        raise ValueError("Choose two distinct model tiers")
    blind = []
    for qid, t in [(q, t) for q, t in read("tickets").items() if t["split"] == split][
        :limit
    ]:
        passages = {
            key: index.passages[key] for key, _ in index.search(t["question"], k=3)
        }
        for tier, model in models.items():
            stamp = json.dumps([qid, passages, model, "prompt-v1"], sort_keys=True)
            key = hashlib.sha256(stamp.encode()).hexdigest()
            path = FOLDER / f"{key}.json"
            if path.exists():
                record = json.loads(path.read_text())
            else:
                claims, usage = gemini(tier, t["question"], passages)
                record = dict(
                    id=key,
                    qid=qid,
                    split=split,
                    tier=tier,
                    model=model,
                    question=t["question"],
                    passages=passages,
                    claims=claims,
                    usage=usage,
                )
                temp = path.with_suffix(".tmp")
                temp.write_text(json.dumps(record))
                temp.replace(path)
            blind.append(
                {k: record[k] for k in ("id", "question", "passages", "claims")}
            )
    with (FOLDER / f"review-{split}.jsonl").open("w") as f:
        for item in sorted(blind, key=lambda x: x["id"]):
            f.write(json.dumps(item) + "\n")


def train(path):
    groups = {}
    models = identities()
    with open(path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["acceptable"] not in ("0", "1"):
                raise ValueError("Review decisions must be 0 or 1")
            key = row["id"]
            if len(key) != 64 or any(ch not in "0123456789abcdef" for ch in key):
                raise ValueError("Invalid response identifier")
            rec = json.loads((FOLDER / f"{key}.json").read_text())
            if rec["model"] != models[rec["tier"]] or rec["split"] == "test":
                continue
            group = groups.setdefault(rec["qid"], {})
            if rec["tier"] in group:
                raise ValueError("Adjudicate duplicate reviewer labels first")
            group[rec["tier"]] = (rec, row["acceptable"] == "1")
    examples = []
    for pair in groups.values():
        if len(pair) != 2:
            continue
        rec, cheap = pair["economical"]
        strong, advanced = pair["advanced"]
        if rec["passages"] != strong["passages"]:
            raise ValueError("Generation pair used different passages")
        label = "economical" if cheap else "advanced" if advanced else "abstain"
        examples.append(
            (
                rec["split"],
                features(rec["question"], list(rec["passages"].values())),
                label,
            )
        )
    report = fit("gemini_router", examples)
    (ROOT / "reports/gemini_router.json").write_text(json.dumps(report, indent=2))
    (ROOT / "artifacts/gemini_router_models.json").write_text(json.dumps(models))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    c = commands.add_parser("collect")
    c.add_argument("split", choices=["train", "validation", "test"])
    c.add_argument("--limit", type=int, default=5)
    c = commands.add_parser("train")
    c.add_argument("labels")
    args = parser.parse_args()
    if args.command == "collect":
        collect(args.split, args.limit)
    else:
        train(args.labels)
