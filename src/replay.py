"""Exercise the trained router against real, recorded response pairs without an API key."""

import json
from functools import lru_cache

import pyarrow.parquet as pq

from resolveai import DATA, ROOT, tokens
from src.pipeline import predict
from src.prepare import digest
from src.training import features

MODELS = {"economical": "claude-3-haiku-20240307", "advanced": "gpt-3.5-turbo-0125"}


def build():
    tickets = json.loads((ROOT / "data/prepared/tickets.json").read_text())
    columns = [
        "question",
        "documents",
        "generation_model_name",
        "response_sentences",
        "adherence_score",
    ]
    pairs = {}
    for r in pq.read_table(DATA, columns=columns).to_pylist():
        question = " ".join(r["question"].split())
        qid = digest(question.casefold())
        if qid not in tickets or tickets[qid]["split"] != "test":
            continue
        key = digest(json.dumps([qid, r["documents"]]))
        record = pairs.setdefault(
            key,
            dict(
                question=question,
                passages={digest(" ".join(doc.split())): doc for doc in r["documents"]},
                generations={},
            ),
        )
        record["generations"][r["generation_model_name"]] = dict(
            sentences=[text for _, text in r["response_sentences"]],
            adherent=r["adherence_score"],
        )
    pairs = {
        k: v for k, v in pairs.items() if set(v["generations"]) == set(MODELS.values())
    }
    (ROOT / "data/prepared/replay.json").write_text(json.dumps(pairs))


@lru_cache(maxsize=1)
def cases():
    return json.loads((ROOT / "data/prepared/replay.json").read_text())


def run(key, pipe):
    record = cases()[key]
    docs = record["passages"]
    probabilities = predict(
        pipe.archive, features(record["question"], list(docs.values()))
    )
    choice = max(probabilities, key=probabilities.get)
    decision = dict(
        question=record["question"],
        decision=choice,
        probabilities=probabilities,
        status="abstained",
        attempts=[],
        claims=[],
    )
    tiers = {
        "economical": ["economical", "advanced"],
        "advanced": ["advanced"],
        "abstain": [],
    }[choice]
    for tier in tiers:
        name = MODELS[tier]
        archived = record["generations"][name]
        proposed = []
        premises = {}
        for sentence in archived["sentences"]:
            words = set(tokens(sentence))
            options = []
            for doc, text in docs.items():
                parts = text.split()
                for offset in range(0, len(parts), 120):
                    chunk = " ".join(parts[offset : offset + 160])
                    vocab = set(tokens(chunk))
                    options.append(
                        (
                            len(words & vocab) / max(len(words | vocab), 1),
                            doc,
                            offset,
                            chunk,
                        )
                    )
            if not options:
                continue
            _, doc, offset, chunk = max(options)
            citation = f"{doc}:{offset}"
            premises[citation] = chunk
            proposed.append(dict(text=sentence, citation=citation))
        checked = pipe.check(proposed, premises)
        decision["attempts"].append(
            dict(
                tier=tier,
                model=name,
                checks=checked,
                archived_adherence=archived["adherent"],
                passages=premises,
            )
        )
        if checked and all(c["supported"] for c in checked):
            decision.update(status="answered", claims=checked)
            break
    return decision


if __name__ == "__main__":
    build()
