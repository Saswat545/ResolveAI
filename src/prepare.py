"""Build a bounded CPU corpus and split tickets by shared source documents."""

import hashlib
import json
from collections import defaultdict

import pyarrow.parquet as pq

from resolveai import DATA, REV, ROOT, SHA, load
from src.settings import SETTINGS


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def prepare(limit=SETTINGS["cpu_question_limit"]):
    if not DATA.exists():
        load()
    if hashlib.sha256(DATA.read_bytes()).hexdigest() != SHA:
        raise ValueError("Unexpected source snapshot")
    rows = pq.read_table(
        DATA,
        columns=[
            "question",
            "documents",
            "documents_sentences",
            "all_relevant_sentence_keys",
        ],
    ).to_pylist()
    tickets, passages, sources = {}, {}, defaultdict(set)
    for row in rows:
        question = " ".join(row["question"].split())
        qid = digest(question.casefold())
        if qid not in tickets and len(tickets) >= limit:
            continue
        ticket = tickets.setdefault(
            qid, {"question": question, "relevant": set(), "documents": set()}
        )
        relevant = set(row["all_relevant_sentence_keys"] or [])
        for document, sentences in zip(
            row["documents"], row["documents_sentences"], strict=True
        ):
            doc = digest(" ".join(document.split()))
            ticket["documents"].add(doc)
            sources[doc].add(qid)
            words = []
            positives = set()
            for sid, sentence in sentences:
                start = len(words)
                words.extend(sentence.split())
                if sid in relevant:
                    positives.update(range(start, len(words)))
            for start in range(0, len(words), SETTINGS["stride_words"]):
                end = min(start + SETTINGS["chunk_words"], len(words))
                key = f"{doc}:{start}"
                passages.setdefault(key, " ".join(words[start:end]))
                if any(i in positives for i in range(start, end)):
                    ticket["relevant"].add(key)
                if end == len(words):
                    break
    parent = {qid: qid for qid in tickets}

    def root(q):
        while parent[q] != q:
            parent[q] = parent[parent[q]]
            q = parent[q]
        return q

    for members in sources.values():
        ordered = sorted(members)
        for q in ordered[1:]:
            parent[root(q)] = root(ordered[0])
    groups = defaultdict(list)
    for q in tickets:
        groups[root(q)].append(q)
    counts = dict(train=0, validation=0, test=0)
    ratios = dict(train=0.7, validation=0.15, test=0.15)
    for group, members in sorted(
        groups.items(), key=lambda pair: (-len(pair[1]), pair[0])
    ):
        split = min(counts, key=lambda s: counts[s] / ratios[s])
        counts[split] += len(members)
        for q in members:
            tickets[q].update(split=split, group=group)
            for field in ("documents", "relevant"):
                tickets[q][field] = sorted(tickets[q][field])
    out = ROOT / "data/prepared"
    out.mkdir(exist_ok=True)
    for name, obj in [("passages", passages), ("tickets", tickets)]:
        (out / f"{name}.json").write_text(json.dumps(obj), encoding="utf8")
    manifest = dict(
        source_revision=REV,
        source_sha256=SHA,
        profile=f"first {limit} unique questions, upstream train",
        passages=len(passages),
        documents=len(sources),
        split_counts=counts,
        assignments={q: [t["split"], t["group"]] for q, t in tickets.items()},
    )
    (ROOT / "artifacts/splits.json").write_text(json.dumps(manifest, indent=2))
    print(len(passages), counts)


if __name__ == "__main__":
    prepare()
