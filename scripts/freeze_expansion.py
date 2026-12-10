"""Freeze previously unused validation-source tickets after screening development overlap."""

import hashlib
import json
import re
import urllib.request

import pyarrow.parquet as pq

from resolveai import DATA, REV, ROOT
from src.prepare import digest


def normalize(s):
    return " ".join(re.findall(r"[a-z0-9_]+", s.lower()))


def shingles(q):
    words = q.split()
    return set(zip(words, words[1:], words[2:])) or {tuple(words)}


def main():
    folder = ROOT / "data/expansion"
    folder.mkdir(exist_ok=True)
    path = folder / "validation.parquet"
    # The upstream LFS SHA-256 identifies the parquet contents.
    url = f"https://huggingface.co/datasets/rungalileo/ragbench/resolve/{REV}/techqa/validation-00000-of-00001.parquet"
    if not path.exists():
        urllib.request.urlretrieve(url, path)
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != "0a0fe4de7152af123ff482035bd6e495e690cfff0a4843230e082127262599a6":
        raise ValueError("Unexpected validation parquet")

    def groups(file):
        merged = {}
        for row in pq.read_table(file, columns=["question", "documents"]).to_pylist():
            merged.setdefault(normalize(row["question"]), set()).update(
                digest(normalize(d)) for d in row["documents"]
            )
        return merged

    train = groups(DATA)
    candidates = groups(path)
    reserved_docs = set.union(*train.values())
    seen = [shingles(q) for q in train]
    kept = []
    counts = {"shared_document": 0, "similar_question": 0}
    for q, docs in sorted(candidates.items()):
        if docs & reserved_docs:
            counts["shared_document"] += 1
            continue
        grams = shingles(q)
        if any(
            len(grams & previous) / len(grams | previous) >= 0.65 for previous in seen
        ):
            counts["similar_question"] += 1
            continue
        kept.append(digest(q))
        seen.append(grams)
        reserved_docs.update(docs)
    manifest = dict(
        revision=REV,
        sha256=actual,
        source="upstream validation",
        previous_questions=len(train),
        candidates=len(candidates),
        excluded=counts,
        ids=kept,
    )
    (ROOT / "artifacts/frozen-expansion.json").write_text(
        json.dumps(manifest, indent=2)
    )
    print(len(kept), counts)


if __name__ == "__main__":
    main()
