"""Local BM25 baseline for the RAGBench TechQA training split."""
import argparse
import hashlib
import json
import math
import re
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "train.parquet"
REV = "97808f3e5fd16ede40bbff6c2949af8139b2eb7b"
SHA = "4a729452c82aabbe14ea8658c43bd23afd6cb8db66f26f00f3aa780b93e12a66"
URL = f"https://huggingface.co/datasets/rungalileo/ragbench/resolve/{REV}/techqa/train-00000-of-00001.parquet"


def tokens(text):
    return re.findall(r"[a-z0-9_]+", text.lower())


class BM25:
    def __init__(self, documents):
        self.documents = documents
        self.postings = defaultdict(list)
        self.length = {}
        for key, document in documents.items():
            words = tokens(document)
            self.length[key] = len(words)
            for word, freq in Counter(words).items():
                self.postings[word].append((key, freq))
        self.average = sum(self.length.values()) / max(len(documents), 1)

    def search(self, question, k=5):
        scores = Counter()
        for word in sorted(set(tokens(question))):
            matches = self.postings.get(word, [])
            idf = math.log1p((len(self.documents) - len(matches) + 0.5) / (len(matches) + 0.5))
            for key, freq in matches:
                norm = 0.25 + 0.75 * self.length[key] / self.average
                scores[key] += idf * freq * 2.2 / (freq + 1.2 * norm)
        return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))[:k]


def load():
    if not DATA.exists():
        DATA.parent.mkdir(exist_ok=True)
        from tempfile import NamedTemporaryFile
        with NamedTemporaryFile(dir=DATA.parent, delete=False) as f:
            temp = Path(f.name)
        try:
            urllib.request.urlretrieve(URL, temp)
            if hashlib.sha256(temp.read_bytes()).hexdigest() != SHA:
                raise ValueError("Downloaded dataset checksum mismatch")
            temp.replace(DATA)
        finally:
            temp.unlink(missing_ok=True)
    if hashlib.sha256(DATA.read_bytes()).hexdigest() != SHA:
        raise ValueError("Dataset checksum mismatch")
    columns = ["question", "documents", "documents_sentences", "all_relevant_sentence_keys"]
    rows = pq.read_table(DATA, columns=columns).to_pylist()
    documents = {}
    tickets = defaultdict(set)
    for row in rows:
        question = " ".join(row["question"].split())
        relevant = set(row["all_relevant_sentence_keys"] or [])
        targets = tickets[question]
        for doc, sentences in zip(row["documents"], row["documents_sentences"], strict=True):
            key = hashlib.sha256(" ".join(doc.split()).encode()).hexdigest()
            documents[key] = doc
            if any(label in relevant for label, _ in sentences):
                targets.add(key)
    return BM25(documents), tickets, len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("evaluate")
    commands.add_parser("search").add_argument("question")
    args = parser.parse_args()
    index, tickets, rows = load()
    if args.command == "search":
        hits = index.search(args.question)
        if not hits:
            print("No matching documents.")
        for key, score in hits:
            print(f"[{key[:12]}] BM25 {score:.2f}")
            print(" ".join(index.documents[key].split())[:650], end="\n\n")
        return
    recall, reciprocal = [], []
    for question, targets in tickets.items():
        if not targets:
            continue
        ranks = [i for i, (key, _) in enumerate(index.search(question), 1) if key in targets]
        recall.append(len(ranks) / len(targets))
        reciprocal.append(1 / ranks[0] if ranks else 0)
    print(json.dumps(dict(revision=REV, split="train", rows=rows, documents=len(index.documents),
                          unique_questions=len(tickets), evaluated=len(recall),
                          recall_at_5=sum(recall)/len(recall), mrr_at_5=sum(reciprocal)/len(recall)), indent=2))


if __name__ == "__main__":
    main()
