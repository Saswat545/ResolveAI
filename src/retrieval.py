"""CPU retrieval with exact FAISS cosine search, rank fusion and pair reranking."""

import json
from functools import cached_property

import faiss
import numpy as np
import torch
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

from resolveai import BM25, ROOT
from src.settings import SETTINGS

DATA = ROOT / "data/prepared"


def read(name):
    return json.loads((DATA / f"{name}.json").read_text(encoding="utf8"))


class NeuralModel:
    def __init__(self, role):
        manifest = json.loads((ROOT / "artifacts/models.json").read_text())
        path = ROOT / "data/models" / role / manifest[role]["revision"]
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        cls = AutoModel if role == "encoder" else AutoModelForSequenceClassification
        self.model = cls.from_pretrained(path).eval()
        self.role = role

    @torch.inference_mode()
    def predict(self, texts, pairs=None):
        batches = []
        for i in range(0, len(texts), 12):
            second = None if pairs is None else pairs[i : i + 12]
            inputs = self.tokenizer(
                texts[i : i + 12],
                second,
                padding=True,
                truncation=True,
                max_length=384,
                return_tensors="pt",
            )
            out = self.model(**inputs)
            if self.role == "encoder":
                value = torch.nn.functional.normalize(
                    out.last_hidden_state[:, 0], dim=1
                )
            else:
                value = out.logits
            batches.append(value.cpu().numpy())
        return np.concatenate(batches)


class Retrieval:
    def __init__(self):
        torch.set_num_threads(min(4, torch.get_num_threads()))
        self.passages = read("passages")
        self.keys = sorted(self.passages)
        self.lexical = BM25(self.passages)

    @cached_property
    def encoder(self):
        return NeuralModel("encoder")

    @cached_property
    def reranker(self):
        return NeuralModel("reranker")

    def build(self):
        vectors = self.encoder.predict([self.passages[key] for key in self.keys])
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        faiss.write_index(index, str(DATA / "dense.tmp"))
        (DATA / "dense.tmp").replace(DATA / "dense.faiss")
        (DATA / "index_keys.json").write_text(json.dumps(self.keys))

    @cached_property
    def index(self):
        if json.loads((DATA / "index_keys.json").read_text()) != self.keys:
            raise ValueError("Rebuild the dense index for this corpus")
        return faiss.read_index(str(DATA / "dense.faiss"))

    def search(self, query, mode="rerank", k=5):
        sparse = self.lexical.search(query, SETTINGS["fusion_candidates"])
        if mode == "bm25":
            return sparse[:k]
        vector = self.encoder.predict(
            ["Represent this sentence for searching relevant passages: " + query]
        )
        values, ids = self.index.search(
            vector, min(SETTINGS["fusion_candidates"], len(self.keys))
        )
        dense = [(self.keys[i], float(v)) for i, v in zip(ids[0], values[0])]
        if mode == "dense":
            return dense[:k]
        scores = {}
        for ranking in (sparse, dense):
            for rank, (key, _) in enumerate(ranking, 1):
                scores[key] = scores.get(key, 0.0) + 1 / (
                    SETTINGS["rrf_constant"] + rank
                )
        fused = sorted(scores.items(), key=lambda item: (-item[1], item[0]))[
            : SETTINGS["fusion_candidates"]
        ]
        if mode == "hybrid":
            return fused[:k]
        logits = self.reranker.predict(
            [query] * len(fused), [self.passages[key] for key, _ in fused]
        )
        return sorted(
            [(key, float(score[0])) for (key, _), score in zip(fused, logits)],
            key=lambda item: (-item[1], item[0]),
        )[:k]


if __name__ == "__main__":
    Retrieval().build()
