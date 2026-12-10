"""Fetch pinned CPU model snapshots and record hashes for offline loading."""

import hashlib
import json
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "encoder": "BAAI/bge-small-en-v1.5",
    "reranker": "cross-encoder/ms-marco-MiniLM-L6-v2",
    "verifier_minilm": "cross-encoder/nli-MiniLM2-L6-H768",
    "verifier": "cross-encoder/nli-deberta-v3-small",
}


def fetch(roles=None):
    lock = ROOT / "artifacts/models.json"
    manifest = json.loads(lock.read_text()) if lock.exists() else {}
    roles = roles or ("encoder", "reranker", "verifier")
    for role in roles:
        repo = MODELS[role]
        base = "https://huggingface.co/"
        pinned = manifest.get(role, {})
        suffix = "/revision/" + pinned["revision"] if pinned else ""
        response = requests.get(base + "api/models/" + repo + suffix, timeout=30)
        response.raise_for_status()
        meta = response.json()
        files = {entry["rfilename"] for entry in meta["siblings"]}
        names = files.intersection(
            {
                "config.json",
                "tokenizer_config.json",
                "tokenizer.json",
                "special_tokens_map.json",
                "vocab.txt",
                "vocab.json",
                "merges.txt",
                "spm.model",
            }
        )
        names.add(
            "model.safetensors" if "model.safetensors" in files else "pytorch_model.bin"
        )
        dest = ROOT / "data/models" / role / meta["sha"]
        dest.mkdir(parents=True, exist_ok=True)
        hashes = {}
        for name in sorted(names):
            path = dest / name
            if not path.exists():
                with requests.get(
                    f"{base}{repo}/resolve/{meta['sha']}/{name}",
                    stream=True,
                    timeout=90,
                ) as r:
                    r.raise_for_status()
                    tmp = path.with_suffix(".download")
                    with tmp.open("wb") as f:
                        for chunk in r.iter_content(1024 * 1024):
                            f.write(chunk)
                    tmp.replace(path)
            hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        if pinned and hashes != pinned["hashes"]:
            raise ValueError(f"Snapshot integrity check failed for {role}")
        manifest[role] = dict(repo=repo, revision=meta["sha"], hashes=hashes)
        print(role, meta["sha"], flush=True)
    (ROOT / "artifacts/models.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    fetch()
