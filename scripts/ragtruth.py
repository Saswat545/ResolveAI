import json

import requests

from resolveai import ROOT


def fetch():
    revision = "c103204b9ce28d6bbad859304bf30de72b8ed8fe"
    folder = ROOT / "data/ragtruth" / revision
    folder.mkdir(exist_ok=True, parents=True)
    for name in ("response", "source_info"):
        dest = folder / f"{name}.jsonl"
        if not dest.exists():
            response = requests.get(
                f"https://raw.githubusercontent.com/ParticleMedia/RAGTruth/{revision}/dataset/{name}.jsonl",
                timeout=120,
            )
            response.raise_for_status()
            dest.write_bytes(response.content)
    return folder


if __name__ == "__main__":
    folder = fetch()
    for file in folder.glob("*.jsonl"):
        with file.open(encoding="utf8") as f:
            print(file.name, str(json.loads(next(f)))[:1000])
