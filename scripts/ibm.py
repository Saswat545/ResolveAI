"""Stream the original IBM release and retain its QA splits, terms and inventory."""

import json
import tarfile
from pathlib import PurePosixPath

import requests

from resolveai import ROOT

REV = "60437bc79ab217679682217598a3693cab78365b"
URL = f"https://huggingface.co/datasets/PrimeQA/TechQA/resolve/{REV}/TechQA.tar.gz"


def main():
    folder = ROOT / "data/ibm"
    folder.mkdir(exist_ok=True)
    inventory = []
    with requests.get(URL, stream=True, timeout=(30, 120)) as response:
        response.raise_for_status()
        with tarfile.open(fileobj=response.raw, mode="r|gz") as archive:
            for member in archive:
                inventory.append(dict(name=member.name, bytes=member.size))
                name = PurePosixPath(member.name).name
                if (
                    member.isfile()
                    and member.size < 40000000
                    and name.lower().endswith((".json", ".txt", ".pdf"))
                ):
                    (folder / name).write_bytes(archive.extractfile(member).read())
                    print(name, member.size, flush=True)
    (ROOT / "artifacts/ibm_source.json").write_text(
        json.dumps(dict(url=URL, revision=REV, files=inventory), indent=2)
    )


if __name__ == "__main__":
    main()
