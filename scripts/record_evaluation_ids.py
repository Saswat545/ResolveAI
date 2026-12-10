"""Record retained and quarantined IDs without loading or scoring answers."""

import json

from resolveai import ROOT


def main():
    source = json.loads((ROOT / "artifacts/frozen-expansion.json").read_text())
    review = json.loads((ROOT / "reports/semantic-leakage-review.json").read_text())
    quarantined = {
        row["id"]: row["reason"]
        for row in review["reviews"]
        if row["decision"] == "quarantine"
    }
    reserved = source["ids"]
    if len(reserved) != len(set(reserved)) or not quarantined.keys() <= set(reserved):
        raise ValueError("Quarantine and reservation manifests disagree")
    manifest = dict(
        status="membership recorded for future evaluation",
        source_revision=source["revision"],
        source_sha256=source["sha256"],
        reserved_count=len(reserved),
        retained_ids=[key for key in reserved if key not in quarantined],
        quarantined=quarantined,
        model_configuration_frozen=False,
        scored=0,
    )
    (ROOT / "artifacts/retained-evaluation-ids.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf8"
    )
    print(len(manifest["retained_ids"]), "retained,", len(quarantined), "quarantined")


if __name__ == "__main__":
    main()
