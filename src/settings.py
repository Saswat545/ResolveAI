import json

from resolveai import ROOT

SETTINGS = json.loads((ROOT / "configs/inference.json").read_text())
