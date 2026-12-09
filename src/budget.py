"""Persistent spend reservations. Ambiguous provider failures retain their reservation."""

import os
import sqlite3
import uuid
from contextlib import closing

from resolveai import ROOT
from src.settings import SETTINGS


def reserve(tier, request_bytes):
    input_rate = float(os.environ[f"GEMINI_{tier.upper()}_INPUT_INR_PER_MILLION"])
    output_rate = float(os.environ[f"GEMINI_{tier.upper()}_OUTPUT_INR_PER_MILLION"])
    cap = float(os.environ.get("GEMINI_BUDGET_INR", "600"))
    if not (0 < input_rate < 100000 and 0 < output_rate < 100000 and 0 < cap <= 1000):
        raise ValueError("Invalid experiment budget or token rates")
    bound = (
        request_bytes * input_rate + SETTINGS["generation_max_tokens"] * output_rate
    ) / 1e6
    path = os.environ.get("RESOLVEAI_LEDGER", str(ROOT / "data/spend.sqlite3"))
    key = uuid.uuid4().hex
    with closing(sqlite3.connect(path)) as db, db:
        db.execute(
            "create table if not exists calls(id text primary key, amount real not null)"
        )
        db.execute("begin immediate")
        total = db.execute("select coalesce(sum(amount),0) from calls").fetchone()[0]
        if total + bound > cap:
            raise RuntimeError("Experiment budget exhausted")
        db.execute("insert into calls values(?,?)", (key, bound))
    return path, key, input_rate, output_rate


def settle(reservation, usage):
    path, key, input_rate, output_rate = reservation
    if "totalTokenCount" not in usage or "promptTokenCount" not in usage:
        return None
    inputs = usage["promptTokenCount"]
    outputs = max(0, usage["totalTokenCount"] - inputs)
    cost = (inputs * input_rate + outputs * output_rate) / 1e6
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("update calls set amount=? where id=?", (cost, key))
    return cost
