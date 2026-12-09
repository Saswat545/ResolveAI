"""Local API. A single worker serializes CPU inference and bounds memory use."""

import json
import logging
import uuid
from collections import deque
from functools import lru_cache
from threading import Lock
from typing import Literal

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from resolveai import ROOT
from src.pipeline import Pipeline

app = FastAPI(title="ResolveAI")
lock = Lock()
event_lock = Lock()
events = deque(maxlen=500)
pipeline = lru_cache(maxsize=1)(Pipeline)


class Ticket(BaseModel):
    question: str = Field(min_length=4, max_length=2400)


@app.get("/api/health")
def health():
    return {"status": "online"}


@app.post("/api/support")
def support(ticket: Ticket):
    q = ticket.question.strip()
    if len(q) < 4:
        raise HTTPException(422, "Enter a technical support question.")
    if not lock.acquire(blocking=False):
        raise HTTPException(429, "An investigation is already running. Retry shortly.")
    try:
        result = pipeline().run(q)
        request_id = uuid.uuid4().hex
        result["request_id"] = request_id
        usage = result.get("usage", [])
        event = dict(
            id=request_id,
            status=result["status"],
            latency_ms=result["latency_ms"],
            corrected=sum(s["stage"] == "retrieval" for s in result.get("trace", []))
            > 1,
            verification_failed=any(
                s["stage"] == "verification"
                and not (s["checks"] and all(c["supported"] for c in s["checks"]))
                for s in result.get("trace", [])
            ),
            escalated=len(usage) > 1,
            tiers=[u["tier"] for u in usage],
            cost_inr=sum(u["tokens"].get("estimated_cost_inr") or 0 for u in usage),
        )
        with event_lock:
            events.append(event)
        logging.getLogger("uvicorn.error").info(json.dumps(event))
        return result
    except Exception:
        logging.exception("Support pipeline failed")
        with event_lock:
            events.append(dict(status="error"))
        raise HTTPException(
            503, "Inference failed. Check local model artifacts and server logs."
        )
    finally:
        lock.release()


@app.get("/api/experiments")
def experiments():
    return {
        p.stem: json.loads(p.read_text()) for p in (ROOT / "reports").glob("*.json")
    }


@app.get("/api/monitoring")
def monitoring():
    with event_lock:
        sample = list(events)
    times = [e["latency_ms"] for e in sample if "latency_ms" in e]
    return {
        "events": sample,
        "retention": 500,
        "summary": {
            "requests": len(sample),
            "p95_ms": float(np.quantile(times, 0.95)) if times else None,
            "errors": sum(e["status"] == "error" for e in sample),
            "escalations": sum(bool(e.get("escalated")) for e in sample),
            "verification_failures": sum(
                bool(e.get("verification_failed")) for e in sample
            ),
            "abstentions": sum(e["status"] == "abstained" for e in sample),
            "estimated_cost_inr": sum(e.get("cost_inr", 0) for e in sample),
        },
    }


class Feedback(BaseModel):
    rating: Literal["helpful", "unhelpful"]


@app.post("/api/feedback/{request_id}")
def feedback(request_id: str, body: Feedback):
    with event_lock:
        for event in events:
            if event.get("id") == request_id:
                event["feedback"] = body.rating
                return {"rating": body.rating}
    raise HTTPException(404, "This request has expired from the session.")


@app.get("/api/replay")
def replay_cases():
    from src.replay import cases

    return [{"id": key, "question": r["question"]} for key, r in cases().items()]


@app.get("/api/replay/{key}")
def replay_case(key: str):
    from src.replay import cases, run

    if key not in cases():
        raise HTTPException(404, "Unknown archived ticket.")
    if not lock.acquire(blocking=False):
        raise HTTPException(429, "An investigation is running. Retry shortly.")
    try:
        return run(key, pipeline())
    finally:
        lock.release()


if (ROOT / "frontend/dist").is_dir():
    app.mount(
        "/", StaticFiles(directory=ROOT / "frontend/dist", html=True), name="dashboard"
    )
