"""Bounded, experimental selection of cited single- and two-passage answers."""

import re
from itertools import combinations

from resolveai import tokens
from src.pipeline import extract

VERSION = re.compile(r"\b(?:version|release|v)\s*(\d+(?:\.\d+)+)\b", re.I)
COMMON = {
    "how",
    "what",
    "when",
    "which",
    "does",
    "with",
    "from",
    "that",
    "this",
    "have",
    "will",
    "would",
    "could",
    "should",
}


def version_consistent(question, text):
    requested = set(VERSION.findall(question))
    stated = set(VERSION.findall(text))
    return not requested or not stated or bool(requested & stated)


def select_answer(pipeline, question, passages):
    """Check at most three excerpts and three cross-passage pairs."""
    proposals = [
        candidate
        for key, text in list(passages.items())[:3]
        for candidate in extract(question, {key: text})
    ]
    if not proposals:
        return [], []
    terms = {word for word in tokens(question) if len(word) >= 3 and word not in COMMON}
    relevances = pipeline.retrieval.reranker.predict(
        [question] * len(proposals), [p["text"] for p in proposals]
    ).ravel()
    accepted, trace = [], []
    for proposal, relevance in zip(proposals, relevances, strict=True):
        relevant = relevance >= 0
        consistent = version_consistent(question, proposal["text"])
        checks = pipeline.check([proposal], passages) if relevant and consistent else []
        supported = bool(checks) and all(c["supported"] for c in checks)
        trace.append(
            dict(
                citations=[proposal["citation"]],
                relevance=float(relevance),
                version_consistent=consistent,
                supported=supported,
                relations=[c["relation"] for c in checks],
            )
        )
        if supported:
            covered = terms.intersection(tokens(proposal["text"]))
            accepted.append((float(relevance), covered, checks))
    candidates = [
        (score + len(covered) / max(len(terms), 1), checks)
        for score, covered, checks in accepted
    ]
    for first, second in combinations(accepted, 2):
        score_a, covered_a, checks_a = first
        score_b, covered_b, checks_b = second
        union = covered_a | covered_b
        if len(union) <= max(len(covered_a), len(covered_b)):
            continue
        text_a = " ".join(c["text"] for c in checks_a)
        text_b = " ".join(c["text"] for c in checks_b)
        versions_a, versions_b = (
            set(VERSION.findall(text_a)),
            set(VERSION.findall(text_b)),
        )
        consistent = not versions_a or not versions_b or bool(versions_a & versions_b)
        cross_checks = (
            pipeline.check(
                [
                    {"citation": "left", "text": text_b},
                    {"citation": "right", "text": text_a},
                ],
                {"left": text_a, "right": text_b},
            )
            if consistent
            else []
        )
        compatible = bool(cross_checks) and all(
            c["relation"] != "contradiction" for c in cross_checks
        )
        trace.append(
            dict(
                citations=[checks_a[0]["citation"], checks_b[0]["citation"]],
                version_consistent=consistent,
                compatible=compatible,
                relations=[c["relation"] for c in cross_checks],
                question_term_coverage=len(union) / max(len(terms), 1),
            )
        )
        if compatible:
            candidates.append(
                (
                    (score_a + score_b) / 2 + len(union) / max(len(terms), 1),
                    checks_a + checks_b,
                )
            )
    return max(candidates, key=lambda candidate: candidate[0])[
        1
    ] if candidates else [], trace
