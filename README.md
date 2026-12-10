<p align="center"><img src="docs/assets/logo.png" width="84" height="84" alt="ResolveAI logo"></p>

# ResolveAI

**Evidence-guided technical support.** ResolveAI retrieves documentation, checks whether it supports an answer, and exposes the evidence and routing decisions behind each conclusion. It can return a cited excerpt or abstain when evidence is insufficient.

[Project website](https://saswat545.github.io/ResolveAI/) · [Watch the demo](docs/assets/resolveai-demo.mp4) · [Research report](reports/research.md) · [Setup guide](docs/deployment.md)

[![ResolveAI workbench with the ticket form and evidence workflow](docs/assets/workspace.png)](docs/assets/resolveai-demo.mp4)

## What you can do

- Investigate technical-support tickets against a local documentation index.
- Inspect retrieved evidence, excluded passages, classifier scores, and claim checks.
- Replay 27 archived model-response pairs and inspect the routing decision without credentials.
- Compare experiments and review recent local latency, abstentions, and feedback.

## Architecture

![ResolveAI pipeline from document retrieval through evidence assessment, response selection, and verification](docs/assets/architecture.png)

| Layer | Technology |
| --- | --- |
| User interface | React, TypeScript, Vite |
| API | Python, FastAPI |
| Retrieval | BM25, BGE-small, FAISS, reciprocal rank fusion, MiniLM |
| Evidence and routing | XGBoost, scikit-learn, archived dual-model replay |
| Verification | DeBERTa-v3-small NLI |
| Research | IBM TechQA, RAGBench TechQA, RAGTruth, MLflow |
| Packaging | Dockerfile and GitHub Actions workflow |

## Measured performance

| Experiment | Result | Scope |
| --- | ---: | --- |
| Reranked retrieval Recall@5 | **71.7%** | 26 relevance-labeled internal test tickets |
| BM25 Recall@5 | **66.8%** | Same retrieval comparison |
| Evidence classifier macro F1 | **0.783** | 66 constructed validation bundles |
| Evidence-aware archived router macro F1 | **0.522** | Archived validation responses |
| Answerable tickets with an excerpt | **4 / 18** | IBM reference audit on the internal test |
| Correct abstentions | **8 / 9** | IBM-tagged unanswerable internal test tickets |
| Local controller latency | **3.08 s p95** | Recorded 27-ticket evaluation |

The reranked recall improvement over BM25 has a confidence interval that includes zero. The full local pipeline delivered five excerpts across 27 tickets, with two carrying a labeled relevant citation. The evidence classifier uses constructed labels. Live Gemini costs and independently graded technical correctness remain open. [Retrieval metrics](reports/retrieval.json) · [IBM audit](reports/ibm_gold.json) · [Development progress](PROGRESS.md)

## Run locally

Use Python 3.11 and Node.js. The setup guide covers model downloads, corpus and index preparation, and Docker instructions. [Full setup](docs/deployment.md)

In a prepared Windows workspace:

    npm.cmd --prefix frontend ci
    npm.cmd --prefix frontend run build
    .\.venv\Scripts\python.exe -m uvicorn backend.app:app --host 127.0.0.1 --port 8765

The local extractive workflow runs on CPU. [Support workbench](http://127.0.0.1:8765) · [OpenAPI docs](http://127.0.0.1:8765/docs)

## Reproduce or extend the research

- [Experimental protocol](docs/experiment-protocol.md)
- [Experiment notebook](notebooks/experiments.ipynb) and [research results](reports/research.md)
- [Dataset card](DATASET_CARD.md) and [model card](MODEL_CARD.md)
- [Independent evidence annotation](docs/sufficiency-review.md) and [hosted pilot protocol](docs/pilot.md)
- [Machine-readable experiment outputs](reports/) and [development log](PROGRESS.md)

## Research foundations

ResolveAI adapts corrective retrieval, preference-based routing, and independent answer verification for technical support. Its experiment design draws on [CRAG](https://arxiv.org/abs/2401.15884), [RouteLLM](https://arxiv.org/abs/2406.18665), [RAGRouter](https://arxiv.org/abs/2505.23052), [RAGTruth](https://aclanthology.org/2024.acl-long.585/), and [AutoMix](https://arxiv.org/abs/2310.12963).
