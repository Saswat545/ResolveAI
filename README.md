# ResolveAI

ResolveAI investigates when a technical support system can deliver a documented answer using a lower-cost model. The unit of evaluation is a support ticket. Each decision must retain its retrieved passages, selected action and model usage so that an engineer can reconstruct the outcome.

## Open the application

The local dashboard supports ticket investigation, evidence inspection, routing traces, experiments and monitoring. The default workflow runs entirely on CPU. It returns a cited excerpt or abstains when evidence or verification fails.

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.app:app --host 127.0.0.1 --port 8765
```

Open [the local dashboard](http://127.0.0.1:8765). For a fresh checkout, follow the [installation and container instructions](docs/deployment.md). The [two-minute demonstration](reports/demo.mp4) shows a real ticket flowing through the application.

```mermaid
flowchart LR
    Q[Ticket] --> R[BM25 + BGE / FAISS]
    R --> X[Rank fusion and reranking]
    X --> E[Evidence classifier]
    E -->|One rewrite| R
    E -->|Insufficient| A[Abstain]
    E -->|Sufficient| G[Local extraction or Gemini routing]
    G --> V[DeBERTa claim verification]
    V -->|Supported| C[Cited response]
    V -->|One hosted escalation| G
    V -->|Unresolved| A
```

The [research report](reports/research.md) analyzes retrieval, correction, routing and verification. See the [dataset card](DATASET_CARD.md), [model card](MODEL_CARD.md), [training notebook](notebooks/experiments.ipynb) and [hosted pilot protocol](docs/pilot.md) for reproduction and scope. The held-out local workflow returned five excerpts on 27 tickets. Two cited a passage marked relevant. Independent review of troubleshooting correctness and live Gemini comparisons remain pending.

## Research foundations

| Work | Decision for ResolveAI | Comparison |
| --- | --- | --- |
| [RouteLLM](https://arxiv.org/abs/2406.18665) learns model selection from preference data. | Collect paired generations with identical passages and blind the reviewer to model identity. | Question-only routing versus a fixed model. |
| [CRAG](https://arxiv.org/abs/2401.15884) evaluates retrieval and takes corrective action. | Give the evaluator one opportunity to search the approved corpus again. | Measure evidence recovered and previously sufficient evidence lost on the same tickets. |
| [RAGTruth](https://aclanthology.org/2024.acl-long.585/) annotates hallucinations in generated responses. | Use span annotations to identify claims needing review. Have reviewers separately distinguish unsupported and contradicted technical claims. | Compare verifier decisions with independent human judgments. |
| [RAGRouter](https://arxiv.org/abs/2505.23052) conditions routing on retrieved documents. | Add retrieval and sufficiency features to a lightweight router. | Hold training examples, classifier family and generation pairs fixed while changing features. |
| [AutoMix](https://arxiv.org/abs/2310.12963) escalates based on a small model's answer and a noisy self-verification signal. | Use an independent documentation-grounded verifier and allow one escalation. | Measure the change in delivered unsupported claims, coverage and total cost. |

## Experiment protocol

1. Start with IBM TechQA. Record the source revision, access terms, content hashes and counts for answerable and unanswerable tickets. Use RAGBench TechQA as a fallback and check document overlap before combining sources.
2. Group related tickets by source document and near-duplicate question before splitting. Keep each group in one partition. Freeze the test identifiers before training, including every rewritten query and alternative answer with its parent ticket.
3. Compare BM25, dense retrieval, rank fusion and reranking on identical corpus snapshots. Report Recall@5 and reciprocal rank for tickets with known supporting passages. Review missing annotations before interpreting retrieval failures.
4. Label evidence sufficient when it supports every step needed to answer the question for the stated product version. Label topical passages missing a required step incomplete. Label unrelated passages irrelevant. Retain reviewer disagreements.
5. On identical evidence, score both model answers independently for correctness, completeness and citation support. Prefer the cheaper passing answer when both pass. Record both-fail cases as abstentions and include them in end-to-end evaluation.
6. Select thresholds on validation data. Evaluate both fixed-model baselines and the full pipeline on the same locked tickets. Disable corrective retrieval, evidence features and claim verification separately. Report quality among delivered answers alongside coverage, correct answers per submitted ticket, cost per submitted ticket and p95 latency. Count failed calls, retries and escalations.
7. Estimate uncertainty by paired bootstrap resampling of document groups. Report observed differences and intervals even when the proposed system costs more or loses accuracy.

## Run the retrieval baseline

From the project directory with Python 3.11, run:

```powershell
python -m pip install -r requirements.txt
python resolveai.py search "queue manager hangs after failover"
python resolveai.py evaluate
python -m unittest -v
```

The first invocation downloads the pinned training parquet from [RAGBench TechQA](https://huggingface.co/datasets/rungalileo/ragbench/tree/97808f3e5fd16ede40bbff6c2949af8139b2eb7b/techqa) and checks its SHA-256 digest. Subsequent runs use the local copy. Each search returns up to five document identifiers, BM25 scores and opening excerpts. The index is built in memory at startup.

## First development measurement

The training snapshot contains 1,192 rows, 590 unique whitespace-normalized questions and 2,751 unique whitespace-normalized documents. The baseline indexes every document across the training bundles. For repeated questions, evaluation takes the union of documents containing at least one sentence marked relevant. The 44 questions without a positive document label are excluded from ranking metrics.

| Evaluated questions | Mean Recall@5 | MRR@5 |
| ---: | ---: | ---: |
| 546 | 0.6894 | 0.6331 |

These figures measure retrieval against RAGBench annotations on the training partition. They do not measure answer correctness. Relevance judgments cover the supplied bundles and may omit useful documents elsewhere in the pooled corpus. The validation and test partitions remain reserved for later work.
