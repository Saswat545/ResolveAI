# ResolveAI experiment protocol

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
