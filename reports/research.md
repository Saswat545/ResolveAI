# ResolveAI local research results

## Research question

Can evidence-aware routing and independent verification lower the cost of a technically correct response? This local study measures retrieval, archived adherence and selective delivery. An independently reviewed two-model experiment is still needed to estimate monetary savings at a fixed level of answer correctness.

## Experimental design

The small CPU profile freezes 180 TechQA questions before generating training examples. Questions sharing a source document stay in the same partition. Each method searches the same 1,878 passages. The internal test contains 27 tickets, including 26 with relevance annotations. The support system retries retrieval once, then routes or abstains. The local answer candidate is a sentence extracted from a retrieved passage. It is checked against that passage using DeBERTa NLI.

## Retrieval and correction

| System | Recall@5 | MRR@5 |
| --- | ---: | ---: |
| BM25 | 0.668 | 0.722 |
| BGE dense | 0.682 | 0.744 |
| Reciprocal rank fusion | 0.659 | 0.738 |
| Fusion and cross-encoder reranking | 0.717 | 0.703 |

H1 received mixed evidence. Fusion alone recovered fewer annotated passages than dense search. Reranking improved average recall but placed the earliest relevant passage lower on average. The paired grouped-bootstrap 95% interval for the recall difference between reranking and BM25 was −0.096 to +0.213. The corpus is too small for a confident improvement claim.

For H2, 11 test tickets triggered corrective retrieval. Three acquired a relevant top-three passage and one lost all initially relevant passages. These changes produced no additional verified excerpts in this sample.

## Evidence classification and routing

XGBoost scored 0.783 validation macro F1 on 66 constructed evidence bundles, compared with 0.779 for logistic regression. These labels identify deliberately mixed contexts. Human reviewers could regard a single passage as sufficient even when the constructed bundle is labeled incomplete.

The archival router uses paired Claude Haiku and GPT-3.5 answers judged for adherence by a third model. On validation, the selected evidence-aware classifier scored 0.522 macro F1 and the question-only classifier scored 0.330. On 27 held-out pairs the evidence-aware router delivered 10 adherent answers, the question-only router delivered 9, and each fixed model delivered 16. The evidence-aware router delivered only 15 answers. Its adherence among delivered answers reached 10/15, while its per-ticket adherence fell to 10/27. H3 depends on the operational objective.

## Verification and full system

On the stratified RAGTruth QA sample, the fixed baseline verifier flagged 45 of 49 sentences overlapping hallucination spans. It also flagged 203 of 315 sentences without an annotated span. Lexical passage selection, sentence segmentation and truncation can all change these results. The in-domain calibration procedure selected 0.50 on 396 validation claims with macro F1 0.361.

With calibration, the full local workflow delivered five excerpts on 27 tickets, two with an annotated relevant citation. Disabling verification yielded 20 excerpts, eight with an annotated relevant citation. Citation relevance measures retrieval alignment. Independent human review is required to establish whether the recommendation resolves the ticket. These results leave H4 and H5 unresolved. The sample includes abstentions and CPU inference time in its latency measurement.

## Error analysis

A short queue-manager failover query surfaced a transcript containing another engineer's question. The extractive generator originally selected that question as a candidate. It now excludes interrogative and timestamped transcript sentences. A remaining failure mode is a faithfully quoted command from the wrong troubleshooting procedure. Entailment can accept that sentence. Showing the source excerpt and full passage preserves what the verifier actually assessed.

## Reproduction and artifacts

The JSON reports retain per-ticket retrieval metrics and execution outcomes. The experiment figure covers the evidence confusion matrix, feature importance and threshold sweep. The cost curve uses illustrative relative units. Source revisions, split assignments, trained models and calibration parameters are in artifacts/. See the dataset and model cards for limitations.
## Comparison with original IBM answers

All 180 profile questions matched an original IBM question identifier. Of the 27 internal test tickets, IBM marked 18 answerable. Counting abstentions as zero, the mean token F1 against the human answer spans was 0.057 on those 18. The controller abstained on eight of the nine tickets IBM marked unanswerable. The token-overlap measure penalizes paraphrases, but the low coverage also limits the achievable score. The per-ticket values and matched identifiers are in ibm_gold.json.
