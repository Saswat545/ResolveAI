# Model card

ResolveAI is a documentation-retrieval research prototype for technical support engineers. The default CPU workflow returns extractive candidate evidence, runs a pretrained NLI classifier against the citation, and can abstain. A source-grounded sentence may still describe the wrong product or an inappropriate remedy. Review the underlying evidence before applying operational changes.

| Component | Implementation | Evaluation |
| --- | --- | --- |
| Retrieval | BGE-small-en-v1.5 CLS embeddings, normalized FAISS inner product, BM25, reciprocal rank fusion and MS MARCO MiniLM reranking | Grouped internal test, relevance at five |
| Evidence | XGBoost selected against regularized logistic regression on synthetic bundle labels | Class confusion and validation macro F1 |
| Archival router | Multiclass logistic regression with lexical question and evidence features | Paired historical responses, adherence and coverage |
| Claim verification | Cross-encoder NLI DeBERTa-v3-small, one premise per cited claim | RAGTruth QA span-overlap labels |
| Live generation | Optional two Gemini model IDs supplied by the operator | Requires blinded paired outcomes for the exact deployed IDs |

Model snapshot revisions and file hashes are in artifacts/models.json. Local inference uses four CPU threads at most and processes one support request at a time. The archive router is shown in the inspector. Hosted inference uses an economical-first escalation policy until a reviewed router for the configured pair exists. Each workflow permits one retrieval correction and at most two generation calls.

Scores are model outputs. Their numerical values do not give a calibrated probability that a remedy is appropriate. The main observed risks are high verifier false rejection, retrieval of related products, superficial evidence labels and limited ticket diversity. Reevaluate whenever the corpus, hosted model IDs or prompts change.
