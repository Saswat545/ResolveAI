# ResolveAI project review

**Review date** 9 December 2026

**Reviewed revision** `3cce88a`

**Overall status** Working local research prototype. The hosted model study, production deployment, and cost-quality claim remain open.

## Verification performed

| Check | Result |
| --- | --- |
| Python automated tests | All 11 passed, including retrieval, bounded fallback, citations, API behavior, and concurrent budget reservations. |
| Python lint | Ruff passed for the backend, research scripts, and tests. |
| Frontend build | TypeScript and Vite production build passed. |
| Local API smoke test | The dashboard root, health, experiments, and monitoring returned HTTP 200. A real support request returned an abstention with three passages and three trace entries. Feedback on that request returned HTTP 200. |
| Archived routing smoke test | The API listed 27 cases. The first case selected the advanced tier and abstained after one attempted verification path. |
| Demo video | The full MP4 decoded successfully and runs for two minutes. |
| Docker, cloud, and hosted inference | A Dockerfile and setup guide are present. Docker and gcloud were unavailable in this shell, and Gemini configuration variables were absent. |
| Git and CI | The source working tree was clean at the start of review. A GitHub Actions workflow is present. No Git remote was configured, so there was no remote CI run to inspect. |

Checks used the existing local model and index artifacts. The research measurements below come from the stored experiment results. The review did not retrain the models, rerun the full research suite, or exercise every dashboard interaction in a browser.

## Blueprint coverage

| Area | Delivered | Remaining work |
| --- | --- | --- |
| Research foundations and architecture | README covers RouteLLM, CRAG, RAGTruth, RAGRouter, and AutoMix and connects them to the architecture. The research report records five hypotheses, comparative results, and limitations. | Expand the related-work analysis and research report for the final portfolio edition after the hosted study. |
| Data ingestion and splits | Pinned and checksum-checked RAGBench TechQA snapshot. The CPU profile contains 180 questions, 899 documents, and 1,878 passages. Document-grouped splits contain 126 train, 27 validation, and 27 internal test questions. Original IBM data was acquired and used to audit human reference answers. RAGTruth supplies the verifier benchmark. Dataset revisions, model revisions, and split assignments are recorded. | Evaluate on a larger frozen sample and document near-duplicate or issue-family leakage checks beyond shared document IDs. The indexed CPU corpus uses RAGBench bundles. |
| Retrieval and corrective search | BM25, BGE embeddings, FAISS cosine search, reciprocal rank fusion, and MiniLM cross-encoder reranking. The API exposes selected and excluded passages and reranker scores. The workflow allows one query rewrite on insufficient evidence. | A distinct alternate trusted-source search and a specific follow-up question policy remain to be built. |
| Evidence sufficiency | Logistic regression and XGBoost trained on constructed relevant, incomplete, and irrelevant evidence bundles. The selected model, confusion matrix, fit metrics, and feature importance are available. | Validate sufficiency using independently labeled technical support examples and distinguish true incompleteness from a deliberately mixed bundle. |
| Adaptive model routing | Question-only and evidence-aware classifiers trained on paired archived answers. A local inspector replays the selection and verification process. Gemini integration, blinded review export, paired-response caching, training entry point, and a SQLite budget ledger are present. | Collect and grade responses for two exact Gemini model IDs. Then train and exercise the matching router. Baseline and oracle replay currently use archived Claude Haiku and GPT-3.5 responses. |
| Independent verification | DeBERTa NLI checks each proposed claim against its cited evidence. Unknown citations are rejected. The system can escalate once in hosted mode or abstain. The verifier has a RAGTruth benchmark and an in-domain validation cutoff. | Improve rejection of irrelevant but entailed remedies and reduce false rejections. Measure unsupported claim rate in independently graded technical answers. |
| Application | FastAPI and React/TypeScript. Five screens cover support, evidence, routing, experiments, and monitoring. Local support returns a cited extract or an abstention. The feedback endpoint accepts a rating for recent requests. | Monitoring and feedback live in a 500-event, in-memory buffer. Durable retention, production telemetry, and operator alerts remain open. |
| Experiments and MLOps | Reproducible modules and a notebook, local MLflow runs, model and dataset cards, machine-readable results, and a figure for confusion, feature importance, and routing trade-offs. Local ablations and archived fixed-model, adaptive, and oracle comparisons exist. | The blueprint's hosted E1–E7 comparison matrix has not been run under common prompts, contexts, and grading criteria. |
| Deployment and portfolio | Local app, setup and pilot guides, Dockerfile, GitHub Actions workflow, report, and demo video. | Verify the container on a Docker host. Cloud Run, Artifact Registry, Secret Manager, persistent feedback storage, and a public repository or hosted demo remain pending. The review stayed local. |

## Results and interpretation

| Question | Recorded result | Interpretation |
| --- | --- | --- |
| H1. Does hybrid retrieval improve on dense retrieval? | On 26 relevance-labeled test tickets, Recall@5 was 0.668 for BM25, 0.682 for dense, 0.659 for fusion, and 0.717 with reranking. MRR@5 was 0.722, 0.744, 0.738, and 0.703 respectively. The reranked recall difference versus BM25 had a paired 95% interval of −0.096 to +0.213. | Fusion alone underperformed dense retrieval on recall. Reranking improved observed recall while returning the first relevant passage later on average. |
| H2. Does a rewrite recover evidence? | Of 11 corrected cases, three gained a relevant top-three passage and one lost its initially relevant passages. The correction produced zero additional verified excerpts. | A rewrite can recover evidence, with mixed effects in this sample. |
| H3. Does evidence improve routing? | Validation macro F1 was 0.522 with evidence features and 0.330 with question features alone. On 27 archived pairs, the respective routers delivered 10 and 9 adherent answers. Each fixed model delivered 16. | Evidence improved the archived router comparison. Coverage and per-ticket adherence still favor the archived fixed baselines in this sample. |
| H4. Does verification filter unsupported claims? | On RAGTruth, the fixed verifier flagged 45 of 49 sentences overlapping hallucination annotations and 203 of 315 sentences with no annotated span. On local support, verification reduced delivery from 20/27 to 5/27, with relevant citations falling from 8 to 2 per 27 submitted tickets. | High rejection is the main verifier issue. Citation relevance and span detection leave the effect on unsupported claims in delivered technical answers unresolved. |
| H5. Does the full system improve the quality-cost trade-off? | The archived replay uses illustrative cost units. The recorded local controller run had about 3.08 seconds p95 latency. | Actual hosted inference cost and technical answer quality remain unmeasured under a common evaluation protocol. |

Against original IBM human answers, 18 of the 27 test tickets were answerable. The local workflow's mean token F1 was 0.057 for those 18, counting abstentions as zero. It abstained on eight of nine tickets IBM marked unanswerable. The reported evidence model macro F1 of 0.783 is from 66 constructed validation bundles and measures a different task. These results support using the workbench to inspect evidence and model decisions. They leave automated troubleshooting accuracy unresolved. [Detailed research results](research.md)

## Priorities for the next build

1. **Improve and measure local answer quality.** Compare grounded candidate extraction and verification settings on development tickets. Track relevant and technically acceptable answers per submitted ticket, false abstentions, incorrect deliveries, and latency. Freeze the settings before evaluating new held-out tickets.
2. **Complete the live router study.** A Gemini pilot requires the two configured model IDs, credentials, verified rates, and independent reviewers. Run the fixed tiers, question-only router, corrective retrieval, evidence-aware routing, full pipeline, and oracle under shared evaluation conditions. Report coverage, acceptability, latency, and billed cost including failed attempts and escalation. [Pilot instructions](../docs/pilot.md)
3. **Verify packaging and deployment.** Build and smoke-test the Docker image from prepared artifacts. For a future hosted deployment, confirm pricing and configure durable feedback, service authentication, and operational monitoring. [Deployment guide](../docs/deployment.md)

## Artifact index

- Project scope, architecture, and commands. [README](../README.md)
- Data provenance, split construction, and model constraints. [Dataset card](../DATASET_CARD.md) · [Model card](../MODEL_CARD.md) · [Split manifest](../artifacts/splits.json)
- Reproduction notebook and experiments. [Notebook](../notebooks/experiments.ipynb) · [Experiment figure](experiments.png)
- Machine-readable measurements. [Retrieval](retrieval.json) · [Training](training.json) · [Routing](routing.json) · [RAGTruth](ragtruth.json) · [Controller](controller.json) · [IBM reference audit](ibm_gold.json)
- Product tour. [Two-minute demo](demo.mp4)
