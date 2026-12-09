# Dataset card

The local CPU experiment uses 180 unique questions in file order from the pinned RAGBench TechQA training partition. It pools the accompanying IBM technical documents into a shared search corpus. The full BM25 baseline in the README is a separate experiment on 590 questions. [RAGBench dataset card](https://huggingface.co/datasets/galileo-ai/ragbench) · [Original IBM TechQA dataset](https://aclanthology.org/2020.acl-main.117/)

The RAGBench publisher lists CC BY 4.0. Underlying support documents have their own provenance. The repository distributes preparation code, identifiers and aggregate results. The local download cache contains the document text.

## Construction

Documents are identified by a SHA-256 digest after normalizing whitespace. Questions are grouped by normalized text and connected components of shared documents across all supplied bundles. The manifest records 126 training, 27 validation and 27 internal test tickets. Distinct paraphrases with disjoint source bundles can still cross partitions. The upstream validation and test sets remain unused.

Passages comprise up to 300 whitespace-delimited words with a 240-word stride. Relevance comes from overlap with upstream relevant sentence annotations. Incomplete judgments outside each source bundle limit interpretation of retrieval scores. Evidence labels are constructed from relevant, mixed and unrelated passage bundles. They approximate the harder human judgment of whether a troubleshooting answer is complete.

Archived router pairs require identical question and ordered document bundle. The recorded models are Claude 3 Haiku and GPT-3.5 Turbo. A GPT-4 annotator judged adherence. Variant contexts mean the pair count can exceed the unique ticket count. The cost replay assumes one and ten units per call. Those assumptions do not establish historical prices.

The verifier benchmark uses a separate stratified sample of 50 distinct RAGTruth QA sources and an equal number of responses with and without annotated hallucination spans. A sentence inherits the unsupported label when any span overlaps it. The sample prevalence differs from production. [RAGTruth corpus](https://github.com/ParticleMedia/RAGTruth)

## Original IBM source audit

The pinned IBM archive supplies 600 original training and 310 development tickets, human answer spans, validation references and their license. Its README identifies CDLA-Permissive-1.0 for the data and technical note corpus. The importer streams the 2.96 GB archive and retains the small labeled files. The full corpus stays outside the CPU search index. The IBM evaluation matches original question identifiers and measures token overlap with human reference answers. [Original distribution](https://huggingface.co/datasets/PrimeQA/TechQA)
