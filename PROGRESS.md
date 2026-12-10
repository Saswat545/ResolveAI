# ResolveAI progress

## 9 December 2026 — Verifier investigation

The existing RAGTruth test benchmark selects one passage by raw word overlap before applying NLI. A supported claim can be rejected if its evidence is in another passage. The first paired experiment keeps sentence boundaries and the 0.75 cutoff fixed and compares the first passage with the highest entailment score among two passages. It uses separate upstream training sources for development. The existing 50-source test result remains a historical baseline.

Pending milestones follow the requested order: improve segmentation, relevance and calibration; measure answerable-ticket coverage and correctness; expand leakage-checked data and independent labels; optimize retrieval; run the Gemini pilot and E1–E7; harden and deploy the application; finalize portfolio materials. Paid inference requires approval and independent ratings. Cloud billing and publication require user involvement.
## Development measurements and decisions

- On 188 sentences from 30 RAGTruth training sources, using the better of two passages reduced false positives from 98/164 to 92/164 but reduced hallucination recall from 20/24 to 19/24. Keep this candidate experimental. Its 79.2% recall misses the target. No change was made to the production passage-selection policy.
- Implemented sentence-by-sentence verification for multi-sentence claims with tests for versions, negation, commands and abbreviations. All 13 regression tests passed. Its impact on technical correctness remains unmeasured.
- IBM reference audit: 4/18 answerable tickets received an excerpt, 14/18 falsely abstained, and 8/9 unanswerable tickets correctly abstained. This is the historical workflow baseline.
- Exported 27 naturally retrieved validation bundles under data/sufficiency_review. Independent reviewers should assign sufficient, incomplete or irrelevant and give a reason. Sufficient means the passages support a complete remedy for the stated product and version. Incomplete means topical evidence lacks a required fact or step. Irrelevant means the evidence does not address the ticket. Retain separate reviewer copies and adjudicate differences before calibration.
- Reserved 83 additional question IDs from 152 upstream validation candidates. Shared-document screening excluded 64, and word-trigram similarity excluded five. The screen compares against the upstream training questions and earlier reserved candidates. Semantic issue-family review remains open. No scores were computed on these 83 questions.
- Next verifier experiment should evaluate relevance-aware passage selection and thresholds on source-disjoint development folds before promotion. Independent sufficiency grades and live model credentials remain outstanding. No paid services were activated.

## Expanded verifier research

The larger RAGTruth experiment selects up to 120 QA sources from the upstream training partition, stratified by whether the response contains annotations. Calibration and comparison each use 60 distinct sources. The experiment selects thresholds by minimizing calibration false positives subject to at least 85% annotated-span recall. RAGTruth span annotations serve as the reference. An unannotated sentence may still lack adequate evidence.

All 14 historical IBM false abstentions were traced. Five proposed excerpts overlapped the human reference and failed NLI. Four reached the evidence gate with a labeled relevant passage and were blocked. Two selected an excerpt from a different passage, two missed the relevant passage in the ranked candidates, and one ranked it below the cutoff. These are observable pipeline stages. Reference overlap alone cannot establish that an excerpt is correct, and relevance cannot establish that a bundle is sufficient. Sentence-by-sentence verification changed zero delivery decisions across the 27 historical tickets. That ablation is specific to the extractive path. See reports/ibm-abstention-diagnostics.json.

The independent evidence review package has 27 bundles. The validator rejects missing, duplicate or unknown IDs, invalid labels and missing reasons. Genuine reviewer ratings are pending. See docs/sufficiency-review.md.

## Technical support validation and leakage review

On the 27-ticket technical support validation set, an experimental MiniLM question-to-excerpt gate followed by NLI checked up to one candidate per retrieved passage. The candidate delivered excerpts for 7/19 answerable tickets versus 6/19 for the baseline. Unanswerable-ticket abstention fell from 6/8 to 5/8, and mean reference token F1 fell from 0.0652 to 0.0581. This candidate stays experimental.

The BGE semantic screen flagged 11 of 83 reserved questions at cosine similarity of at least 0.82. An agent review of question wording marked six pairs for quarantine on issue-family grounds and retained five based on differences in task or error context. The original 83-ID reservation is intact. A future clean evaluation should exclude the six quarantined IDs and report all exclusion rules. This review compared questions only. All 83 remain unscored. See reports/semantic-leakage-screen.json and reports/semantic-leakage-review.json.

All 14 automated tests passed, including the sufficiency rating validator. The verifier study and model comparison run locally on CPU.
## Reproducing the current experiments

Run these modules using the existing virtual environment. The ranking and NLI comparisons run on CPU and can take several minutes.

    python -m src.evaluate_verifier_ranking
    python -m scripts.plot_verifier
    python -c "from scripts.fetch_models import fetch; fetch(['verifier_minilm'])"
    python -m src.compare_nli
    python -m src.diagnose_abstentions
    python -m src.evaluate_answer_relevance
    python -m scripts.screen_issue_families

The ranking report records precision, recall, F1, false-positive rate, claim acceptance, AUROC and average precision. Claim acceptance uses sentences as its denominator. The separate TechQA relevance experiment reports coverage over answerable tickets and abstentions over unanswerable tickets. The two measurements answer different questions.

The passage-ranking comparisons use a fixed sentence segmentation and the same source folds for every method. Combined ranking averages the sigmoid of the question-to-passage cross-encoder logit and the NLI entailment score. Those scores serve as ranking features. The validation-only question-to-excerpt gate runs before entailment and uses a predeclared zero logit cutoff. Both pipelines remain experimental. The flagged issue-family pairs were reviewed without loading reference answers.

## Matched NLI model comparison

Using identical BM25 top-one passages and 411 comparison-fold claims, MiniLM reached 85.3% recall and 53.6% false-positive rate. DeBERTa reached 90.7% recall and 67.3% false-positive rate. Each cutoff was chosen on the separate 381-claim calibration fold. MiniLM raised thresholded F1 from 0.369 to 0.401 and AUROC from 0.725 to 0.747. Average precision decreased from 0.391 to 0.375. MiniLM meets the recall floor on this sample. Its false-positive rate still exceeds the 25% target. This experiment compares entailment scores without the separate entailment-argmax requirement used at runtime. The TechQA validation experiment applies that runtime rule. See reports/verifier-models.json.

The alternative model is cross-encoder/nli-MiniLM2-L6-H768 at revision b95119ce93d3e065de6214e38cd4a97b0f2f2c6d. The DeBERTa revision is fa2804872c3b4bd748f38c0185cc85775361e735. Both experiments use the RAGTruth dataset revision c103204b9ce28d6bbad859304bf30de72b8ed8fe.

Applying the MiniLM cutoff with the runtime entailment rule on TechQA validation delivered 4/19 answerable excerpts versus 6/19 with DeBERTa and correctly abstained on 5/8 unanswerable tickets versus 6/8. Mean reference token F1 fell from 0.0652 to 0.0546. MiniLM stays experimental. See reports/verifier-techqa-validation.json.

## Passage-ranking results

Compared 20 configurations across word overlap, BM25, BGE dense similarity, MiniLM cross-encoder relevance and a blend of question relevance with NLI. Each ranking was evaluated at up to one, two, three and five passages. Calibrated word-overlap top one reached 89.3% recall and 67.6% false-positive rate on the comparison fold. The three-passage configurations reached 89.3% recall and 61.6% false-positive rate. The five-passage results matched the three-passage results for this corpus. Cross-encoder top one had the highest average precision at 0.416 and reached 92.0% recall with 66.4% false positives. The blended top-one method reached 90.7% recall and 63.1% false positives. No candidate reached the 25% false-positive goal. The expanded study supports keeping the existing production passage-selection policy. The full metrics and precision-recall curves are in reports/verifier-ranking.json and reports/verifier-precision-recall.png.

The TechQA validation experiments leave the baseline in place. Completing independent evidence ratings will help distinguish a genuinely insufficient passage bundle from an evidence classifier rejection. The reserved tickets remain unscored. Hosted inference and cloud work remain gated on local validation and the required credentials or approval.

## Independent annotation milestone

Built a standalone local annotation page for all 27 bundles, with separate browser profiles by reviewer ID, mandatory reasons, progress tracking, previous and next navigation, and complete CSV export. Reviewer exports use the existing validator schema. The browser package contains questions and passages only. The adjudication CLI compares two complete reviewer exports and requires an explicit final label and reason for each disagreement.

Verified the 27-item flow in Edge, including separate reviewer IDs, progress recovery, narrow-viewport layout and CSV round-trip with quotes and line breaks. Test responses were temporary synthetic fixtures. Genuine labels are pending. See docs/sufficiency-review.md for the reviewer and adjudicator workflows.

The retained evaluation manifest is recorded in artifacts/retained-evaluation-ids.json. It lists 77 retained IDs and records the six quarantine reasons. Membership records use question IDs only. All 83 reserved tickets remain unscored and the model configuration still requires a separate freeze.

For adjudication, use --output to create a new merged file when an earlier adjudicated.csv already exists.

## Bounded multi-candidate answer experiment

Compared the current single-excerpt controller with an experimental selector on the same 27 internal TechQA validation tickets. Both used the existing retrieval and evidence gate. The experimental selector considers at most one excerpt per passage across three passages. It checks question relevance, explicit version compatibility and citation entailment. It considers two-passage answers only when each excerpt contributes different question terms and cross-checks find no predicted contradiction. Question-term coverage is a completeness proxy. The weighted ranker uses these fixed signals pending reliable ranking labels.

The selector delivered excerpts for 7/19 answerable tickets versus 6/19 for the baseline. It correctly abstained on 5/8 unanswerable tickets versus 6/8, and produced three relevant-citation deliveries in both configurations. Mean answerable reference token F1 fell from 0.0652 to 0.0581. The candidate delivered one multi-claim answer, and selection alone took about 3.12 seconds at p95 after the baseline controller had already run. The experimental selector stays outside the default path. Token overlap and relevance labels do not establish technical correctness. See reports/multi-candidate-validation.json.

Independent sufficiency ratings are the outstanding input for adjudication, evidence-classifier calibration and domain-specific training. The 77 retained test tickets remain unscored. All 16 automated tests passed, including the new checks for explicit version conflicts and abstention after candidate rejection.

## Website and portfolio

Redesigned the React workbench around ticket investigation, evidence and verification. Created the ResolveAI mark, a 1200 × 630 social card, an architecture diagram, and a public project page with measured results and a recorded tour. The public site presents the workbench and research. Inference remains available through the local FastAPI application. Portfolio assets are reproducible with scripts.brand_assets and scripts.portfolio_demo.
