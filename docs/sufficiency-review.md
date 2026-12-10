# Independent evidence sufficiency review

Open bundles.jsonl and copy blank_ratings.csv to a reviewer-specific filename. Read each question and its three retrieved passages. Enter one label and a short reason per question ID.

- **sufficient** means the available passages support a complete answer for the stated product and version.
- **incomplete** means some evidence is relevant but a required fact, condition or step is missing.
- **irrelevant** means the evidence does not address the ticket.

Keep reviewer files independent. Resolve disagreements in a separate adjudicated copy. Run the validator on reviewer files before merging ratings.
The ratings validator checks that all 27 bundle IDs occur exactly once and that every rating uses a supported label and includes a reason. From the repository root, run:

    python -m scripts.validate_sufficiency path/to/ratings.csv

A passing file checks completeness and format. Reviewers still need to judge whether a proposed remedy addresses the issue and whether the evidence supports every required step.

## Browser review

Open [the generated review page](../data/sufficiency_review/review.html). If you have the bundles but need to generate the page, run:

    python -m scripts.build_sufficiency_review

Use a distinct reviewer ID per reviewer. The page saves progress locally in the browser under that ID and the current bundle fingerprint. Use the same browser profile, page URL and reviewer ID to resume. Use separate browser profiles or computers for independent reviewers. The exports include the reviewer ID in the filename and contain only the existing validator columns. The interface displays the questions and evidence, with model predictions omitted.

If your browser blocks local file storage, serve the review folder and open the page at http://127.0.0.1:8766/review.html.

    python -m http.server 8766 --bind 127.0.0.1 --directory data/sufficiency_review

## Disagreements and adjudication

After both reviewers finish, keep their CSVs separate. Run:

    python -m scripts.adjudicate_sufficiency reviewer-a.csv reviewer-b.csv

Inspect disagreements.json in the review folder. It includes both labels and reasons for each disputed bundle. The adjudicator should consult the original evidence and record one final label and reason for every disputed ID in a CSV with the columns id, label and reason. Then run:

    python -m scripts.adjudicate_sufficiency reviewer-a.csv reviewer-b.csv --adjudications resolved.csv

The merged adjudicated.csv preserves the agreed labels and uses the explicit adjudications for disputed cases. Validate it before using it as supervision.
