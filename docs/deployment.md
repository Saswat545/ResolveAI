# Local deployment

With the prepared workspace, run the following from the repository root in PowerShell.

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.app:app --host 127.0.0.1 --port 8765
```

Open http://127.0.0.1:8765. The same process serves the compiled React dashboard, API and OpenAPI documentation at /docs. Inference loads the model snapshots on first use. The API serializes CPU inference and returns HTTP 429 when busy.

## Reproduce from a clean checkout

Install Python 3.11 and Node 24. Model preparation requires network access and disk space for the local CPU snapshots.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-research.txt
python -m src.prepare
python -m scripts.fetch_models
python -m src.retrieval
python -m src.training
python -m src.replay
python -m src.calibrate
npm.cmd --prefix frontend ci
npm.cmd --prefix frontend run build
python -m unittest discover -v
python -m uvicorn backend.app:app --host 127.0.0.1 --port 8765
```

Reproduce the reports with the following commands. The RAGTruth benchmark uses the fixed baseline cutoff of 0.75. The deployed controller uses the validation-selected cutoff in artifacts/calibration.json.

```powershell
python -m src.evaluation
python -m src.evaluate_routing
python -m src.evaluate_verifier
python -m src.evaluate_controller
python -m scripts.report
```

MLflow stores runs under data/mlruns. The notebook under notebooks runs the main training and evaluation modules. Raw datasets, model weights and local billing records are excluded from Git.

## Container

From a prepared workspace, build the image with Docker. The Dockerfile embeds the prepared model snapshots and immutable index. The default container configuration performs local extractive inference.

```powershell
docker build -t resolveai:local .
docker run --rm -p 127.0.0.1:8765:8080 resolveai:local
```

A Cloud Run deployment can use this image with authenticated access, region asia-south1, two CPUs, 4 GiB memory, one worker, concurrency one, minimum instances zero and maximum instances one. Profile actual container memory and cold start before publishing. The local billing ledger and in-process feedback require durable replacements before enabling hosted model calls on ephemeral cloud instances.
The routing inspector supports offline replay of 27 real response pairs. A replay uses the original passage bundle, selects a tier using the trained archive router, verifies the selected response and records any escalation. Rebuild its snapshot with `python -m src.replay`.

To reproduce the original IBM reference-answer audit, run `python -m scripts.ibm` followed by `python -m src.evaluate_ibm`. The importer streams approximately 2.96 GB.
