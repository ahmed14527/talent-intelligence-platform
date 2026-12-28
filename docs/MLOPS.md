# MLOps, Experiment Tracking, Versioning & Drift Monitoring

## 1. Experiment Tracking (MLflow — F-09 Hardened)
Every training run executed via `ml.training.train` logs to MLflow (`MLFLOW_TRACKING_URI`, defaulting to `file:./mlruns` locally or `http://mlflow:5000` in Docker Compose):
- **Cross-Platform URI Normalization (`normalize_mlflow_tracking_uri`)**: Uses `urllib.parse.urlparse` + `urllib.request.url2pathname` to prevent Windows `WinError 161` on `file:///D:/...` URIs across sequential training runs.
- **Fail-Fast & Observable Failures**: Bounds `MLFLOW_HTTP_REQUEST_TIMEOUT=10` and `MLFLOW_HTTP_REQUEST_MAX_RETRIES=1`, ends stale active runs before starting a new run, and records `tracking_status` (`logged` / `failed` / `disabled`) and `last_error` with warning logs rather than silently swallowing exceptions.
- Logs hyperparameters, random seed, `dataset_version`, `data_origin`, `split_strategy`, `feature_contract_version`, per-epoch metrics, held-out test metrics, and artifacts.

## 2. Dataset & Pipeline Versioning (DVC)
`dvc.yaml` defines the reproducible DAG:
`prepare_dataset` → `train_matching`, `train_ranking`, `train_skill_gap`, `train_career_path`.
Dataset metadata (`dataset_metadata.json`) and versioned split manifests record `data_origin`, source, license, split invariants (candidate-disjoint, job-disjoint, strict cold-start), and deterministic SHA-256 fingerprints.

## 3. Canonical Feature Contract (Model B — F-08)
`ml/features/ranking_contract.py` defines `ranking_feature_contract:v2` (schema SHA-256 `07acf82857c11cf8fb7ca42ec60499a088e35cbfd591cce2ad14453336944cdc`):
- **Training**: Generates K-fold out-of-fold (OOF) Model A similarity & Platt-calibrated confidence on `train` pairs (preventing train overfitting leakage) and exact registered `matching:v2` inference on `val` and `test` splits.
- **Serving**: `InferenceEngine.rank_candidates()` invokes `extract_canonical_ranking_features()` using exact `raw_similarity_score` and `raw_calibrated_confidence` from `matching:v2` and validates feature shapes/finiteness/contract version before Model B scoring.

## 4. Immutable Model Registry & Fail-Closed Governance (`ml/registry/store.py`)
- Artifacts are stored under `models_store/<model_name>/<version>/` alongside `manifest.json`.
- **Overwrite Guard**: Attempting to overwrite a `production` version raises `RegistryError`.
- **Synthetic Production Gate (F-03)**: Models with `data_origin="synthetic"` or missing real-data / leakage / feature-contract gates cannot be promoted to `production` and remain `experimental`.
- **Platform Promotion Authorization (F-01)**: `POST /api/v1/ml/models/promote` requires `User.is_platform_admin` + `PlatformPermission.PLATFORM_MODEL_PROMOTE` at both API and service layers and writes an audit event.
- **Integrity Guard**: `InferenceEngine` recomputes the SHA-256 digest of `model.pt` before loading weights; tampered artifacts are rejected immediately.

## 5. Standalone Remote Inference Architecture (F-10)
- `INFERENCE_MODE=remote` routes Backend API and Celery workers over bounded HTTP pools (`ml/inference/client.py`) to `ml/inference/server.py` (`uvicorn ml.inference.server:app --port 8001`).
- Every `/v1/*` request carries a short-lived HS256 service JWT (`iss=tip-backend`, `aud=tip-ml-inference`, `scope=ml:infer`). No silent fallback to local weights occurs when remote mode is selected.

## 6. Distribution Drift Monitoring (`ml/monitoring/drift.py`)
Tracks PSI, two-sample KS statistic & p-value, Wasserstein distance, and embedding centroid cosine shift (`healthy`, `warning`, `critical` thresholds wired to Prometheus alert `PredictionDistributionDriftCritical`).

## 7. Observability Stack
- **Prometheus** scrapes `/metrics` every 15s (`infrastructure/prometheus/prometheus.yml`) and evaluates `alerts.yml`.
- **Grafana** ships with a provisioned dashboard (`infrastructure/grafana/dashboards/talent-intelligence.json`).
- **OpenTelemetry** FastAPI instrumentation is toggled via `OTEL_ENABLED=true`.
