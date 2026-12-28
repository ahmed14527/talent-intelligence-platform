# MLOps, Experiment Tracking, Versioning & Drift Monitoring

## 1. Experiment Tracking (MLflow)
Every run executed via `ml.training.train` logs to MLflow (`MLFLOW_TRACKING_URI`, defaulting to `file:./mlruns` locally or `http://mlflow:5000` in Docker Compose):
- Hyperparameters, random seed, `dataset_version`, and `data_origin` tag
- Per-epoch training loss and validation metrics
- Held-out test evaluation metrics (and Classical GBDT baseline metrics for Model B)
- Model artifacts, tokenizer JSON, `training_history.json`, and `metrics.json`

## 2. Dataset & Pipeline Versioning (DVC)
`dvc.yaml` defines the reproducible DAG:
`prepare_dataset` → `train_matching`, `train_ranking`, `train_skill_gap`, `train_career_path`.
Dataset metadata (`dataset_metadata.json`) records source, license, collection date, label definition, known limitations, record counts, and deterministic SHA-256 checksums.

## 3. Immutable Model Registry (`ml/registry/store.py`)
- Artifacts are stored under `models_store/<model_name>/<version>/` alongside `manifest.json`.
- **Overwrite Guard**: Attempting to overwrite a `production` version raises `RegistryError`.
- **Integrity Guard**: `InferenceEngine` recomputes the SHA-256 digest of `model.pt` before loading weights; tampered artifacts are rejected immediately.
- **Promotion**: Staging models can be promoted to `production` via CLI (`ml.training.export --promote`) or RBAC-protected API (`POST /api/v1/ml/models/promote`), automatically archiving the previous production version and writing an audit event.

## 4. Distribution Drift Monitoring (`ml/monitoring/drift.py`)
Tracks:
- **Prediction Score Drift**: Population Stability Index (PSI), two-sample Kolmogorov-Smirnov (KS) statistic & p-value, and Wasserstein distance comparing live `InferenceLog` scores against the model's held-out test reference distribution.
- **Input Feature Drift**: Per-feature PSI / KS / Wasserstein.
- **Embedding Representation Drift**: Cosine distance (`1 - cos_sim`) between reference and live embedding centroids.
- **Thresholds**:
  - `healthy`: PSI < 0.10, embedding shift < 0.08
  - `warning`: 0.10 ≤ PSI < 0.25 or 0.08 ≤ embedding shift < 0.20
  - `critical`: PSI ≥ 0.25 or embedding shift ≥ 0.20 (fires Prometheus alert `PredictionDistributionDriftCritical`)

## 5. Observability Stack
- **Prometheus** scrapes `/metrics` every 15s (`infrastructure/prometheus/prometheus.yml`) and evaluates `alerts.yml`.
- **Grafana** ships with a provisioned dashboard (`infrastructure/grafana/dashboards/talent-intelligence.json`) visualizing RPS, API P50/P95/P99 latency, per-model ML inference latency, and PSI drift gauges.
- **OpenTelemetry** FastAPI instrumentation is toggled via `OTEL_ENABLED=true`.
