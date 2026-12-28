# Training Guide

All four core models are implemented in **PyTorch** and trained reproducibly via YAML configurations, deterministic seeding, MLflow experiment tracking, and DVC pipeline definitions.

## 1. Data Preparation & Validation
Generate and Pandera-validate the versioned synthetic development dataset (or ingest licensed external public CSVs via `PublicCSVDatasetAdapter`):
```bash
python -m ml.datasets.pipeline --output-dir data/processed/synthetic_v1 --seed 42
```
The pipeline enforces:
- Text NFKC normalization and control-character stripping
- ESCO/O*NET skill canonicalization
- Deduplication on `candidate_id`, `job_id`, and `(candidate_id, job_id)`
- Group-isolated train/val/test split by `job_id` with an explicit **data leakage gate** (raises if any `job_id` spans multiple splits)

## 2. Training Individual Models via CLI
```bash
# Model A: Candidate-Job Semantic Matching (Dual-Encoder Transformer + InfoNCE + Hard Negatives + Platt Calibration)
python -m ml.training.train --config configs/matching.yaml

# Model B: Candidate Learning-to-Rank (Listwise/Pairwise/Pointwise + Classical GBDT Baseline)
python -m ml.training.train --config configs/ranking.yaml

# Model C: Skill Gap & Transferable Skill Importance Network
python -m ml.training.train --config configs/skill_gap.yaml

# Model D: Multi-Label Career Path Recommendation Network
python -m ml.training.train --config configs/career_path.yaml
```
Or train all four sequentially:
```bash
python scripts/train_all.py
```

## 3. Checkpoint Recovery
Resume Model A training from a prior checkpoint:
```bash
python -m ml.training.train --config configs/matching.yaml --resume models_store/matching/v1/model.pt
```

## 4. Evaluation & Export CLIs
```bash
# Verify SHA-256 integrity and print evaluation metrics
python -m ml.training.evaluate --model-name matching --model-version v1

# Export self-contained deployment bundle (with optional --promote to production)
python -m ml.training.export --model-name matching --model-version v1 --output-dir artifacts/exports
```

## 5. Training Features Supported
- Deterministic seeds across `random`, `numpy`, and `torch`
- Automatic CPU / CUDA / MPS device resolution (`device: auto`)
- Automatic Mixed Precision (`torch.amp.autocast` + `GradScaler`) when CUDA is available
- Gradient accumulation (`gradient_accumulation_steps`) and gradient norm clipping (`max_grad_norm`)
- CosineAnnealingLR learning rate schedule and early stopping on validation metric
- Immutable training manifest (`manifest.json`) storing dataset version, `data_origin`, git revision, config hash, seed, and SHA-256 checkpoint checksum
- Protection against silently overwriting registered `production` models (`RegistryError`)
