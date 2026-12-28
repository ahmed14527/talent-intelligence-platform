# Inference & Model Serving Guide

## Architecture
Model serving is isolated inside `ml/inference/engine.py` (`InferenceEngine`) and can run in two modes:
1. **In-Process Engine** (`INFERENCE_MODE=local`, default for single-node dev/testing): Loaded once during FastAPI lifespan startup with automatic warm-up and graceful shutdown.
2. **Standalone HTTP Microservice** (`ml/inference/server.py`, port `8001`): Independently scalable container supporting CPU (`Dockerfile.backend`) or GPU (`Dockerfile.gpu`).

## Serving Optimizations
- **`torch.inference_mode()`**: Eliminates autograd tracking overhead on all online forward passes.
- **Mixed Precision**: Automatically enables `torch.amp.autocast(device_type="cuda")` on GPU while remaining 100% CPU-compatible.
- **Model Warm-up**: Runs dummy tensors through each loaded model at startup to eliminate first-request kernel compilation jitter.
- **Bounded TTL + LRU Embedding Cache**: Caches L2-normalized candidate and job embeddings keyed by SHA-256 of normalized profile fields and model version, avoiding redundant Transformer forward passes during batch ranking and repeated scoring.
- **Dynamic Micro-Batching**: Chunks large batch requests by `INFERENCE_MAX_BATCH_SIZE` (default `32`) to bound CPU/GPU memory allocation.
- **Timeout Guard**: Executes model inference inside a bounded worker thread with `INFERENCE_TIMEOUT_SECONDS` enforcement (`503 Service Unavailable` on timeout).
- **Artifact Integrity**: Verifies the SHA-256 checksum of every `.pt` checkpoint against `manifest.json` before loading weights.

## Running Standalone Inference Service
```bash
uvicorn ml.inference.server:app --host 0.0.0.0 --port 8001
```
Health and readiness endpoints:
- `GET http://localhost:8001/health` — Device, loaded versions, cache hit/miss stats, GPU allocated bytes.
- `GET http://localhost:8001/ready` — Returns `200` only when the verified matching model is loaded and warmed up (`503` otherwise).
