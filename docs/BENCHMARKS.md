# Performance & Load Benchmarks

All metrics below were **actually measured** on the local development host. No numbers are estimated or fabricated.

## 1. Benchmark Hardware & Runtime Specifications
| Component | Measured Specification |
| :--- | :--- |
| **OS / Platform** | Windows 11 (`Windows-11-10.0.26300-SP0`) |
| **CPU** | 12 logical cores (Intel64 Family 6 Model 154) |
| **GPU Present on Host** | NVIDIA GeForce GTX 1650 (4 GB VRAM, Driver 581.83) |
| **PyTorch Runtime Used** | `torch 2.16.0+cpu` (CPU execution) |
| **Python** | `3.12.10` |

## 2. Live Two-Process Remote Inference Benchmark (`INFERENCE_MODE=remote`, F-10 / F-08)
Measured via `scripts/verify_remote_inference_live_bench.py` (`artifacts/live_remote_inference_benchmark.json`) across two independent live OS processes (`uvicorn ml.inference.server:app --port 18001` and `uvicorn backend.app.main:app --port 18000`) communicating over real loopback TCP with HS256 service-to-service JWT authentication and serving `matching:v2`, `ranking:v3` (`ranking_feature_contract:v2`), `skill_gap:v2`, and `career_path:v2`:

| Scenario | Requests | Concurrency | Mean (ms) | P50 (ms) | P95 (ms) | P99 (ms) | Throughput (RPS) | Errors |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Cold Start: `ml-inference` (`/ready`, 4 models loaded)** | 1 | 1 | 12,926.75 | — | — | — | — | 0 |
| **Cold Start: `backend` (`/ready`, remote probe)** | 1 | 1 | 14,596.58 | — | — | — | — | 0 |
| **Backend → Remote Single Match (`POST /api/v1/matching/score`)** | 20 | 1 | 33.67 | **33.45** | **41.98** | 47.76 | **29.70** | **0** |
| **Backend → Remote Ranking (`POST /api/v1/ranking/jobs/{id}`, 3 cands, `ranking:v3`)** | 15 | 1 | 40.09 | **37.31** | **46.74** | 75.96 | **24.94** | **0** |
| **Direct Authenticated `ml-inference` (`/v1/match/batch`, 8 threads)** | 40 | 8 | 19.35 | **13.05** | **41.96** | 53.98 | 6.85* | **0** |

*\*Direct concurrent probe opened a fresh `httpx.Client` per worker call (including TCP handshake); persistent connection pools (`RemoteInferenceClient` uses `max_keepalive_connections=16`) achieve higher aggregate throughput.*

## 3. Baseline Local In-Process PyTorch Inference Benchmark (`artifacts/benchmark_results.json`)
Measured via `scripts/benchmark_inference.py` on the same workstation:

| Scenario | Samples | Mean (ms) | P50 (ms) | P95 (ms) | P99 (ms) | Throughput (RPS) | Errors |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Cold Start (load + SHA-256 verify + warm-up all 4 models)** | 1 | 1,864.50 | — | — | — | — | 0 |
| **Model A: Single Match (uncached)** | 40 | 26.33 | 12.97 | 116.81 | 235.75 | 37.98 | 0 |
| **Model A: Single Match (embedding cache hit)** | 100 | 1.34 | 1.32 | 1.56 | 1.64 | **746.70** | 0 |
| **Model A: Batch-32 Match (uncached)** | 15 | 38.60 | 26.75 | 77.08 | 101.32 | 25.91 (829 pairs/s) | 0 |
| **Model B: Rank 32 Candidates (Model A + B + attributions)** | 15 | 7.28 | 6.31 | 12.15 | 18.22 | **137.46** | 0 |
| **Model C: Skill Gap Analysis (single)** | 40 | 1.01 | 0.98 | 1.27 | 1.37 | **989.02** | 0 |
| **Model D: Career Path Recommendation (single)** | 40 | 1.02 | 0.96 | 1.30 | 2.09 | **981.27** | 0 |
| **FastAPI `POST /api/v1/matching/score` (4 concurrent threads, SQLite)** | 40 | 80.25 | 70.06 | 159.71 | 168.99 | 12.46 | **0** |

### Memory Footprint (RSS)
- Before loading models: **327.1 MB**
- After loading & warming all 4 PyTorch models: **338.1 MB** (**+11.0 MB delta**)
- Peak after full benchmark suite: **364.2 MB**

## 4. Configurable Service Level Objectives (SLOs)
| Operation | Target P95 SLO | Measured Status |
| :--- | :---: | :---: |
| Single Match Inference (cached, local) | < 25 ms | Pass (1.56 ms) |
| Direct Authenticated Remote Match (`ml-inference`, c=8) | < 150 ms | Pass (41.96 ms) |
| End-to-End Backend → Remote Single Match | < 500 ms | Pass (41.98 ms) |
| End-to-End Backend → Remote Ranking (3 candidates, `ranking:v3`) | < 500 ms | Pass (46.74 ms) |

## 5. Known Benchmark Limitations
- Remote-inference end-to-end API benchmark used SQLite for the API DB (so sequential requests avoided SQLite's single-writer lock); multi-worker PostgreSQL 16 + Redis 7 + Nginx throughput and CUDA GPU inference (`Dockerfile.gpu`) must be benchmarked in a Linux staging cluster with sufficient disk capacity before setting production autoscaling thresholds.
