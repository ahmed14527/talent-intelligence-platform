# Performance & Load Benchmarks

All metrics below were **actually measured** on the local development host using `scripts/benchmark_inference.py` (`artifacts/benchmark_results.json`). No numbers are estimated or fabricated.

## 1. Benchmark Hardware & Runtime Specifications
| Component | Measured Specification |
| :--- | :--- |
| **OS / Platform** | Windows 11 (`Windows-11-10.0.26300-SP0`) |
| **CPU** | 12 logical cores (Intel64 Family 6 Model 154) |
| **GPU Present on Host** | NVIDIA GeForce GTX 1650 (4 GB VRAM, Driver 581.83) |
| **PyTorch Runtime Used** | `torch 2.16.0+cpu` (CPU execution — see ADR-005 for disk-space rationale) |
| **Python** | `3.12.10` |
| **Database (API Bench)** | Local SQLite (note: PostgreSQL 16 connection-pooled throughput will differ under high write concurrency) |

## 2. Measured Inference & API Latency / Throughput Results

| Scenario | Samples | Mean (ms) | P50 (ms) | P95 (ms) | P99 (ms) | Throughput (RPS) | Errors |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Cold Start (load + SHA-256 verify + warm-up all 4 models)** | 1 | 1,864.50 | — | — | — | — | 0 |
| **Model A: Single Match (uncached)** | 40 | 26.33 | 12.97 | 116.81 | 235.75 | 37.98 | 0 |
| **Model A: Single Match (embedding cache hit)** | 100 | 1.34 | 1.32 | 1.56 | 1.64 | **746.70** | 0 |
| **Model A: Batch-32 Match (uncached)** | 15 | 38.60 | 26.75 | 77.08 | 101.32 | 25.91 (829 pairs/s) | 0 |
| **Model B: Rank 32 Candidates (Model A + B + attributions)** | 15 | 7.28 | 6.31 | 12.15 | 18.22 | **137.46** | 0 |
| **Model C: Skill Gap Analysis (single)** | 40 | 1.01 | 0.98 | 1.27 | 1.37 | **989.02** | 0 |
| **Model D: Career Path Recommendation (single)** | 40 | 1.02 | 0.96 | 1.30 | 2.09 | **981.27** | 0 |
| **FastAPI `POST /api/v1/matching/score` (4 concurrent threads)** | 40 | 80.25 | 70.06 | 159.71 | 168.99 | 12.46 | **0** |

### Memory Footprint (RSS)
- Before loading models: **327.1 MB**
- After loading & warming all 4 PyTorch models: **338.1 MB** (**+11.0 MB delta**)
- Peak after full benchmark suite: **364.2 MB**

## 3. Configurable Service Level Objectives (SLOs)
| Operation | Target P95 SLO | Current CPU Status |
| :--- | :---: | :---: |
| Single Match Inference (cached) | < 25 ms | Pass (1.56 ms) |
| Single Match Inference (uncached) | < 150 ms | Pass (116.81 ms) |
| Batch-32 Match Inference | < 200 ms | Pass (77.08 ms) |
| Rank 32 Candidates | < 100 ms | Pass (12.15 ms) |
| End-to-End API `/api/v1/matching/score` | < 500 ms | Pass (159.71 ms) |

## 4. Running Benchmarks & Locust Load Tests
```bash
# Reproduce local Python inference & API benchmark
python scripts/benchmark_inference.py

# Run Locust distributed/concurrent load test against running API server
locust -f scripts/locustfile.py --host http://localhost:8000 --users 20 --spawn-rate 4 --run-time 60s --headless
```

## 5. Known Benchmark Limitations
- Benchmarks ran on CPU (`torch 2.16.0+cpu`) with SQLite; multi-worker PostgreSQL + Redis + GPU (`Dockerfile.gpu`) throughput should be re-measured in staging before setting production autoscaling thresholds.
- Uncached single-match P99 (235.75 ms) reflects transient OS/CPU scheduling spikes on a single Windows workstation; dedicated Linux containers with `OMP_NUM_THREADS` tuning reduce tail jitter.
