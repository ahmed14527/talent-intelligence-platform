"""Realistic local inference & API latency/throughput benchmark script.

Measures cold start, warm single inference, warm batch inference, cache-hit speedup,
ranking, skill gap, career path, and FastAPI concurrent HTTP endpoints on actual hardware.
Outputs measured JSON results to `artifacts/benchmark_results.json`.
"""

from __future__ import annotations

import json
import os
import platform
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import torch
from fastapi.testclient import TestClient

from backend.app.core.config import Settings
from backend.app.database.base import Base
from backend.app.database.session import get_engine, init_db_engine
from backend.app.main import create_app
from ml.inference.engine import CandidatePayload, InferenceEngine, JobPayload


def _percentiles(values_ms: list[float]) -> dict[str, float]:
    arr = np.asarray(values_ms, dtype=np.float64)
    return {
        "count": len(values_ms),
        "mean_ms": round(float(np.mean(arr)), 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
        "throughput_rps": round(1000.0 / max(1e-6, float(np.mean(arr))), 2),
    }


def _sample_candidates(n: int) -> list[CandidatePayload]:
    roles = [
        ("Machine Learning Engineer", ["python", "pytorch", "deep_learning", "docker", "mlflow", "fastapi"]),
        ("Backend Engineer", ["python", "fastapi", "postgresql", "redis", "docker", "rest_api"]),
        ("Frontend Engineer", ["typescript", "react", "tailwindcss", "javascript", "ui_ux"]),
        ("MLOps Engineer", ["python", "kubernetes", "docker", "mlops", "terraform", "observability"]),
    ]
    out: list[CandidatePayload] = []
    for i in range(n):
        role, skills = roles[i % len(roles)]
        out.append(
            CandidatePayload(
                candidate_id=f"bench_cand_{i:04d}",
                current_role=role,
                skills=skills,
                years_experience=float(2 + (i % 9)),
                education_level="masters" if i % 2 == 0 else "bachelors",
                summary=f"Benchmark synthetic profile {i} experienced in {', '.join(skills)}.",
            )
        )
    return out


def main() -> None:
    proc = psutil.Process(os.getpid())
    mem_before_mb = proc.memory_info().rss / (1024 * 1024)

    # 1. Cold start: load & warm up all 4 registered models
    t0 = time.perf_counter()
    engine = InferenceEngine(registry_dir="./models_store", device="auto", max_batch_size=32)
    statuses = engine.load_all_available()
    cold_start_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    mem_after_load_mb = proc.memory_info().rss / (1024 * 1024)

    job = JobPayload(
        job_id="bench_job_1",
        title="Senior Machine Learning Engineer",
        required_skills=["python", "pytorch", "deep_learning", "docker"],
        preferred_skills=["kubernetes", "mlflow", "fastapi"],
        min_experience_years=4.0,
        education_requirement="bachelors",
        description="Build and deploy PyTorch neural matching and ranking systems.",
    )
    cands_32 = _sample_candidates(32)

    # 2. Single warm inference (uncached each time by clearing cache)
    single_uncached_ms: list[float] = []
    for i in range(40):
        engine.embedding_cache.clear()
        ts = time.perf_counter()
        engine.score_match(cands_32[i % len(cands_32)], job)
        single_uncached_ms.append((time.perf_counter() - ts) * 1000.0)

    # 3. Single warm inference (cached embeddings)
    engine.score_match(cands_32[0], job)
    single_cached_ms: list[float] = []
    for _ in range(100):
        ts = time.perf_counter()
        engine.score_match(cands_32[0], job)
        single_cached_ms.append((time.perf_counter() - ts) * 1000.0)

    # 4. Batch inference (32 candidates, uncached)
    batch_32_ms: list[float] = []
    for _ in range(15):
        engine.embedding_cache.clear()
        ts = time.perf_counter()
        engine.batch_match(cands_32, job)
        batch_32_ms.append((time.perf_counter() - ts) * 1000.0)

    # 5. Ranking 32 candidates
    ranking_32_ms: list[float] = []
    for _ in range(15):
        ts = time.perf_counter()
        engine.rank_candidates(cands_32, job)
        ranking_32_ms.append((time.perf_counter() - ts) * 1000.0)

    # 6. Skill Gap & Career Path single inference
    sg_ms, cp_ms = [], []
    for i in range(40):
        c = cands_32[i % len(cands_32)]
        ts = time.perf_counter()
        engine.analyze_skill_gaps(c, job)
        sg_ms.append((time.perf_counter() - ts) * 1000.0)

        ts = time.perf_counter()
        engine.recommend_career_paths(c, top_k=5)
        cp_ms.append((time.perf_counter() - ts) * 1000.0)

    # 7. End-to-end FastAPI concurrent request benchmark
    api_match_ms: list[float] = []
    api_errors = 0
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
        db_url = f"sqlite:///{(Path(tmpdir) / 'bench.db').as_posix()}"
        cfg = Settings(
            app_env="test",
            database_url=db_url,
            jwt_secret_key="benchmark-secret-key-at-least-32-characters-long-001",
            model_registry_dir=Path("./models_store"),
            rate_limit_requests_per_minute=10000,
        )
        db_eng = init_db_engine(db_url)
        Base.metadata.create_all(bind=db_eng)
        app = create_app(settings=cfg, inference_engine=engine)
        with TestClient(app) as client:
            tok = client.post(
                "/api/v1/auth/register",
                json={
                    "email": "bench@tip.ai",
                    "password": "BenchPassword!123",
                    "full_name": "Bench User",
                    "organization_name": "Bench Org",
                },
            ).json()["access_token"]
            hdrs = {"Authorization": f"Bearer {tok}"}
            cid = client.post(
                "/api/v1/candidates",
                json={
                    "full_name": "Bench Candidate",
                    "current_role": "ML Engineer",
                    "years_experience": 5,
                    "skills": [{"raw_name": "Python"}, {"raw_name": "PyTorch"}, {"raw_name": "Docker"}],
                },
                headers=hdrs,
            ).json()["id"]
            jid = client.post(
                "/api/v1/jobs",
                json={
                    "title": "ML Engineer",
                    "requirements": [{"raw_skill": "Python"}, {"raw_skill": "PyTorch"}],
                },
                headers=hdrs,
            ).json()["id"]

            def _hit_api(_: int) -> tuple[float, int]:
                ts = time.perf_counter()
                r = client.post(
                    "/api/v1/matching/score",
                    json={"candidate_id": cid, "job_id": jid},
                    headers=hdrs,
                )
                return (time.perf_counter() - ts) * 1000.0, r.status_code

            with ThreadPoolExecutor(max_workers=4) as pool:
                for ms, status_code in pool.map(_hit_api, range(40)):
                    api_match_ms.append(ms)
                    if status_code != 200:
                        api_errors += 1
        get_engine().dispose()
        db_eng.dispose()

    mem_peak_mb = proc.memory_info().rss / (1024 * 1024)
    engine.shutdown()

    results: dict[str, Any] = {
        "hardware": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cpu_cores": os.cpu_count(),
            "device_used": str(engine.device),
            "cuda_available": torch.cuda.is_available(),
        },
        "loaded_models": statuses,
        "memory_mb": {
            "before_model_load": round(mem_before_mb, 1),
            "after_model_load": round(mem_after_load_mb, 1),
            "after_benchmark": round(mem_peak_mb, 1),
        },
        "cold_start_ms": cold_start_ms,
        "benchmarks": {
            "single_match_uncached": _percentiles(single_uncached_ms),
            "single_match_cached": _percentiles(single_cached_ms),
            "batch_32_match_uncached": _percentiles(batch_32_ms),
            "ranking_32_candidates": _percentiles(ranking_32_ms),
            "skill_gap_single": _percentiles(sg_ms),
            "career_path_single": _percentiles(cp_ms),
            "api_matching_score_4_threads": {
                **_percentiles(api_match_ms),
                "error_count": api_errors,
            },
        },
    }
    out = Path("artifacts/benchmark_results.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
