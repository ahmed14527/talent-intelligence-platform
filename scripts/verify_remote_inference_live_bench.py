"""Live two-process remote-inference E2E verification and latency benchmark (F-08, F-10, F-14).

Spawns two real independent OS processes:
  1. `uvicorn ml.inference.server:app --host 127.0.0.1 --port 18001`
  2. `uvicorn backend.app.main:app --host 127.0.0.1 --port 18000` with `INFERENCE_MODE=remote`

Measures real TCP/HTTP service-to-service JWT authentication, Model A/B/C/D remote inference
including `ranking:v3` (`ranking_feature_contract:v2`), unauthenticated 401 rejection on
`ml-inference`, and concurrent HTTP latency (P50/P95/P99 & RPS) on actual local hardware.
"""

from __future__ import annotations

import contextlib
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parents[1]
INF_PORT = 18001
API_PORT = 18000
SERVICE_SECRET = "live-e2e-verification-service-secret-minimum-32-chars-999"
JWT_SECRET = "live-e2e-verification-jwt-secret-minimum-32-chars-888"


def _pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return round(s[idx], 2)


def _wait_ready(url: str, timeout_s: float = 30.0) -> float:
    t0 = time.perf_counter()
    with httpx.Client(timeout=3.0) as c:
        while (time.perf_counter() - t0) < timeout_s:
            try:
                r = c.get(url)
                if r.status_code == 200:
                    return round((time.perf_counter() - t0) * 1000.0, 2)
            except httpx.HTTPError:
                pass
            time.sleep(0.25)
    raise RuntimeError(f"Service at {url} did not become ready within {timeout_s}s.")


def main() -> None:
    tmp_dir = Path(tempfile.mkdtemp(prefix="tip_live_bench_", dir=str(ROOT / "artifacts")))
    db_file = tmp_dir / "bench.db"

    base_env = os.environ.copy()
    base_env.update(
        {
            "APP_ENV": "development",
            "MODEL_REGISTRY_DIR": str(ROOT / "models_store"),
            "INFERENCE_DEVICE": "cpu",
            "INFERENCE_SERVICE_SECRET": SERVICE_SECRET,
            "INFERENCE_MODE": "remote",
            "INFERENCE_SERVICE_URL": f"http://127.0.0.1:{INF_PORT}",
            "DATABASE_URL": f"sqlite:///{db_file.as_posix()}",
            "JWT_SECRET_KEY": JWT_SECRET,
            "RATE_LIMIT_BACKEND": "memory",
            "RATE_LIMIT_PER_MINUTE": "600",
            "AUTH_RATE_LIMIT_PER_MINUTE": "100",
            "CELERY_TASK_ALWAYS_EAGER": "true",
            "CLAMAV_ENABLED": "false",
            "PYTHONPATH": str(ROOT),
        }
    )

    inf_proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "ml.inference.server:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(INF_PORT),
            "--log-level",
            "warning",
        ],
        cwd=str(ROOT),
        env=base_env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    api_proc: subprocess.Popen[bytes] | None = None

    try:
        inf_cold_start_ms = _wait_ready(f"http://127.0.0.1:{INF_PORT}/ready", timeout_s=40.0)

        # Initialize SQLite schema for benchmark DB via Alembic
        subprocess.run(
            [sys.executable, "-m", "alembic", "-c", "backend/alembic.ini", "upgrade", "head"],
            cwd=str(ROOT),
            env=base_env,
            check=True,
            capture_output=True,
        )

        api_proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "backend.app.main:app",
                "--host",
                "127.0.0.1",
                "--port",
                str(API_PORT),
                "--log-level",
                "warning",
            ],
            cwd=str(ROOT),
            env=base_env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        api_cold_start_ms = _wait_ready(f"http://127.0.0.1:{API_PORT}/ready", timeout_s=40.0)

        results: dict[str, Any] = {
            "hardware": {
                "os": platform.platform(),
                "python": platform.python_version(),
                "cpu_count": os.cpu_count(),
                "device": "cpu",
            },
            "cold_start_ms": {
                "ml_inference_ready_ms": inf_cold_start_ms,
                "backend_api_ready_ms": api_cold_start_ms,
            },
            "checks": {},
        }

        # 1. Verify direct unauthenticated call to ml-inference is rejected with 401
        with httpx.Client(base_url=f"http://127.0.0.1:{INF_PORT}", timeout=10.0) as inf_c:
            unauth = inf_c.post(
                "/v1/match/batch",
                json={
                    "candidates": [{"candidate_id": "c1", "skills": ["python"]}],
                    "job": {"job_id": "j1", "title": "Eng", "required_skills": ["python"]},
                },
            )
            assert unauth.status_code == 401, f"Expected 401 on unauthenticated inference, got {unauth.status_code}"
            results["checks"]["ml_inference_unauthenticated_401"] = {
                "status": "PASS",
                "http_status": unauth.status_code,
            }

        # 2. Live API workflows routed over TCP/HTTP to ml-inference:18001
        with httpx.Client(base_url=f"http://127.0.0.1:{API_PORT}", timeout=20.0) as api_c:
            suffix = uuid.uuid4().hex[:8]
            reg = api_c.post(
                "/api/v1/auth/register",
                json={
                    "email": f"bench-{suffix}@acme.example",
                    "password": "StrongPassword123!",
                    "full_name": "Benchmark Owner",
                    "organization_name": f"Acme Bench {suffix}",
                },
            )
            assert reg.status_code == 201, reg.text
            headers = {"Authorization": f"Bearer {reg.json()['access_token']}"}

            ml_h = api_c.get("/api/v1/ml/health", headers=headers)
            assert ml_h.status_code == 200 and ml_h.json().get("mode") == "remote", ml_h.text
            results["checks"]["backend_remote_ml_health"] = {"status": "PASS", "body": ml_h.json()}

            cands: list[str] = []
            for idx, (name, role, skills, yrs) in enumerate(
                [
                    ("Alice ML", "Senior ML Engineer", ["python", "pytorch", "docker", "sql", "nlp"], 6.0),
                    ("Bob Backend", "Backend Engineer", ["python", "fastapi", "postgresql", "redis"], 4.0),
                    ("Carol Data", "Data Scientist", ["python", "scikit-learn", "sql", "pandas"], 5.0),
                ]
            ):
                rc = api_c.post(
                    "/api/v1/candidates",
                    headers=headers,
                    json={
                        "full_name": name,
                        "email": f"c{idx}-{suffix}@example.com",
                        "current_role": role,
                        "years_experience": yrs,
                        "summary": f"Experienced {role} working with {', '.join(skills)}.",
                        "skills": [{"raw_name": s} for s in skills],
                    },
                )
                assert rc.status_code == 201, rc.text
                cands.append(rc.json()["id"])

            rj = api_c.post(
                "/api/v1/jobs",
                headers=headers,
                json={
                    "title": "Lead PyTorch ML Engineer",
                    "department": "AI",
                    "location": "Remote",
                    "min_experience_years": 4.0,
                    "education_requirement": "bachelors",
                    "description": "Build and deploy PyTorch ML systems with Python and Docker.",
                    "responsibilities": "Own production model pipelines.",
                    "requirements": [
                        {"raw_skill": "python", "requirement_type": "required"},
                        {"raw_skill": "pytorch", "requirement_type": "required"},
                        {"raw_skill": "docker", "requirement_type": "required"},
                        {"raw_skill": "nlp", "requirement_type": "preferred"},
                        {"raw_skill": "sql", "requirement_type": "preferred"},
                    ],
                },
            )
            assert rj.status_code == 201, rj.text
            job_id = rj.json()["id"]

            # Test all 4 models over real TCP remote inference
            m_resp = api_c.post(
                "/api/v1/matching/score", headers=headers, json={"candidate_id": cands[0], "job_id": job_id}
            )
            r_resp = api_c.post(
                f"/api/v1/ranking/jobs/{job_id}", headers=headers, json={"candidate_ids": cands}
            )
            g_resp = api_c.post(
                "/api/v1/recommendations/skill-gaps",
                headers=headers,
                json={"candidate_id": cands[1], "job_id": job_id},
            )
            cp_resp = api_c.post(
                "/api/v1/recommendations/career-path",
                headers=headers,
                json={"candidate_id": cands[0], "top_k": 3},
            )
            assert m_resp.status_code == 200, m_resp.text
            assert r_resp.status_code == 200, r_resp.text
            assert g_resp.status_code == 200, g_resp.text
            assert cp_resp.status_code == 200, cp_resp.text
            cp_recs = cp_resp.json().get("recommendations", [])
            assert len(cp_recs) >= 1 and all(r.get("is_hiring_probability") is False for r in cp_recs)

            results["checks"]["remote_models_abcd"] = {
                "status": "PASS",
                "matching_model_version": m_resp.json().get("model_version"),
                "ranking_model_version": r_resp.json().get("model_version"),
                "ranked_count": len(r_resp.json().get("ranked_candidates", [])),
                "skill_gap_missing": len(g_resp.json().get("missing_required_skills", [])),
                "career_path_all_is_hiring_probability_false": True,
            }

            # 3. End-to-end Backend -> Remote ML Inference warm latency (sequential to avoid SQLite write lock)
            m_lats: list[float] = []
            m_errs: list[int] = []
            t_m0 = time.perf_counter()
            for _ in range(20):
                t0 = time.perf_counter()
                r = api_c.post(
                    "/api/v1/matching/score",
                    headers=headers,
                    json={"candidate_id": cands[0], "job_id": job_id},
                )
                dt = (time.perf_counter() - t0) * 1000.0
                if r.status_code == 200:
                    m_lats.append(dt)
                else:
                    m_errs.append(r.status_code)
            m_elapsed = time.perf_counter() - t_m0

            r_lats: list[float] = []
            r_errs: list[int] = []
            t_r0 = time.perf_counter()
            for _ in range(15):
                t0 = time.perf_counter()
                r = api_c.post(
                    f"/api/v1/ranking/jobs/{job_id}",
                    headers=headers,
                    json={"candidate_ids": cands},
                )
                dt = (time.perf_counter() - t0) * 1000.0
                if r.status_code == 200:
                    r_lats.append(dt)
                else:
                    r_errs.append(r.status_code)
            r_elapsed = time.perf_counter() - t_r0

            # 4. Concurrent authenticated Remote ML Inference throughput (40x @ concurrency=8 directly on ml-inference)
            from backend.app.core.service_auth import create_inference_service_token

            svc_token = create_inference_service_token(secret=SERVICE_SECRET, ttl_seconds=120)
            svc_headers = {"Authorization": f"Bearer {svc_token}"}
            inf_payload = {
                "candidates": [
                    {
                        "candidate_id": "c1",
                        "current_role": "Senior ML Engineer",
                        "skills": ["python", "pytorch", "docker", "sql", "nlp"],
                        "years_experience": 6.0,
                        "summary": "Experienced Senior ML Engineer working with python, pytorch, docker.",
                    }
                ],
                "job": {
                    "job_id": "j1",
                    "title": "Lead PyTorch ML Engineer",
                    "required_skills": ["python", "pytorch", "docker"],
                    "preferred_skills": ["nlp", "sql"],
                    "min_experience_years": 4.0,
                    "description": "Build and deploy PyTorch ML systems with Python and Docker.",
                },
            }

            def _run_direct_inf(_: int) -> tuple[int, float]:
                with httpx.Client(base_url=f"http://127.0.0.1:{INF_PORT}", timeout=20.0) as c:
                    t0 = time.perf_counter()
                    r = c.post("/v1/match/batch", headers=svc_headers, json=inf_payload)
                    return r.status_code, (time.perf_counter() - t0) * 1000.0

            t_i0 = time.perf_counter()
            with ThreadPoolExecutor(max_workers=8) as pool:
                i_runs = list(pool.map(_run_direct_inf, range(40)))
            i_elapsed = time.perf_counter() - t_i0
            i_lats = [ms for code, ms in i_runs if code == 200]
            i_errs = [code for code, _ in i_runs if code != 200]

            results["benchmarks"] = {
                "backend_to_remote_single_match_20x": {
                    "requests": 20,
                    "concurrency": 1,
                    "success": len(m_lats),
                    "error_codes": m_errs,
                    "throughput_rps": round(len(m_lats) / max(m_elapsed, 1e-6), 2),
                    "p50_ms": _pct(m_lats, 50),
                    "p95_ms": _pct(m_lats, 95),
                    "p99_ms": _pct(m_lats, 99),
                    "mean_ms": round(statistics.mean(m_lats), 2) if m_lats else 0.0,
                },
                "backend_to_remote_ranking_3cand_15x": {
                    "requests": 15,
                    "concurrency": 1,
                    "success": len(r_lats),
                    "error_codes": r_errs,
                    "throughput_rps": round(len(r_lats) / max(r_elapsed, 1e-6), 2),
                    "p50_ms": _pct(r_lats, 50),
                    "p95_ms": _pct(r_lats, 95),
                    "p99_ms": _pct(r_lats, 99),
                    "mean_ms": round(statistics.mean(r_lats), 2) if r_lats else 0.0,
                },
                "ml_inference_authenticated_concurrent_40x_c8": {
                    "requests": 40,
                    "concurrency": 8,
                    "success": len(i_lats),
                    "error_codes": i_errs,
                    "throughput_rps": round(len(i_lats) / max(i_elapsed, 1e-6), 2),
                    "p50_ms": _pct(i_lats, 50),
                    "p95_ms": _pct(i_lats, 95),
                    "p99_ms": _pct(i_lats, 99),
                    "mean_ms": round(statistics.mean(i_lats), 2) if i_lats else 0.0,
                },
            }

        out_path = ROOT / "artifacts" / "live_remote_inference_benchmark.json"
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(json.dumps(results, indent=2))
    finally:
        if api_proc is not None:
            api_proc.terminate()
            try:
                api_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                api_proc.kill()
        inf_proc.terminate()
        try:
            inf_proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            inf_proc.kill()
        for f in tmp_dir.glob("*"):
            with contextlib.suppress(OSError):
                f.unlink()
        with contextlib.suppress(OSError):
            tmp_dir.rmdir()


if __name__ == "__main__":
    main()
