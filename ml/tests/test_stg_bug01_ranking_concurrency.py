"""Regression tests for STG-BUG-01: InferenceEngine.rank_candidates re-entrant ThreadPoolExecutor deadlock."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from ml.inference.engine import CandidatePayload, InferenceEngine, JobPayload


def _sample_inputs() -> tuple[list[CandidatePayload], JobPayload]:
    cands = [
        CandidatePayload(
            candidate_id=f"cand-{i}",
            current_role="Machine Learning Engineer" if i % 2 == 0 else "Backend Engineer",
            skills=["python", "pytorch", "fastapi", "docker"] if i % 2 == 0 else ["python", "sql", "postgresql"],
            years_experience=float(2 + i),
            education_level="masters" if i % 2 == 0 else "bachelors",
            summary=f"Engineer {i} building PyTorch and FastAPI systems.",
        )
        for i in range(5)
    ]
    job = JobPayload(
        job_id="job-conc-1",
        title="Senior Machine Learning Engineer",
        required_skills=["python", "pytorch", "docker"],
        preferred_skills=["fastapi"],
        min_experience_years=3.0,
        education_requirement="bachelors",
        description="Build and serve PyTorch models in production.",
    )
    return cands, job


def test_stg_bug01_concurrent_ranking_on_two_worker_executor_no_deadlock() -> None:
    """12 concurrent rank_candidates calls on a 2-worker executor must complete with zero deadlocks
    and produce identical scores/ordering/attributions to sequential execution.
    """
    cands, job = _sample_inputs()
    eng = InferenceEngine(registry_dir="models_store", device="cpu", timeout_seconds=4.0)
    eng.load_all_available()
    try:
        # Sequential baseline
        seq = eng.rank_candidates(cands, job, matching_version="v2", ranking_version="v3")
        assert len(seq["ranked_candidates"]) == 5
        seq_order = [r["candidate_id"] for r in seq["ranked_candidates"]]
        seq_scores = [r["ranking_score"] for r in seq["ranked_candidates"]]

        # 12 simultaneous ranking calls (6x the 2-worker executor capacity)
        def _call(idx: int) -> dict:
            return eng.rank_candidates(cands, job, matching_version="v2", ranking_version="v3")

        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=12) as pool:
            results = list(pool.map(_call, range(12)))
        elapsed_s = time.perf_counter() - t0

        assert elapsed_s < 4.0, f"Concurrent ranking took {elapsed_s:.2f}s (possible deadlock/starvation)"
        assert len(results) == 12
        for res in results:
            assert [r["candidate_id"] for r in res["ranked_candidates"]] == seq_order
            assert [r["ranking_score"] for r in res["ranked_candidates"]] == seq_scores
            assert all("req_skill_overlap" in r["feature_contributions"] for r in res["ranked_candidates"])
    finally:
        eng.shutdown()


def test_stg_bug01_empty_candidates_executor_saturation_and_error_propagation() -> None:
    cands, job = _sample_inputs()
    eng = InferenceEngine(registry_dir="models_store", device="cpu", timeout_seconds=4.0)
    eng.load_all_available()
    try:
        # 1. Empty candidate list
        empty = eng.rank_candidates([], job)
        assert empty["ranked_candidates"] == []

        # 2. Mixed executor saturation (8 ranking + 8 batch_match concurrently)
        def _mixed(i: int) -> int:
            if i % 2 == 0:
                out = eng.rank_candidates(cands, job, matching_version="v2", ranking_version="v3")
                return len(out["ranked_candidates"])
            out = eng.batch_match(cands, job, model_version="v2")
            return len(out["results"])

        with ThreadPoolExecutor(max_workers=16) as pool:
            counts = list(pool.map(_mixed, range(16)))
        assert counts == [5] * 16

        # 3. Upstream matching error propagates cleanly without wedging executor
        with pytest.raises(RuntimeError, match="No registered model found"):
            eng.rank_candidates(cands, job, matching_version="nonexistent_v999", ranking_version="v3")

        # Subsequent valid ranking succeeds immediately
        after_err = eng.rank_candidates(cands, job, matching_version="v2", ranking_version="v3")
        assert len(after_err["ranked_candidates"]) == 5

        # 4. Timeout / cancellation raises TimeoutError cleanly without wedging executor
        def _slow_op() -> dict[str, bool]:
            time.sleep(0.25)
            return {"ok": True}

        eng_tight = InferenceEngine(registry_dir="models_store", device="cpu", timeout_seconds=0.05)
        try:
            with pytest.raises(TimeoutError):
                eng_tight._run_with_timeout(_slow_op)
            # Subsequent fast call succeeds
            assert eng_tight._run_with_timeout(lambda: {"ok": True}) == {"ok": True}
        finally:
            eng_tight.shutdown()
    finally:
        eng.shutdown()
