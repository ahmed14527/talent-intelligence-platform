"""End-to-end tests for Matching, Ranking, Skill Gaps, Career Paths, Idempotency, Concurrency, and MLOps."""

from __future__ import annotations

from pathlib import Path

from alembic import command
from alembic.config import Config as AlembicConfig
from fastapi.testclient import TestClient

from backend.tests.conftest import auth_headers, register_tenant


def test_full_ml_api_flows_idempotency_and_optimistic_concurrency(client: TestClient) -> None:
    tenant = register_tenant(
        client,
        email="lead@talent.ai",
        password="TalentPassword!123",
        full_name="Lead Recruiter",
        org_name="Talent Co",
    )
    hdrs = auth_headers(tenant["access_token"])

    # Create 2 candidates
    c1 = client.post(
        "/api/v1/candidates",
        json={
            "full_name": "Ada PyTorch",
            "current_role": "Machine Learning Engineer",
            "years_experience": 6.0,
            "summary": "Built PyTorch transformers, FastAPI inference services, and MLflow pipelines.",
            "skills": [
                {"raw_name": "Python"},
                {"raw_name": "PyTorch"},
                {"raw_name": "FastAPI"},
                {"raw_name": "Docker"},
                {"raw_name": "MLflow"},
            ],
            "education": [{"institution": "MIT", "degree": "masters", "field_of_study": "CS"}],
        },
        headers=hdrs,
    ).json()

    c2 = client.post(
        "/api/v1/candidates",
        json={
            "full_name": "Bob Frontend",
            "current_role": "Frontend Engineer",
            "years_experience": 2.0,
            "summary": "Built React and Tailwind UIs.",
            "skills": [{"raw_name": "React"}, {"raw_name": "TypeScript"}, {"raw_name": "Tailwind"}],
        },
        headers=hdrs,
    ).json()

    # Test optimistic concurrency version check on Candidate PATCH
    ok_patch = client.patch(
        f"/api/v1/candidates/{c1['id']}",
        json={"headline": "Staff ML Engineer", "expected_version": c1["version"]},
        headers=hdrs,
    )
    assert ok_patch.status_code == 200
    assert ok_patch.json()["version"] == c1["version"] + 1

    stale_patch = client.patch(
        f"/api/v1/candidates/{c1['id']}",
        json={"headline": "Stale Overwrite", "expected_version": c1["version"]},
        headers=hdrs,
    )
    assert stale_patch.status_code == 409

    # Create a Job
    job = client.post(
        "/api/v1/jobs",
        json={
            "title": "Senior Machine Learning Engineer",
            "min_experience_years": 4.0,
            "education_requirement": "bachelors",
            "description": "Design and deploy PyTorch deep learning systems.",
            "requirements": [
                {"raw_skill": "Python", "requirement_type": "required"},
                {"raw_skill": "PyTorch", "requirement_type": "required"},
                {"raw_skill": "TensorFlow", "requirement_type": "required"},
                {"raw_skill": "Docker", "requirement_type": "required"},
                {"raw_skill": "Kubernetes", "requirement_type": "preferred"},
            ],
        },
        headers=hdrs,
    ).json()

    # 1. Single Match with Idempotency-Key
    idem_hdrs = {**hdrs, "Idempotency-Key": "match-req-001"}
    m1 = client.post(
        "/api/v1/matching/score",
        json={"candidate_id": c1["id"], "job_id": job["id"]},
        headers=idem_hdrs,
    )
    assert m1.status_code == 200, m1.text
    m1_body = m1.json()
    assert 0.0 <= m1_body["calibrated_confidence"] <= 1.0
    assert "matched_required_skills" in m1_body["explanation"]

    # Exact retry returns identical cached match id
    m1_retry = client.post(
        "/api/v1/matching/score",
        json={"candidate_id": c1["id"], "job_id": job["id"]},
        headers=idem_hdrs,
    )
    assert m1_retry.status_code == 200
    assert m1_retry.json()["id"] == m1_body["id"]

    # Reusing same Idempotency-Key with DIFFERENT payload returns 409 Conflict
    m_conflict = client.post(
        "/api/v1/matching/score",
        json={"candidate_id": c2["id"], "job_id": job["id"]},
        headers=idem_hdrs,
    )
    assert m_conflict.status_code == 409

    # 2. Batch Match (sync + async Celery eager mode)
    batch_sync = client.post(
        "/api/v1/matching/batch",
        json={"job_id": job["id"], "candidate_ids": [c1["id"], c2["id"]], "async_execution": False},
        headers=hdrs,
    )
    assert batch_sync.status_code == 200
    assert len(batch_sync.json()["results"]) == 2

    batch_async = client.post(
        "/api/v1/matching/batch",
        json={"job_id": job["id"], "candidate_ids": [c1["id"], c2["id"]], "async_execution": True},
        headers=hdrs,
    )
    assert batch_async.status_code == 200
    req_id = batch_async.json()["id"]
    fetched = client.get(f"/api/v1/matching/{req_id}", headers=hdrs)
    assert fetched.status_code == 200
    assert fetched.json()["status"] == "completed"
    assert len(fetched.json()["results"]) == 2

    # 3. Ranking for job
    rank_resp = client.post(
        f"/api/v1/ranking/jobs/{job['id']}",
        json={"candidate_ids": [c1["id"], c2["id"]]},
        headers=hdrs,
    )
    assert rank_resp.status_code == 200, rank_resp.text
    ranked = rank_resp.json()["ranked_candidates"]
    assert len(ranked) == 2
    assert ranked[0]["rank_position"] == 1
    assert "req_skill_overlap" in ranked[0]["feature_contributions"]

    # 4. Skill Gap Analysis
    gap_resp = client.post(
        "/api/v1/recommendations/skill-gaps",
        json={"candidate_id": c1["id"], "job_id": job["id"]},
        headers=hdrs,
    )
    assert gap_resp.status_code == 200
    gap_body = gap_resp.json()
    assert any(item["skill"] == "tensorflow" for item in gap_body["missing_required_skills"])

    # 5. Career Path Recommendations
    cp_resp = client.post(
        "/api/v1/recommendations/career-path",
        json={"candidate_id": c1["id"], "top_k": 4},
        headers=hdrs,
    )
    assert cp_resp.status_code == 200
    cp_body = cp_resp.json()
    assert len(cp_body["recommendations"]) == 4
    assert all(r["is_hiring_probability"] is False for r in cp_body["recommendations"])

    # 6. MLOps, Overview, Health, Readiness, and Prometheus /metrics
    assert client.get("/health").status_code == 200
    assert client.get("/ready").status_code == 200
    assert "tip_http_requests_total" in client.get("/metrics").text
    assert client.get("/api/v1/ml/models", headers=hdrs).json()["total"] == 4
    assert client.get("/api/v1/ml/metrics", headers=hdrs).json()["total_inferences_logged"] >= 5
    assert client.get("/api/v1/ml/experiments", headers=hdrs).json()["total"] == 4
    overview = client.get("/api/v1/organizations/overview", headers=hdrs).json()
    assert overview["candidates_count"] == 2
    assert overview["jobs_count"] == 1


def test_alembic_upgrade_and_downgrade_migrations(tmp_path: Path, monkeypatch) -> None:
    db_url = f"sqlite:///{(tmp_path / 'alembic_test.db').as_posix()}"
    monkeypatch.setenv("DATABASE_URL", db_url)
    cfg = AlembicConfig("backend/alembic.ini")
    command.upgrade(cfg, "head")
    command.downgrade(cfg, "base")
    command.upgrade(cfg, "head")
