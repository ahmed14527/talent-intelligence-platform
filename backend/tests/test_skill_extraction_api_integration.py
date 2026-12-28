"""Backend API integration tests for job requirement segmentation, >160-char requirements,
CV multi-section skill extraction, required/preferred separation, and end-to-end matching.
"""

from __future__ import annotations

from fastapi.testclient import TestClient


def _register_owner(client: TestClient, email: str, org_name: str) -> dict[str, str]:
    resp = client.post(
        "/api/v1/auth/register",
        json={
            "email": email,
            "password": "StrongPassword!2026",
            "full_name": "Hiring Lead",
            "organization_name": org_name,
        },
    )
    assert resp.status_code == 201, resp.text
    return {"Authorization": f"Bearer {resp.json()['access_token']}"}


def test_api_segments_descriptive_and_over_160_char_job_requirements_and_matches_end_to_end(
    client: TestClient,
) -> None:
    headers = _register_owner(client, "skill-fix@acme.example", "Acme AI Labs")

    # 1. Create candidate whose skills span explicit list, summary, and professional experience
    cand_resp = client.post(
        "/api/v1/candidates",
        headers=headers,
        json={
            "full_name": "Nadia AI Engineer",
            "email": "nadia@example.com",
            "current_role": "Machine Learning Engineer",
            "years_experience": 4.0,
            "summary": "ML Engineer specializing in Deep Learning, Transformers, and RAG pipelines.",
            "skills": [
                {"raw_name": "Strong proficiency in Python. Experience with PyTorch"},
                {"raw_name": "Python"},  # duplicate across entries
            ],
            "experiences": [
                {
                    "title": "AI Backend Engineer",
                    "company": "TechCo",
                    "duration_months": 36,
                    "description": "Built FastAPI inference services with PostgreSQL and Redis caching.",
                }
            ],
            "education": [
                {
                    "institution": "Cairo University",
                    "degree": "bachelors",
                    "field_of_study": "Computer Science",
                }
            ],
        },
    )
    assert cand_resp.status_code == 201, cand_resp.text
    cand = cand_resp.json()
    cand_norms = [s["normalized_name"] for s in cand["skills"]]
    # Deduplicated canonical skills extracted from explicit list + summary + experience
    assert len(cand_norms) == len(set(cand_norms))
    assert {
        "python",
        "pytorch",
        "deep_learning",
        "information_retrieval",
        "fastapi",
        "postgresql",
        "redis",
    }.issubset(set(cand_norms))
    assert not any("strong_proficiency" in s for s in cand_norms)

    # 2. Create job with descriptive multi-skill requirement > 160 characters AND separate preferred skills
    long_req = (
        "Strong proficiency in Python. Experience with PyTorch. Knowledge of Transformers and "
        "hands-on experience building production FastAPI services with PostgreSQL and Redis. "
        "Bachelor's degree in Computer Science. Fluent in English and Arabic."
    )
    assert len(long_req) > 160

    job_resp = client.post(
        "/api/v1/jobs",
        headers=headers,
        json={
            "title": "Machine Learning Engineer",
            "min_experience_years": 3.0,
            "education_requirement": "bachelors",
            "description": long_req,
            "requirements": [
                {"raw_skill": long_req, "requirement_type": "required", "weight": 1.5},
                {"raw_skill": "Nice to have: Docker and Kubernetes", "requirement_type": "preferred", "weight": 0.8},
            ],
        },
    )
    assert job_resp.status_code == 201, job_resp.text
    job = job_resp.json()

    req_skills = {r["normalized_skill"] for r in job["requirements"] if r["requirement_type"] == "required"}
    pref_skills = {r["normalized_skill"] for r in job["requirements"] if r["requirement_type"] == "preferred"}

    assert {"python", "pytorch", "deep_learning", "fastapi", "postgresql", "redis"}.issubset(req_skills)
    assert pref_skills == {"docker", "kubernetes"}
    assert req_skills.isdisjoint(pref_skills)
    assert not any("strong_proficiency" in s or "english" in s or "arabic" in s for s in req_skills | pref_skills)
    assert all(len(r["raw_skill"]) <= 160 for r in job["requirements"])

    # 3. End-to-end semantic matching & ranking through API
    match_resp = client.post(
        "/api/v1/matching/score",
        headers=headers,
        json={"candidate_id": cand["id"], "job_id": job["id"]},
    )
    assert match_resp.status_code == 200, match_resp.text
    m_exp = match_resp.json()["explanation"]
    assert {"python", "pytorch", "deep_learning", "fastapi", "postgresql", "redis"}.issubset(
        set(m_exp["matched_required_skills"])
    )
    assert m_exp["missing_required_skills"] == []
    assert "strong_proficiency" not in m_exp["summary"]

    rank_resp = client.post(
        f"/api/v1/ranking/jobs/{job['id']}",
        headers=headers,
        json={"candidate_ids": [cand["id"]]},
    )
    assert rank_resp.status_code == 200, rank_resp.text
    ranked = rank_resp.json()["ranked_candidates"][0]
    assert ranked["explanation"]["missing_required_skills"] == []
    assert "python" in ranked["explanation"]["matched_required_skills"]
    assert "pytorch" in ranked["explanation"]["matched_required_skills"]

    # 4. Also verify Job with ONLY description (no requirements array) parses mixed Arabic/English JD
    arabic_job_resp = client.post(
        "/api/v1/jobs",
        headers=headers,
        json={
            "title": "Senior AI Engineer",
            "min_experience_years": 3.0,
            "description": "خبرة قوية في Python و PyTorch. يفضل: Docker.",
            "requirements": [],
        },
    )
    assert arabic_job_resp.status_code == 201, arabic_job_resp.text
    aj = arabic_job_resp.json()
    aj_req = {r["normalized_skill"] for r in aj["requirements"] if r["requirement_type"] == "required"}
    aj_pref = {r["normalized_skill"] for r in aj["requirements"] if r["requirement_type"] == "preferred"}
    assert aj_req == {"python", "pytorch"}
    assert aj_pref == {"docker"}
