"""Locust load testing suite for Talent Intelligence Platform API.

Usage:
    locust -f scripts/locustfile.py --host http://localhost:8000 --users 20 --spawn-rate 4 --run-time 60s --headless
"""

from __future__ import annotations

import uuid

from locust import HttpUser, between, task


class TalentPlatformUser(HttpUser):
    wait_time = between(0.2, 1.0)
    token: str = ""
    candidate_ids: list[str] = []
    job_id: str = ""

    def on_start(self) -> None:
        uid = uuid.uuid4().hex[:8]
        reg = self.client.post(
            "/api/v1/auth/register",
            json={
                "email": f"load_{uid}@example.com",
                "password": "LoadTestPassword!123",
                "full_name": f"Load Tester {uid}",
                "organization_name": f"Load Org {uid}",
            },
        )
        if reg.status_code != 201:
            return
        self.token = reg.json()["access_token"]
        hdrs = {"Authorization": f"Bearer {self.token}"}

        self.candidate_ids = []
        for i in range(4):
            c = self.client.post(
                "/api/v1/candidates",
                json={
                    "full_name": f"Candidate {uid}-{i}",
                    "current_role": "Machine Learning Engineer",
                    "years_experience": 4.0 + i,
                    "skills": [{"raw_name": "Python"}, {"raw_name": "PyTorch"}, {"raw_name": "Docker"}],
                },
                headers=hdrs,
            )
            if c.status_code == 201:
                self.candidate_ids.append(c.json()["id"])

        j = self.client.post(
            "/api/v1/jobs",
            json={
                "title": "Senior Machine Learning Engineer",
                "min_experience_years": 4.0,
                "requirements": [
                    {"raw_skill": "Python", "requirement_type": "required"},
                    {"raw_skill": "PyTorch", "requirement_type": "required"},
                    {"raw_skill": "Docker", "requirement_type": "required"},
                ],
            },
            headers=hdrs,
        )
        if j.status_code == 201:
            self.job_id = j.json()["id"]

    @property
    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.token}"}

    @task(4)
    def score_single_match(self) -> None:
        if not self.candidate_ids or not self.job_id:
            return
        self.client.post(
            "/api/v1/matching/score",
            json={"candidate_id": self.candidate_ids[0], "job_id": self.job_id},
            headers=self._headers,
            name="/api/v1/matching/score",
        )

    @task(2)
    def rank_candidates(self) -> None:
        if not self.job_id:
            return
        self.client.post(
            f"/api/v1/ranking/jobs/{self.job_id}",
            json={"candidate_ids": self.candidate_ids},
            headers=self._headers,
            name="/api/v1/ranking/jobs/{job_id}",
        )

    @task(2)
    def list_candidates(self) -> None:
        self.client.get("/api/v1/candidates?limit=20", headers=self._headers)

    @task(1)
    def skill_gap_and_career_path(self) -> None:
        if not self.candidate_ids or not self.job_id:
            return
        self.client.post(
            "/api/v1/recommendations/skill-gaps",
            json={"candidate_id": self.candidate_ids[0], "job_id": self.job_id},
            headers=self._headers,
        )
        self.client.post(
            "/api/v1/recommendations/career-path",
            json={"candidate_id": self.candidate_ids[0], "top_k": 5},
            headers=self._headers,
        )
