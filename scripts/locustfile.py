"""Locust load testing suite for Talent Intelligence Platform API.

Usage:
    locust -f scripts/locustfile.py --host http://localhost:8000 --users 20 --spawn-rate 4 --run-time 60s --headless

Name a user class at the end to run one profile: TalentPlatformUser is the original mixed
profile (use it alone to compare with earlier results), BatchMatchingUser adds asynchronous
batches with idempotent replays, and ranking of the whole talent pool.
"""

from __future__ import annotations

import time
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


class BatchMatchingUser(TalentPlatformUser):
    """Adds Celery batches, idempotent replays, and pool-wide ranking to the original mix."""

    wait_time = between(1.0, 2.0)

    @task(3)
    def batch_until_done(self) -> None:
        if not self.candidate_ids or not self.job_id:
            return
        headers = {**self._headers, "Idempotency-Key": uuid.uuid4().hex}
        payload = {
            "job_id": self.job_id,
            "candidate_ids": self.candidate_ids,
            "async_execution": True,
        }
        url = "/api/v1/matching/batch"
        started = time.perf_counter()
        first = self.client.post(url, json=payload, headers=headers)
        if not first.ok:
            return
        batch_id = first.json()["id"]
        with self.client.post(
            url, json=payload, headers=headers, name=f"{url} [replay]", catch_response=True
        ) as replay:
            if replay.ok and replay.json()["id"] != batch_id:
                replay.failure("A replay created a second batch")

        for _ in range(30):
            time.sleep(0.5)
            with self.client.get(
                f"/api/v1/matching/{batch_id}",
                headers=self._headers,
                name="/api/v1/matching/{request_id}",
                catch_response=True,
            ) as poll:
                if not poll.ok:
                    return
                body = poll.json()
                if body["status"] == "failed":
                    poll.failure("Batch failed")
                    return
                if body["status"] == "completed":
                    if len(body["results"]) != len(self.candidate_ids):
                        poll.failure("Batch has missing or duplicate results")
                    break
        else:
            self._record_batch(started, TimeoutError("Batch not finished after 15 s"))
            return
        self._record_batch(started, None)

    def _record_batch(self, started: float, error: Exception | None) -> None:
        self.environment.events.request.fire(
            request_type="BATCH",
            name="submit to completed",
            response_time=(time.perf_counter() - started) * 1000,
            response_length=0,
            exception=error,
        )

    @task(1)
    def rank_whole_pool(self) -> None:
        if self.job_id:
            self.client.post(
                f"/api/v1/ranking/jobs/{self.job_id}",
                json={"limit": 50},
                headers=self._headers,
                name="/api/v1/ranking/jobs/{job_id} [pool]",
            )
