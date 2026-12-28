"""Live Celery failure drill against a disposable Compose stack.

  1. Inference outage: the batch is retried with backoff and completes after recovery.
  2. Worker SIGKILL while a task is in flight: the broker redelivers it and it completes.
  3. Every batch ends with exactly one stored result per candidate.

COMPOSE_PROJECT_NAME / COMPOSE_FILE select the stack; E2E_BASE_URL is its public address. This
stops containers, so never point it at a shared environment. Redelivery waits for
CELERY_VISIBILITY_TIMEOUT_SECONDS (180 by default); lower it on the stack for a quicker drill.
"""

from __future__ import annotations

import os
import subprocess
import time
import uuid

import httpx

BASE_URL = os.getenv("E2E_BASE_URL", "http://127.0.0.1:8080")
CANDIDATES = 5


def compose(*args: str) -> str:
    result = subprocess.run(
        ["docker", "compose", *args], check=True, capture_output=True, text=True, encoding="utf-8"
    )
    return result.stdout


def wait_for(client: httpx.Client, batch_id: str, done: tuple[str, ...], timeout: float) -> dict:
    deadline = time.monotonic() + timeout
    while True:
        body = client.get(f"/api/v1/matching/{batch_id}").json()
        if body.get("status") in done:
            return body
        if time.monotonic() > deadline:
            raise AssertionError(f"Batch still {body.get('status')} after {timeout:.0f}s")
        time.sleep(1)


def main() -> None:
    uid = uuid.uuid4().hex[:8]
    with httpx.Client(base_url=BASE_URL, timeout=30) as client:
        reg = client.post(
            "/api/v1/auth/register",
            json={
                "email": f"drill-{uid}@example.com",
                "password": f"Drill-{uuid.uuid4().hex}",
                "full_name": "Drill",
                "organization_name": f"Drill {uid}",
            },
        )
        reg.raise_for_status()
        client.headers["Authorization"] = f"Bearer {reg.json()['access_token']}"
        skills = [{"raw_name": "Python"}]
        ids = [
            client.post(
                "/api/v1/candidates", json={"full_name": f"Drill {i}", "skills": skills}
            ).json()["id"]
            for i in range(CANDIDATES)
        ]
        job = client.post(
            "/api/v1/jobs", json={"title": "Drill", "requirements": [{"raw_skill": "Python"}]}
        ).json()["id"]

        def submit() -> str:
            resp = client.post(
                "/api/v1/matching/batch",
                json={"job_id": job, "candidate_ids": ids, "async_execution": True},
                headers={"Idempotency-Key": uuid.uuid4().hex},
            )
            resp.raise_for_status()
            return str(resp.json()["id"])

        def check(batch_id: str, started: float, label: str) -> None:
            body = wait_for(client, batch_id, ("completed", "failed"), 300)
            assert body["status"] == "completed", body
            stored = [r["candidate_id"] for r in body["results"]]
            assert sorted(stored) == sorted(ids), f"Expected one result per candidate: {stored}"
            print(f"PASS {label}: completed {time.monotonic() - started:.1f}s after recovery")

        compose("stop", "--timeout", "1", "ml-inference")
        try:
            batch = submit()
            time.sleep(6)
            body = client.get(f"/api/v1/matching/{batch}").json()
            assert body["status"] in ("pending", "running"), f"Outage was not retried: {body}"
        finally:
            compose("start", "ml-inference")
        check(batch, time.monotonic(), "inference outage")

        # A frozen inference service keeps the task in flight while its worker is killed
        compose("up", "-d", "--wait", "--no-recreate", "ml-inference")
        compose("pause", "ml-inference")
        try:
            batch = submit()
            wait_for(client, batch, ("running",), 20)
            compose("kill", "--signal", "SIGKILL", "celery-worker")
        finally:
            compose("unpause", "ml-inference")
        body = client.get(f"/api/v1/matching/{batch}").json()
        assert body["status"] == "running", f"Worker was not killed mid-task: {body}"
        compose("up", "-d", "--no-deps", "--no-recreate", "celery-worker")
        check(batch, time.monotonic(), "worker SIGKILL")


if __name__ == "__main__":
    main()
