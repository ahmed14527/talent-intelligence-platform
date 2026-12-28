"""Regression tests: uploads, erasure, idempotency, ranking pool, worker retries, maintenance."""

from __future__ import annotations

import io
import os
import time
import uuid
import zipfile
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from celery.exceptions import Retry
from fastapi.testclient import TestClient
from sqlalchemy import func, select, update

from backend.app.core.config import get_settings
from backend.app.database.session import get_session_factory
from backend.app.models import (
    Candidate,
    IdempotencyKey,
    MatchingRequest,
    MatchingResult,
    Recommendation,
)
from backend.app.workers import maintenance, tasks
from backend.tests.conftest import auth_headers, register_tenant
from ml.inference.errors import InferenceUnavailableError


@pytest.fixture()
def tenant(client: TestClient) -> dict[str, Any]:
    reg = register_tenant(
        client,
        email="lead@integrity.ai",
        password="Password!12345",
        full_name="Lead",
        org_name="Integrity Org",
    )
    return {**reg, "hdrs": auth_headers(reg["access_token"])}


def _candidate(client: TestClient, tenant: dict, name: str = "Ada", **extra: Any) -> dict:
    resp = client.post(
        "/api/v1/candidates",
        json={"full_name": name, "skills": [{"raw_name": "Python"}], **extra},
        headers=tenant["hdrs"],
    )
    assert resp.status_code == 201, resp.text
    return resp.json()


def _job(client: TestClient, tenant: dict, **extra: Any) -> dict:
    resp = client.post(
        "/api/v1/jobs",
        json={
            "title": "ML Engineer",
            "requirements": [{"raw_skill": "Python", "requirement_type": "required"}],
            **extra,
        },
        headers=tenant["hdrs"],
    )
    assert resp.status_code == 201, resp.text
    return resp.json()


def _upload(client: TestClient, tenant: dict, cid: str, name: str, content: bytes) -> Any:
    return client.post(
        f"/api/v1/candidates/{cid}/resume", files={"file": (name, content)}, headers=tenant["hdrs"]
    )


def _stored_files(tmp_path: Path) -> list[Path]:
    root = tmp_path / "uploads"
    return [p for p in root.rglob("*") if p.is_file()] if root.exists() else []


def _docx(document_xml: bytes) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("word/document.xml", document_xml)
    return buf.getvalue()


# --- uploads ---------------------------------------------------------------------------------


def test_replacing_a_resume_deletes_the_previous_file(
    client: TestClient, tenant: dict, tmp_path: Path
) -> None:
    cid = _candidate(client, tenant)["id"]
    assert _upload(client, tenant, cid, "a.txt", b"Python developer").status_code == 200
    assert _upload(client, tenant, cid, "b.txt", b"Python and Docker developer").status_code == 200
    files = _stored_files(tmp_path)
    assert len(files) == 1
    assert files[0].read_bytes() == b"Python and Docker developer"


def test_failed_commit_leaves_no_orphaned_resume(
    client: TestClient, tenant: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from backend.app.services.talent_service import CandidateService

    cid = _candidate(client, tenant)["id"]

    def broken(*_a: Any, **_k: Any) -> None:
        raise RuntimeError("database went away")

    monkeypatch.setattr(CandidateService, "_apply_parsed_resume", broken)
    assert _upload_raises(client, tenant, cid)
    assert _stored_files(tmp_path) == []


def _upload_raises(client: TestClient, tenant: dict, cid: str) -> bool:
    return bool(_upload(client, tenant, cid, "a.txt", b"Python developer").status_code == 500)


@pytest.mark.parametrize(
    "xml",
    [
        b"<!--" + b" " * 5000 + b"--><!DOCTYPE d [<!ENTITY a 'x'>]><d>&a;</d>",
        "<?xml version='1.0' encoding='UTF-16'?><!DOCTYPE d [<!ENTITY a 'x'>]><d>&a;</d>".encode(
            "utf-16"
        ),
    ],
    ids=["after-long-comment", "utf-16"],
)
def test_docx_doctype_is_rejected_however_it_is_hidden(
    client: TestClient, tenant: dict, xml: bytes
) -> None:
    cid = _candidate(client, tenant)["id"]
    resp = _upload(client, tenant, cid, "cv.docx", _docx(xml))
    assert resp.status_code == 422
    assert "DOCTYPE" in resp.text


@pytest.mark.parametrize(
    ("name", "content"),
    [
        ("cv.pdf", b"%PDF-1.7\n1 0 obj << /Type /Catalog /Pages 9 0 R >>\ntrailer << /Root 1 0 R >>"),
        ("cv.docx", _docx(b"<d>" + b"text " * 500 + b"</d>")[:120] + b"\x00" * 200),
        ("cv.docx", b"PK\x03\x04 truncated"),
    ],
    ids=["pdf-broken-page-tree", "docx-corrupt-entry", "docx-truncated"],
)
def test_corrupt_documents_are_client_errors(
    client: TestClient, tenant: dict, name: str, content: bytes
) -> None:
    cid = _candidate(client, tenant)["id"]
    assert _upload(client, tenant, cid, name, content).status_code == 422


# --- erasure ---------------------------------------------------------------------------------


def test_anonymize_scrubs_recommendations_cached_responses_and_file(
    client: TestClient, tenant: dict, tmp_path: Path
) -> None:
    cid = _candidate(client, tenant)["id"]
    jid = _job(client, tenant)["id"]
    _upload(client, tenant, cid, "cv.txt", b"Python developer")
    body = {"candidate_id": cid, "job_id": jid}
    client.post(
        "/api/v1/matching/score", json=body, headers={**tenant["hdrs"], "Idempotency-Key": "erase-1"}
    )
    client.post("/api/v1/recommendations/skill-gaps", json=body, headers=tenant["hdrs"])

    assert client.delete(f"/api/v1/candidates/{cid}", headers=tenant["hdrs"]).status_code == 200

    assert _stored_files(tmp_path) == []
    with get_session_factory()() as db:
        assert db.scalar(select(func.count(IdempotencyKey.id))) == 0
        recs = db.scalars(select(Recommendation)).all()
        assert [r.payload_json for r in recs] == [{"anonymized": True}]
    assert _upload(client, tenant, cid, "cv.txt", b"Python developer").status_code == 409


# --- request validation ----------------------------------------------------------------------


def test_patch_null_on_required_columns_is_a_validation_error(
    client: TestClient, tenant: dict
) -> None:
    cid = _candidate(client, tenant)["id"]
    jid = _job(client, tenant)["id"]
    for url, field in (
        (f"/api/v1/candidates/{cid}", "full_name"),
        (f"/api/v1/jobs/{jid}", "title"),
        ("/api/v1/organizations/current", "name"),
    ):
        assert client.patch(url, json={field: None}, headers=tenant["hdrs"]).status_code == 422
    cleared = client.patch(
        f"/api/v1/candidates/{cid}", json={"headline": None}, headers=tenant["hdrs"]
    )
    assert cleared.status_code == 200


def test_search_treats_like_wildcards_literally(client: TestClient, tenant: dict) -> None:
    _candidate(client, tenant, "Percent 100% Match")
    _candidate(client, tenant, "Plain Name")
    found = client.get("/api/v1/candidates?search=%25", headers=tenant["hdrs"]).json()
    assert [c["full_name"] for c in found["items"]] == ["Percent 100% Match"]
    assert client.get("/api/v1/candidates?search=_", headers=tenant["hdrs"]).json()["total"] == 0


def test_unknown_model_version_is_not_reported_as_an_outage(
    client: TestClient, tenant: dict
) -> None:
    body = {
        "candidate_id": _candidate(client, tenant)["id"],
        "job_id": _job(client, tenant)["id"],
        "model_version": "v999",
    }
    resp = client.post("/api/v1/matching/score", json=body, headers=tenant["hdrs"])
    assert resp.status_code == 404
    assert "ml.training" not in resp.text


def test_model_api_does_not_expose_server_paths(client: TestClient, tenant: dict) -> None:
    items = client.get("/api/v1/ml/models", headers=tenant["hdrs"]).json()["items"]
    assert {i["artifact_dir"] for i in items} == {f"{i['model_name']}/{i['version']}" for i in items}


# --- idempotency -----------------------------------------------------------------------------


def test_abandoned_idempotency_reservation_can_be_retried(client: TestClient, tenant: dict) -> None:
    body = {"candidate_id": _candidate(client, tenant)["id"], "job_id": _job(client, tenant)["id"]}
    hdrs = {**tenant["hdrs"], "Idempotency-Key": "crash-1"}
    assert client.post("/api/v1/matching/score", json=body, headers=hdrs).status_code == 200

    def set_processing(age_seconds: int) -> None:
        with get_session_factory()() as db:
            db.execute(
                update(IdempotencyKey).values(
                    status="processing",
                    created_at=datetime.now(UTC) - timedelta(seconds=age_seconds),
                )
            )
            db.commit()

    set_processing(10)
    assert client.post("/api/v1/matching/score", json=body, headers=hdrs).status_code == 409
    set_processing(3600)
    assert client.post("/api/v1/matching/score", json=body, headers=hdrs).status_code == 200


def test_result_and_idempotent_response_commit_atomically(
    client: TestClient, tenant: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    from backend.app.services.intelligence_service import IntelligenceService

    body = {"candidate_id": _candidate(client, tenant)["id"], "job_id": _job(client, tenant)["id"]}
    hdrs = {**tenant["hdrs"], "Idempotency-Key": "atomic-1"}

    def crash(*_a: Any, **_k: Any) -> None:
        raise RuntimeError("crash before the key is completed")

    with monkeypatch.context() as patch:
        patch.setattr(IntelligenceService, "complete_idempotency", crash)
        assert client.post("/api/v1/matching/score", json=body, headers=hdrs).status_code == 500
    assert client.post("/api/v1/matching/score", json=body, headers=hdrs).status_code == 200
    with get_session_factory()() as db:
        assert db.scalar(select(func.count(MatchingResult.id))) == 1


def test_overlong_idempotency_key_is_rejected(client: TestClient, tenant: dict) -> None:
    body = {"candidate_id": str(uuid.uuid4()), "job_id": str(uuid.uuid4())}
    resp = client.post(
        "/api/v1/matching/score",
        json=body,
        headers={**tenant["hdrs"], "Idempotency-Key": "k" * 129},
    )
    assert resp.status_code == 422


# --- ranking ---------------------------------------------------------------------------------


def test_ranking_limit_truncates_output_not_the_scored_pool(
    client: TestClient, tenant: dict
) -> None:
    job = _job(client, tenant, requirements=[{"raw_skill": s} for s in ("Python", "PyTorch", "Docker")])
    skills = [{"raw_name": s} for s in ("Python", "PyTorch", "Docker")]
    ids = [_candidate(client, tenant, "Strong but oldest", skills=skills, years_experience=8)["id"]]
    ids += [
        _candidate(client, tenant, f"Weak {i}", skills=[{"raw_name": "Photoshop"}])["id"]
        for i in range(4)
    ]
    url = f"/api/v1/ranking/jobs/{job['id']}"
    full = client.post(url, json={"limit": 25}, headers=tenant["hdrs"]).json()
    top = client.post(url, json={"limit": 1}, headers=tenant["hdrs"]).json()
    picked = client.post(url, json={"limit": 1, "candidate_ids": ids[::-1]}, headers=tenant["hdrs"])
    assert len(top["ranked_candidates"]) == 1
    best = full["ranked_candidates"][0]["candidate_id"]
    assert top["ranked_candidates"][0]["candidate_id"] == best
    assert picked.json()["ranked_candidates"][0]["candidate_id"] == best
    assert (top["candidates_scored"], top["candidates_eligible"]) == (5, 5)


# --- worker ----------------------------------------------------------------------------------


def _pending_request(client: TestClient, tenant: dict) -> tuple[str, str, str]:
    cid, jid = _candidate(client, tenant)["id"], _job(client, tenant)["id"]
    with get_session_factory()() as db:
        row = MatchingRequest(
            organization_id=uuid.UUID(tenant["organization_id"]),
            job_id=uuid.UUID(jid),
            model_version="active",
            request_type="batch",
            status="pending",
        )
        db.add(row)
        db.commit()
        return str(row.id), jid, cid


class _FailingEngine:
    def __init__(self, exc: Exception) -> None:
        self.exc = exc

    def batch_match(self, *_a: Any, **_k: Any) -> dict:
        raise self.exc


def _run(tenant: dict, ids: tuple[str, str, str], retries: int) -> dict:
    task = tasks.run_batch_matching_task
    task.push_request(retries=retries, called_directly=False, is_eager=False, id="t")
    try:
        return task.run(ids[0], tenant["organization_id"], ids[1], [ids[2]], None)
    finally:
        task.pop_request()


def _status(request_id: str) -> tuple[str, str | None]:
    with get_session_factory()() as db:
        row = db.get(MatchingRequest, uuid.UUID(request_id))
        assert row is not None
        return row.status, row.error_message


def test_transient_failure_is_retried_then_failed_with_a_safe_message(
    client: TestClient, tenant: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    ids = _pending_request(client, tenant)
    engine = _FailingEngine(InferenceUnavailableError("http://ml-inference:8001 refused"))
    monkeypatch.setattr(tasks, "_worker_engine", engine)
    scheduled: list[dict] = []

    def fake_retry(**kwargs: Any) -> Retry:
        scheduled.append(kwargs)
        return Retry()

    monkeypatch.setattr(tasks.run_batch_matching_task, "retry", fake_retry)
    with pytest.raises(Retry):
        _run(tenant, ids, retries=0)
    assert _status(ids[0]) == ("pending", None)
    assert 5 <= scheduled[0]["countdown"] <= 10

    assert _run(tenant, ids, retries=3)["status"] == "failed"
    status, message = _status(ids[0])
    assert status == "failed"
    assert message is not None and "ml-inference" not in message


def test_permanent_failure_is_not_retried_and_hides_internals(
    client: TestClient, tenant: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    ids = _pending_request(client, tenant)
    monkeypatch.setattr(tasks, "_worker_engine", _FailingEngine(ValueError("/srv/internal/path")))
    assert _run(tenant, ids, retries=0)["status"] == "failed"
    assert _status(ids[0]) == ("failed", "Matching failed because of an internal error.")


def test_retry_delay_stays_far_below_the_visibility_timeout() -> None:
    limit = get_settings().celery_visibility_timeout_seconds
    assert all(tasks.retry_delay_seconds(a) <= 60 < limit / 2 for a in range(10))


# --- maintenance -----------------------------------------------------------------------------


def test_stale_requests_are_failed_and_fresh_ones_kept(client: TestClient, tenant: dict) -> None:
    stale, fresh = _pending_request(client, tenant)[0], _pending_request(client, tenant)[0]
    with get_session_factory()() as db:
        db.execute(
            update(MatchingRequest)
            .where(MatchingRequest.id == uuid.UUID(stale))
            .values(updated_at=datetime.now(UTC) - timedelta(hours=2))
        )
        db.commit()
    assert maintenance.fail_stale_matching_requests() == 1
    assert _status(stale)[0] == "failed"
    assert _status(fresh)[0] == "pending"


def test_orphan_sweep_removes_only_old_unreferenced_uploads(
    client: TestClient, tenant: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cid = _candidate(client, tenant)["id"]
    _upload(client, tenant, cid, "cv.txt", b"Python developer")
    referenced = _stored_files(tmp_path)[0]
    old, recent = referenced.with_name("old.txt"), referenced.with_name("recent.txt")
    unrelated = tmp_path / "uploads" / "not-an-org" / "keep.txt"
    unrelated.parent.mkdir()
    for path in (old, recent, unrelated):
        path.write_text("x")
    past = time.time() - 7200
    for path in (old, referenced, unrelated):
        os.utime(path, (past, past))
    cfg = get_settings().model_copy(update={"upload_storage_dir": tmp_path / "uploads"})
    monkeypatch.setattr(maintenance, "get_settings", lambda: cfg)

    assert maintenance.purge_orphaned_uploads() == 1
    assert not old.exists()
    assert referenced.exists() and recent.exists() and unrelated.exists()


def test_expired_records_are_purged(client: TestClient, tenant: dict) -> None:
    with get_session_factory()() as db:
        for key, age in (("old", 100), ("new", 1)):
            db.add(
                IdempotencyKey(
                    organization_id=uuid.UUID(tenant["organization_id"]),
                    key=key,
                    endpoint="/x",
                    request_hash="h",
                    created_at=datetime.now(UTC) - timedelta(hours=age),
                )
            )
        db.commit()
    assert maintenance.purge_expired_records()["idempotency_keys"] == 1
    with get_session_factory()() as db:
        assert db.scalars(select(IdempotencyKey.key)).all() == ["new"]
        assert db.scalar(select(func.count(Candidate.id))) == 0
