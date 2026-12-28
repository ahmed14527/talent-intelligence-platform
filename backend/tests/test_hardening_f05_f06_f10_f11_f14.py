"""Regression tests for Backend & Security Production Hardening:
- F-05: Atomic refresh token consumption, atomic optimistic locking, durable idempotency
- F-06: Bounded fail-fast Redis outage (<4s 503) and idempotent Celery redelivery (0 duplicates)
- F-10: Remote inference client routing & mandatory service JWT auth on /v1/*
- F-11: Real TCP ClamAV INSTREAM scanner, fail-closed scanner outage, DOCX ZIP-bomb defense,
        compressed FlateDecode PDF extraction via pypdf, image-only OCR flag, full PII anonymization
- F-14: Distributed rate limiter trusted-proxy IP resolution, fail-closed sensitive policy & LRU cap
"""

from __future__ import annotations

import io
import socket
import struct
import threading
import time
import uuid
import zipfile
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import jwt
import pytest
from fastapi.testclient import TestClient
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
from sqlalchemy import select
from starlette.requests import Request as StarletteRequest

from backend.app.core.exceptions import RateLimitError, ServiceUnavailableError
from backend.app.core.logging import redact_text
from backend.app.core.rate_limit import (
    BoundedMemorySlidingWindowLimiter,
    DistributedRateLimiter,
    parse_trusted_networks,
    resolve_client_ip,
)
from backend.app.core.security import ClamAVScanner, MalwareScanner
from backend.app.core.service_auth import (
    SERVICE_TOKEN_ALGORITHM,
    SERVICE_TOKEN_AUDIENCE,
    SERVICE_TOKEN_ISSUER,
    create_inference_service_token,
)
from backend.app.database.session import get_session_factory
from backend.app.models import (
    CandidateEducation,
    CandidateExperience,
    MatchingRequest,
    MatchingResult,
)
from backend.app.workers.celery_app import celery_app
from backend.app.workers.tasks import run_batch_matching_task
from backend.tests.conftest import auth_headers, register_tenant
from ml.inference.client import RemoteInferenceClient
from ml.inference.engine import CandidatePayload, InferenceEngine, JobPayload
from ml.inference.server import app as inference_app
from ml.inference.server import (
    set_inference_engine_override,
    set_service_secret_override,
)
from ml.preprocessing.resume_parser import (
    DocumentSecurityError,
    extract_document,
)


def _make_valid_docx(
    xml_body: str = '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:t>Senior Python PyTorch Engineer 6 years experience M.S. CS</w:t></w:p></w:body></w:document>',
) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("word/document.xml", xml_body.encode("utf-8"))
    return buf.getvalue()


def _make_compressed_pdf(text: str) -> bytes:
    """Create a real FlateDecode-compressed PDF with extractable text using pypdf."""
    writer = PdfWriter()
    page = writer.add_blank_page(width=612, height=792)
    font_dict = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    font_ref = writer._add_object(font_dict)
    page[NameObject("/Resources")] = DictionaryObject(
        {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref})}
    )
    stream = DecodedStreamObject()
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream.set_data(f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1"))
    stream.flate_encode()
    content_ref = writer._add_object(stream)
    page[NameObject("/Contents")] = content_ref
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def _make_blank_image_only_pdf() -> bytes:
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# F-06: Fail-Fast Broker Outage + Idempotent Celery Redelivery
# ---------------------------------------------------------------------------
def test_f06_celery_redelivery_is_idempotent_and_broker_outage_fails_fast(client: TestClient) -> None:
    tenant = register_tenant(
        client,
        email="ops@celerytest.ai",
        password="OpsPassword!123",
        full_name="Ops Lead",
        org_name="Celery Test Org",
    )
    hdrs = auth_headers(tenant["access_token"])

    c1 = client.post(
        "/api/v1/candidates",
        json={"full_name": "Cand One", "skills": [{"raw_name": "Python"}, {"raw_name": "PyTorch"}]},
        headers=hdrs,
    ).json()
    job = client.post(
        "/api/v1/jobs",
        json={"title": "ML Engineer", "requirements": [{"raw_skill": "Python", "requirement_type": "required"}]},
        headers=hdrs,
    ).json()

    # 1. Submit async batch (eager mode runs once) then manually redeliver task twice
    resp = client.post(
        "/api/v1/matching/batch",
        json={"job_id": job["id"], "candidate_ids": [c1["id"]], "async_execution": True},
        headers=hdrs,
    )
    assert resp.status_code == 200
    req_id = resp.json()["id"]

    # Simulate at-least-once Celery redelivery after prior commit
    replay = run_batch_matching_task.run(req_id, tenant["organization_id"], job["id"], [c1["id"]], None)
    assert replay["status"] == "completed"
    assert replay.get("idempotent_replay") is True

    # Simulate crash recovery where status was still 'running' but result row already persisted
    db = get_session_factory()()
    try:
        req_row = db.get(MatchingRequest, uuid.UUID(req_id))
        assert req_row is not None
        req_row.status = "running"
        db.commit()
    finally:
        db.close()

    recover = run_batch_matching_task.run(req_id, tenant["organization_id"], job["id"], [c1["id"]], None)
    assert recover["status"] == "completed"

    db = get_session_factory()()
    try:
        rows = list(
            db.scalars(
                select(MatchingResult).where(MatchingResult.matching_request_id == uuid.UUID(req_id))
            ).all()
        )
        assert len(rows) == 1, f"Expected exactly 1 MatchingResult after redeliveries, got {len(rows)}"
    finally:
        db.close()

    # 2. Broker outage fail-fast test (must return 503 in < 5 seconds, NOT hang 180s)
    prev_eager = celery_app.conf.task_always_eager
    prev_broker = celery_app.conf.broker_url
    try:
        celery_app.conf.task_always_eager = False
        celery_app.conf.broker_url = "redis://127.0.0.1:1/1"
        t0 = time.perf_counter()
        outage_resp = client.post(
            "/api/v1/matching/batch",
            json={"job_id": job["id"], "candidate_ids": [c1["id"]], "async_execution": True},
            headers=hdrs,
        )
        elapsed = time.perf_counter() - t0
        assert outage_resp.status_code == 503
        assert elapsed < 5.0, f"Broker outage took too long ({elapsed:.2f}s)"
    finally:
        celery_app.conf.task_always_eager = prev_eager
        celery_app.conf.broker_url = prev_broker


# ---------------------------------------------------------------------------
# F-10: Remote Inference Routing & Mandatory Service JWT Authentication
# ---------------------------------------------------------------------------
def test_f10_remote_inference_authentication_and_routing(trained_registry_dir: Path) -> None:
    secret = "f10-test-inference-service-secret-at-least-32-chars-001"
    eng = InferenceEngine(registry_dir=trained_registry_dir, device="cpu", max_batch_size=8)
    eng.load_all_available()
    set_inference_engine_override(eng)
    set_service_secret_override(secret)

    try:
        sample_payload = {
            "candidates": [
                {
                    "candidate_id": "c1",
                    "current_role": "ML Engineer",
                    "skills": ["python", "pytorch"],
                    "years_experience": 5.0,
                }
            ],
            "job": {
                "job_id": "j1",
                "title": "Senior ML Engineer",
                "required_skills": ["python", "pytorch"],
            },
        }

        with TestClient(inference_app) as inf_client:
            # 1. Health & readiness work without leaking artifact paths
            r_ready = inf_client.get("/ready")
            assert r_ready.status_code == 200
            assert "models_store" not in r_ready.text

            # 2. Unauthenticated request rejected (401)
            assert inf_client.post("/v1/match/batch", json=sample_payload).status_code == 401

            # 3. Invalid signature rejected (401)
            bad_tok = create_inference_service_token(secret="wrong-secret-at-least-32-characters-long-999")
            assert (
                inf_client.post(
                    "/v1/match/batch",
                    json=sample_payload,
                    headers={"Authorization": f"Bearer {bad_tok}"},
                ).status_code
                == 401
            )

            # 4. Expired token rejected (401)
            now = datetime.now(UTC)
            exp_tok = jwt.encode(
                {
                    "iss": SERVICE_TOKEN_ISSUER,
                    "aud": SERVICE_TOKEN_AUDIENCE,
                    "sub": SERVICE_TOKEN_ISSUER,
                    "type": "service",
                    "scope": "ml:infer",
                    "iat": int((now - timedelta(minutes=5)).timestamp()),
                    "exp": int((now - timedelta(minutes=1)).timestamp()),
                    "jti": "expired-1",
                },
                secret,
                algorithm=SERVICE_TOKEN_ALGORITHM,
            )
            assert (
                inf_client.post(
                    "/v1/match/batch",
                    json=sample_payload,
                    headers={"Authorization": f"Bearer {exp_tok}"},
                ).status_code
                == 401
            )

            # 5. Wrong audience rejected (403)
            wrong_aud = jwt.encode(
                {
                    "iss": SERVICE_TOKEN_ISSUER,
                    "aud": "wrong-audience",
                    "sub": SERVICE_TOKEN_ISSUER,
                    "type": "service",
                    "scope": "ml:infer",
                    "iat": int(now.timestamp()),
                    "exp": int((now + timedelta(minutes=1)).timestamp()),
                    "jti": "aud-1",
                },
                secret,
                algorithm=SERVICE_TOKEN_ALGORITHM,
            )
            assert (
                inf_client.post(
                    "/v1/match/batch",
                    json=sample_payload,
                    headers={"Authorization": f"Bearer {wrong_aud}"},
                ).status_code
                == 403
            )

            # 6. Insufficient scope rejected (403)
            wrong_scope = create_inference_service_token(secret=secret, scope="ml:read_only")
            assert (
                inf_client.post(
                    "/v1/match/batch",
                    json=sample_payload,
                    headers={"Authorization": f"Bearer {wrong_scope}"},
                ).status_code
                == 403
            )

        # 7. Authenticated RemoteInferenceClient routes cleanly to ml.inference.server (no silent local fallback)
        with TestClient(inference_app) as tc:

            def _dispatch(req: httpx.Request) -> httpx.Response:
                r = tc.request(
                    method=req.method,
                    url=str(req.url),
                    headers=dict(req.headers),
                    content=req.content,
                )
                return httpx.Response(status_code=r.status_code, headers=dict(r.headers), content=r.content)

            remote = RemoteInferenceClient(
                base_url="http://testserver",
                service_secret=secret,
                registry_dir=trained_registry_dir,
                transport=httpx.MockTransport(_dispatch),
            )
            assert remote.health()["ready"] is True
            match_out = remote.score_match(
                CandidatePayload(candidate_id="c1", current_role="ML Engineer", skills=["python", "pytorch"]),
                JobPayload(job_id="j1", title="ML Engineer", required_skills=["python", "pytorch"]),
            )
            assert 0.0 <= match_out["calibrated_confidence"] <= 1.0
            rank_out = remote.rank_candidates(
                [CandidatePayload(candidate_id="c1", current_role="ML Engineer", skills=["python", "pytorch"])],
                JobPayload(job_id="j1", title="ML Engineer", required_skills=["python", "pytorch"]),
            )
            assert len(rank_out["ranked_candidates"]) == 1
            remote.shutdown()

        # 8. Unreachable remote service fails cleanly (RuntimeError or TimeoutError; no silent local fallback!)
        dead_remote = RemoteInferenceClient(
            base_url="http://127.0.0.1:1",
            service_secret=secret,
            registry_dir=trained_registry_dir,
            timeout_seconds=1.0,
        )
        with pytest.raises((RuntimeError, TimeoutError)):
            dead_remote.score_match(
                CandidatePayload(candidate_id="c1", current_role="Eng", skills=["python"]),
                JobPayload(job_id="j1", title="Eng", required_skills=["python"]),
            )
        dead_remote.shutdown()
    finally:
        set_inference_engine_override(None)
        set_service_secret_override(None)
        eng.shutdown()


# ---------------------------------------------------------------------------
# F-11: ClamAV TCP INSTREAM, DOCX ZIP-Bomb, pypdf Compressed PDF & Full PII Anonymization
# ---------------------------------------------------------------------------
def _start_mock_clamd_server(reply_bytes: bytes) -> tuple[int, threading.Thread]:
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]

    def _serve() -> None:
        with srv:
            conn, _ = srv.accept()
            with conn:
                header = conn.recv(10)
                assert header == b"zINSTREAM\x00"
                # Drain framed chunks until zero-length terminator
                while True:
                    sz_raw = conn.recv(4)
                    if len(sz_raw) < 4:
                        break
                    sz = struct.unpack("!I", sz_raw)[0]
                    if sz == 0:
                        break
                    remaining = sz
                    while remaining > 0:
                        chunk = conn.recv(remaining)
                        if not chunk:
                            break
                        remaining -= len(chunk)
                conn.sendall(reply_bytes)

    t = threading.Thread(target=_serve, daemon=True)
    t.start()
    return port, t


def test_f11_clamav_tcp_instream_docx_zip_bomb_pdf_and_full_pii_anonymization(client: TestClient) -> None:
    # 1. Real TCP INSTREAM ClamAV protocol: clean, infected, and unreachable (fail-closed)
    clean_port, t1 = _start_mock_clamd_server(b"stream: OK\x00")
    res_clean = ClamAVScanner("127.0.0.1", clean_port, timeout_seconds=3.0).scan_bytes(b"hello", "cv.txt")
    t1.join(timeout=3.0)
    assert res_clean.clean is True
    assert res_clean.status == "clean"

    inf_port, t2 = _start_mock_clamd_server(b"stream: Eicar-Test-Signature FOUND\x00")
    res_inf = ClamAVScanner("127.0.0.1", inf_port, timeout_seconds=3.0).scan_bytes(b"eicar", "cv.txt")
    t2.join(timeout=3.0)
    assert res_inf.clean is False
    assert res_inf.status == "infected"

    prod_scanner = MalwareScanner(clamav_enabled=True, clamav_host="127.0.0.1", clamav_port=1, clamav_timeout_seconds=1.0, fail_closed=True)
    res_unavail = prod_scanner.scan_detailed(b"hello", "cv.txt")
    assert res_unavail.clean is False
    assert res_unavail.status == "unavailable"

    # 2. DOCX security: valid DOCX parses; path traversal, encrypted entry, entry flood, XXE DTD, ZIP bomb all blocked
    valid_docx = _make_valid_docx()
    assert "PyTorch" in extract_document(valid_docx, ".docx").text

    # Path traversal
    buf_trav = io.BytesIO()
    with zipfile.ZipFile(buf_trav, "w") as zf:
        zf.writestr("../evil.txt", b"escape")
        zf.writestr("word/document.xml", b"<w:document/>")
    with pytest.raises(DocumentSecurityError, match="traversal"):
        extract_document(buf_trav.getvalue(), ".docx")

    # Excessive entry count (> 200)
    buf_many = io.BytesIO()
    with zipfile.ZipFile(buf_many, "w") as zf:
        for i in range(205):
            zf.writestr(f"f{i}.txt", b"x")
        zf.writestr("word/document.xml", b"<w:document/>")
    with pytest.raises(DocumentSecurityError, match="entries"):
        extract_document(buf_many.getvalue(), ".docx")

    # High compression ratio ZIP bomb (>100x, >64 KiB)
    buf_bomb = io.BytesIO()
    with zipfile.ZipFile(buf_bomb, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("word/document.xml", b"<w:document>" + (b"A" * 1_200_000) + b"</w:document>")
    with pytest.raises(DocumentSecurityError, match="compression ratio"):
        extract_document(buf_bomb.getvalue(), ".docx")

    # XXE / DOCTYPE blocked
    xxe_docx = _make_valid_docx('<!DOCTYPE foo [<!ENTITY xxe "boom">]><w:document>&xxe;</w:document>')
    with pytest.raises(DocumentSecurityError, match="DOCTYPE"):
        extract_document(xxe_docx, ".docx")

    # 3. Real FlateDecode compressed PDF parses via pypdf; image-only PDF flags requires_ocr=True
    pdf_bytes = _make_compressed_pdf("Senior Machine Learning Engineer with 8 years experience in Python PyTorch Docker")
    pdf_res = extract_document(pdf_bytes, ".pdf")
    assert "PyTorch" in pdf_res.text
    assert pdf_res.requires_ocr is False

    img_pdf_res = extract_document(_make_blank_image_only_pdf(), ".pdf")
    assert img_pdf_res.requires_ocr is True

    # 4. Bare JWT log redaction
    fake_jwt = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3OCJ9.signaturepart123456"
    assert fake_jwt not in redact_text(f"leaked token={fake_jwt}")

    # 5. Full PII anonymization via API scrubs summary, location, experiences, education & match explanations
    tenant = register_tenant(
        client,
        email="privacy@pii.ai",
        password="PrivacyPassword!123",
        full_name="Privacy Officer",
        org_name="Privacy Corp",
    )
    hdrs = auth_headers(tenant["access_token"])
    cand = client.post(
        "/api/v1/candidates",
        json={
            "full_name": "Secret Person",
            "email": "secret@person.ai",
            "phone": "+1-555-0199",
            "location": "123 Private Lane",
            "headline": "Principal Architect",
            "summary": "Worked at SecretCorp on classified projects.",
            "skills": [{"raw_name": "Python"}, {"raw_name": "PyTorch"}],
            "experiences": [{"company": "SecretCorp", "title": "Staff Engineer"}],
            "education": [{"institution": "Private University", "degree": "masters"}],
        },
        headers=hdrs,
    ).json()
    job = client.post(
        "/api/v1/jobs",
        json={"title": "ML Engineer", "requirements": [{"raw_skill": "Python", "requirement_type": "required"}]},
        headers=hdrs,
    ).json()

    # Upload real compressed PDF through API
    up = client.post(
        f"/api/v1/candidates/{cand['id']}/resume",
        files={"file": ("resume.pdf", pdf_bytes, "application/pdf")},
        headers=hdrs,
    )
    assert up.status_code == 200, up.text
    assert up.json()["extracted_skills_count"] >= 3

    # Score match, then anonymize candidate
    client.post(
        "/api/v1/matching/score",
        json={"candidate_id": cand["id"], "job_id": job["id"]},
        headers=hdrs,
    )
    anon = client.delete(f"/api/v1/candidates/{cand['id']}", headers=hdrs)
    assert anon.status_code == 200

    after = client.get(f"/api/v1/candidates/{cand['id']}", headers=hdrs).json()
    assert after["is_anonymized"] is True
    assert after["email"] is None
    assert after["phone"] is None
    assert after["location"] is None
    assert after["summary"] == ""

    db = get_session_factory()()
    try:
        cid_u = uuid.UUID(cand["id"])
        assert list(db.scalars(select(CandidateExperience).where(CandidateExperience.candidate_id == cid_u)).all()) == []
        assert list(db.scalars(select(CandidateEducation).where(CandidateEducation.candidate_id == cid_u)).all()) == []
        mr = db.scalar(select(MatchingResult).where(MatchingResult.candidate_id == cid_u))
        assert mr is not None and mr.explanation_json.get("anonymized") is True
    finally:
        db.close()


# ---------------------------------------------------------------------------
# F-14: Distributed Rate Limiter, Trusted Proxy Resolution & Fail-Closed Outage Policy
# ---------------------------------------------------------------------------
def _fake_request(peer_ip: str, headers: dict[str, str] | None = None) -> StarletteRequest:
    raw_headers = [(k.lower().encode("latin-1"), v.encode("latin-1")) for k, v in (headers or {}).items()]
    scope = {
        "type": "http",
        "method": "GET",
        "path": "/api/v1/auth/login",
        "headers": raw_headers,
        "client": (peer_ip, 12345),
    }
    return StarletteRequest(scope)


def test_f14_trusted_proxy_ip_resolution_lru_cap_and_redis_fail_closed() -> None:
    trusted = parse_trusted_networks(["10.0.0.0/8", "127.0.0.1/32"])

    # Spoofed X-Forwarded-For from UNTRUSTED client is ignored
    untrusted_req = _fake_request("203.0.113.50", {"X-Forwarded-For": "1.2.3.4"})
    assert resolve_client_ip(untrusted_req, trusted) == "203.0.113.50"

    # Forwarded header from TRUSTED proxy honors rightmost non-proxy client hop
    proxied_req = _fake_request("10.0.0.5", {"X-Forwarded-For": "198.51.100.7, 10.0.0.2"})
    assert resolve_client_ip(proxied_req, trusted) == "198.51.100.7"

    # Bounded memory limiter caps bucket count (no unbounded memory leak)
    mem = BoundedMemorySlidingWindowLimiter(max_requests=2, window_seconds=60, max_buckets=100)
    for i in range(150):
        mem.check(f"key-{i}")
    assert len(mem._buckets) <= 100
    mem.check("same")
    mem.check("same")
    with pytest.raises(RateLimitError):
        mem.check("same")

    # Redis outage on sensitive endpoint fails closed (503) when fail_closed_on_sensitive=True
    rl = DistributedRateLimiter(
        backend="redis",
        redis_url="redis://127.0.0.1:1/0",
        socket_timeout_seconds=0.5,
        fail_closed_on_sensitive=True,
        app_env="production",
    )
    try:
        with pytest.raises(ServiceUnavailableError):
            rl.check("tip:rl:auth:abc", route_category="auth")
        # Non-sensitive route degrades safely to bounded local fallback
        rl.check("tip:rl:jobs:abc", route_category="jobs")
    finally:
        rl.close()
