"""Candidate and Job management services with taxonomy normalization, optimistic locking, and secure resume upload."""

from __future__ import annotations

import tempfile
import uuid
from pathlib import Path
from typing import Any, cast

from sqlalchemy import Text, delete, select, update
from sqlalchemy import cast as cast_sql
from sqlalchemy.engine import CursorResult
from sqlalchemy.orm import Session

from backend.app.core.config import Settings
from backend.app.core.exceptions import (
    ConflictError,
    NotFoundError,
    ServiceUnavailableError,
    ValidationAppError,
)
from backend.app.core.logging import get_logger
from backend.app.core.security import MalwareScanner, validate_upload_magic_bytes
from backend.app.models import (
    Candidate,
    CandidateEducation,
    CandidateExperience,
    CandidateSkill,
    IdempotencyKey,
    Job,
    JobRequirement,
    MatchingResult,
    Recommendation,
)
from backend.app.repositories.talent import AuditRepository, CandidateRepository, JobRepository
from backend.app.schemas.talent import (
    CandidateCreate,
    CandidateUpdate,
    JobCreate,
    JobUpdate,
    ResumeUploadResponse,
)
from ml.datasets.taxonomy import get_taxonomy
from ml.preprocessing.resume_parser import (
    DocumentExtractionResult,
    DocumentSecurityError,
    ParsedResume,
    extract_document,
    parse_resume_text,
)
from ml.preprocessing.skill_extractor import (
    extract_skills_from_entry,
    parse_job_description,
)
from ml.preprocessing.text import sanitize_untrusted_text

logger = get_logger(__name__)


class CandidateService:
    def __init__(self, db: Session, settings: Settings) -> None:
        self.db = db
        self.settings = settings
        self.repo = CandidateRepository(db)
        self.audit = AuditRepository(db)
        self.taxonomy = get_taxonomy()
        self.scanner = MalwareScanner(
            clamav_enabled=settings.clamav_enabled,
            clamav_host=settings.clamav_host,
            clamav_port=settings.clamav_port,
            clamav_timeout_seconds=settings.clamav_timeout_seconds,
            fail_closed=settings.app_env in ("staging", "production"),
        )

    def create(
        self,
        organization_id: uuid.UUID,
        actor_user_id: uuid.UUID,
        payload: CandidateCreate,
    ) -> Candidate:
        clean_summary, flags = sanitize_untrusted_text(payload.summary)
        cand = Candidate(
            organization_id=organization_id,
            full_name=payload.full_name.strip(),
            email=str(payload.email).lower() if payload.email else None,
            phone=payload.phone,
            location=payload.location,
            headline=payload.headline,
            current_role=payload.current_role,
            years_experience=payload.years_experience,
            summary=clean_summary,
            certifications_json=payload.certifications,
            parsed_metadata_json={"prompt_injection_flags": flags} if flags else {},
            data_origin=payload.data_origin,
            created_by=actor_user_id,
        )
        self.db.add(cand)
        self.db.flush()

        seen_skills: set[str] = set()
        for sk in payload.skills:
            extracted, _ = extract_skills_from_entry(
                sk.raw_name,
                self.taxonomy,
                requirement_type="candidate",
                source="explicit",
                allow_unknown_concise=True,
            )
            for item in extracted:
                if item.canonical_name in seen_skills:
                    continue
                seen_skills.add(item.canonical_name)
                self.db.add(
                    CandidateSkill(
                        candidate_id=cand.id,
                        organization_id=organization_id,
                        raw_name=item.raw_mention[:160],
                        normalized_name=item.canonical_name[:160],
                        taxonomy_id=item.taxonomy_id,
                        proficiency=sk.proficiency,
                        years_experience=sk.years_experience,
                    )
                )

        # Also extract grounded canonical taxonomy skills from summary & experience/project descriptions
        prose_sections: list[str] = []
        if clean_summary:
            prose_sections.append(clean_summary)
        for exp in payload.experiences:
            self.db.add(
                CandidateExperience(
                    candidate_id=cand.id,
                    organization_id=organization_id,
                    **exp.model_dump(),
                )
            )
            exp_text = f"{exp.title} {exp.description}".strip()
            if exp_text:
                prose_sections.append(exp_text)

        for section_text in prose_sections:
            extracted_prose, _ = extract_skills_from_entry(
                section_text,
                self.taxonomy,
                requirement_type="candidate",
                source="experience",
                allow_unknown_concise=False,
            )
            for item in extracted_prose:
                if item.canonical_name in seen_skills:
                    continue
                seen_skills.add(item.canonical_name)
                self.db.add(
                    CandidateSkill(
                        candidate_id=cand.id,
                        organization_id=organization_id,
                        raw_name=item.raw_mention[:160],
                        normalized_name=item.canonical_name[:160],
                        taxonomy_id=item.taxonomy_id,
                        proficiency="intermediate",
                        years_experience=min(cand.years_experience, 5.0) if cand.years_experience > 0 else 1.0,
                    )
                )

        for edu in payload.education:
            self.db.add(
                CandidateEducation(
                    candidate_id=cand.id,
                    organization_id=organization_id,
                    **edu.model_dump(),
                )
            )

        self.audit.record(
            organization_id=organization_id,
            actor_user_id=actor_user_id,
            action="candidate.create",
            resource_type="candidate",
            resource_id=str(cand.id),
            metadata={"skills_count": len(seen_skills), "data_origin": payload.data_origin},
        )
        self.db.commit()
        loaded = self.repo.get_by_id(organization_id, cand.id)
        assert loaded is not None
        return loaded

    def get(self, organization_id: uuid.UUID, candidate_id: uuid.UUID) -> Candidate:
        cand = self.repo.get_by_id(organization_id, candidate_id)
        if cand is None:
            raise NotFoundError("Candidate not found.")
        return cand

    def list(
        self,
        organization_id: uuid.UUID,
        *,
        limit: int = 20,
        offset: int = 0,
        search: str | None = None,
        min_experience: float | None = None,
    ) -> tuple[list[Candidate], int]:
        bounded_limit = max(1, min(limit, self.settings.max_page_size))
        return self.repo.list_paginated(
            organization_id,
            limit=bounded_limit,
            offset=max(0, offset),
            search=search,
            min_experience=min_experience,
        )

    def update(
        self,
        organization_id: uuid.UUID,
        actor_user_id: uuid.UUID,
        candidate_id: uuid.UUID,
        payload: CandidateUpdate,
    ) -> Candidate:
        cand = self.get(organization_id, candidate_id)
        expected_version = payload.expected_version if payload.expected_version is not None else cand.version
        if payload.expected_version is not None and payload.expected_version != cand.version:
            raise ConflictError(
                f"Concurrent modification detected: expected version {payload.expected_version}, "
                f"current version is {cand.version}."
            )

        data = payload.model_dump(exclude_unset=True, exclude={"skills", "certifications", "expected_version"})
        if "summary" in data and data["summary"] is not None:
            data["summary"], _ = sanitize_untrusted_text(data["summary"])
        if payload.certifications is not None:
            data["certifications_json"] = payload.certifications

        # Atomic conditional UPDATE prevents lost updates under PostgreSQL READ COMMITTED (F-05)
        new_version = expected_version + 1
        upd = cast(
            CursorResult[Any],
            self.db.execute(
                update(Candidate)
                .where(
                    Candidate.id == cand.id,
                    Candidate.organization_id == organization_id,
                    Candidate.version == expected_version,
                )
                .values(version=new_version, **data)
            ),
        )
        if (upd.rowcount or 0) != 1:
            self.db.rollback()
            raise ConflictError(
                f"Concurrent modification detected: expected version {expected_version} is stale."
            )

        if payload.skills is not None:
            self.db.refresh(cand)
            cand.skills.clear()
            self.db.flush()
            seen: set[str] = set()
            for sk in payload.skills:
                extracted, _ = extract_skills_from_entry(
                    sk.raw_name,
                    self.taxonomy,
                    requirement_type="candidate",
                    source="explicit",
                    allow_unknown_concise=True,
                )
                for item in extracted:
                    if item.canonical_name in seen:
                        continue
                    seen.add(item.canonical_name)
                    cand.skills.append(
                        CandidateSkill(
                            candidate_id=cand.id,
                            organization_id=organization_id,
                            raw_name=item.raw_mention[:160],
                            normalized_name=item.canonical_name[:160],
                            taxonomy_id=item.taxonomy_id,
                            proficiency=sk.proficiency,
                            years_experience=sk.years_experience,
                        )
                    )

        self.audit.record(
            organization_id=organization_id,
            actor_user_id=actor_user_id,
            action="candidate.update",
            resource_type="candidate",
            resource_id=str(cand.id),
            metadata={"new_version": new_version},
        )
        self.db.commit()
        return self.get(organization_id, candidate_id)

    def upload_resume(
        self,
        organization_id: uuid.UUID,
        actor_user_id: uuid.UUID,
        candidate_id: uuid.UUID,
        *,
        filename: str,
        content: bytes,
    ) -> ResumeUploadResponse:
        cand = self.get(organization_id, candidate_id)
        if cand.is_anonymized:
            raise ConflictError("Resumes cannot be uploaded to an anonymized candidate.")
        # Return the pooled connection: scanning and parsing below can take many seconds
        self.db.commit()

        if len(content) == 0:
            raise ValidationAppError("Uploaded resume file is empty.")
        if len(content) > self.settings.max_upload_size_bytes:
            raise ValidationAppError(
                f"File exceeds maximum allowed size of {self.settings.max_upload_size_bytes} bytes."
            )

        safe_name = Path(filename).name
        ext = Path(safe_name).suffix.lower()
        if ext not in self.settings.allowed_upload_extensions_set:
            raise ValidationAppError(
                f"File extension '{ext}' is not allowed. Allowed: {sorted(self.settings.allowed_upload_extensions_set)}"
            )
        if not validate_upload_magic_bytes(content, ext):
            raise ValidationAppError(
                f"File content signature does not match declared extension '{ext}'."
            )

        # Quarantine -> Scan -> Structural Validation -> Safe Parse -> Persist (F-11)
        quarantine_dir = self.settings.upload_storage_dir / ".quarantine"
        quarantine_dir.mkdir(parents=True, exist_ok=True)
        quarantine_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=quarantine_dir, suffix=ext, delete=False
            ) as tmp_f:
                tmp_f.write(content)
                quarantine_path = Path(tmp_f.name)

            scan_res = self.scanner.scan_detailed(content, safe_name)
            if scan_res.status == "unavailable":
                self.audit.record(
                    organization_id=organization_id,
                    actor_user_id=actor_user_id,
                    action="candidate.resume_scanner_unavailable",
                    resource_type="candidate",
                    resource_id=str(cand.id),
                    metadata={"scanner": scan_res.scanner_name, "extension": ext},
                )
                self.db.commit()
                raise ServiceUnavailableError(
                    "File security scanner is temporarily unavailable. Upload rejected (fail closed)."
                )
            if not scan_res.clean:
                self.audit.record(
                    organization_id=organization_id,
                    actor_user_id=actor_user_id,
                    action="candidate.resume_malware_blocked",
                    resource_type="candidate",
                    resource_id=str(cand.id),
                    metadata={
                        "scanner": scan_res.scanner_name,
                        "reason": scan_res.reason,
                        "extension": ext,
                    },
                )
                self.db.commit()
                raise ValidationAppError(f"Upload rejected by security scanner: {scan_res.reason}")

            try:
                doc_res = extract_document(content, ext)
            except DocumentSecurityError as exc:
                self.audit.record(
                    organization_id=organization_id,
                    actor_user_id=actor_user_id,
                    action="candidate.resume_structure_rejected",
                    resource_type="candidate",
                    resource_id=str(cand.id),
                    metadata={"extension": ext, "reason": str(exc)[:200]},
                )
                self.db.commit()
                raise ValidationAppError(f"Upload rejected by document validator: {exc}") from exc

            parsed = parse_resume_text(
                doc_res.text, self.taxonomy, requires_ocr=doc_res.requires_ocr
            )

            # Persist approved file using opaque UUID path (prevents path traversal)
            org_upload_dir = self.settings.upload_storage_dir / str(organization_id)
            org_upload_dir.mkdir(parents=True, exist_ok=True)
            stored_path = org_upload_dir / f"{cand.id}_{uuid.uuid4().hex}{ext}"
        finally:
            if quarantine_path is not None:
                quarantine_path.unlink(missing_ok=True)

        try:
            stored_path.write_bytes(content)
            added_skills, previous_path = self._apply_parsed_resume(
                organization_id,
                actor_user_id,
                candidate_id,
                safe_name=safe_name,
                stored_path=stored_path,
                parsed=parsed,
                doc_res=doc_res,
                scanner_name=scan_res.scanner_name,
                size_bytes=len(content),
            )
        except BaseException:
            # Nothing references the new file unless the transaction committed
            self.db.rollback()
            self._remove_stored_file(stored_path)
            raise
        if previous_path is not None:
            self._remove_stored_file(previous_path)

        warnings = list(doc_res.warnings)
        if parsed.prompt_injection_flags:
            warnings.append("Suspicious instruction-override pattern filtered from uploaded document.")

        logger.info("Resume ingested", extra={"extra_data": {"added_skills": added_skills}})
        return ResumeUploadResponse(
            candidate_id=cand.id,
            filename=safe_name,
            extracted_skills_count=len(parsed.extracted_skills),
            estimated_years_experience=parsed.estimated_years_experience,
            detected_education=parsed.detected_education,
            security_warnings=warnings,
            status="requires_ocr" if parsed.requires_ocr else "parsed",
        )

    def _remove_stored_file(self, path: Path) -> None:
        """Delete a stored resume; leftovers are collected by the orphan-upload maintenance task."""
        try:
            path.unlink(missing_ok=True)
        except OSError as exc:
            logger.error(
                "Could not delete stored resume file",
                extra={"extra_data": {"error": type(exc).__name__}},
            )

    def _apply_parsed_resume(
        self,
        organization_id: uuid.UUID,
        actor_user_id: uuid.UUID,
        candidate_id: uuid.UUID,
        *,
        safe_name: str,
        stored_path: Path,
        parsed: ParsedResume,
        doc_res: DocumentExtractionResult,
        scanner_name: str,
        size_bytes: int,
    ) -> tuple[int, Path | None]:
        """Merge a parsed resume into the locked, current candidate row and commit."""
        cand = self.repo.get_by_id(organization_id, candidate_id, for_update=True)
        if cand is None:
            raise NotFoundError("Candidate not found.")
        if cand.is_anonymized:
            raise ConflictError("Candidate was anonymized while the resume was being processed.")
        previous_path = Path(cand.resume_storage_path) if cand.resume_storage_path else None

        cand.resume_filename = safe_name[:255]
        cand.resume_storage_path = str(stored_path)
        cand.raw_resume_text = parsed.sanitized_text
        if not cand.summary and parsed.summary_excerpt:
            cand.summary = parsed.summary_excerpt
        if cand.years_experience == 0.0 and parsed.estimated_years_experience > 0:
            cand.years_experience = parsed.estimated_years_experience

        cand.parsed_metadata_json = {
            "detected_education": parsed.detected_education,
            "estimated_years_experience": parsed.estimated_years_experience,
            "extracted_skills_count": len(parsed.extracted_skills),
            "prompt_injection_flags": parsed.prompt_injection_flags,
            "requires_ocr": parsed.requires_ocr,
            "page_count": doc_res.page_count,
            "scanner": scanner_name,
        }

        existing_norms = {sk.normalized_name for sk in cand.skills}
        added_skills = 0
        for item in parsed.extracted_skills:
            norm = item["canonical_name"]
            if norm not in existing_norms:
                existing_norms.add(norm)
                cand.skills.append(
                    CandidateSkill(
                        candidate_id=cand.id,
                        organization_id=organization_id,
                        raw_name=norm,
                        normalized_name=norm,
                        taxonomy_id=item["taxonomy_id"],
                        proficiency="intermediate",
                        years_experience=max(1.0, parsed.estimated_years_experience * 0.5),
                    )
                )
                added_skills += 1

        cand.version += 1
        self.audit.record(
            organization_id=organization_id,
            actor_user_id=actor_user_id,
            action="candidate.resume_uploaded",
            resource_type="candidate",
            resource_id=str(cand.id),
            metadata={
                "extension": stored_path.suffix,
                "size_bytes": size_bytes,
                "scanner": scanner_name,
                "requires_ocr": parsed.requires_ocr,
                "extracted_skills": len(parsed.extracted_skills),
                "added_skills": added_skills,
                "prompt_injection_detected": len(parsed.prompt_injection_flags) > 0,
            },
        )
        self.db.commit()
        return added_skills, previous_path

    def anonymize_or_delete(
        self,
        organization_id: uuid.UUID,
        actor_user_id: uuid.UUID,
        candidate_id: uuid.UUID,
        *,
        hard_delete: bool = False,
    ) -> None:
        # Row lock: a concurrent resume upload must not write PII back after the scrub
        cand = self.repo.get_by_id(organization_id, candidate_id, for_update=True)
        if cand is None:
            raise NotFoundError("Candidate not found.")
        stored_path = Path(cand.resume_storage_path) if cand.resume_storage_path else None
        # Cached idempotent responses embed explanations derived from the profile
        self.db.execute(
            delete(IdempotencyKey).where(
                IdempotencyKey.organization_id == organization_id,
                cast_sql(IdempotencyKey.response_body_json, Text).contains(str(candidate_id)),
            )
        )
        if hard_delete:
            self.db.delete(cand)
            action = "candidate.hard_delete"
        else:
            # Complete PII scrubbing across Candidate, child Experience/Education, and MatchingResult explanations (F-11)
            cand.full_name = f"Anonymized Candidate {str(cand.id)[:8]}"
            cand.email = None
            cand.phone = None
            cand.location = None
            cand.headline = None
            cand.current_role = None
            cand.summary = ""
            cand.raw_resume_text = None
            cand.resume_filename = None
            cand.resume_storage_path = None
            cand.certifications_json = []
            cand.parsed_metadata_json = {"anonymized": True}
            cand.is_anonymized = True
            cand.version += 1

            self.db.execute(
                delete(CandidateExperience).where(
                    CandidateExperience.candidate_id == cand.id,
                    CandidateExperience.organization_id == organization_id,
                )
            )
            self.db.execute(
                delete(CandidateEducation).where(
                    CandidateEducation.candidate_id == cand.id,
                    CandidateEducation.organization_id == organization_id,
                )
            )

            match_rows = list(
                self.db.scalars(
                    select(MatchingResult).where(
                        MatchingResult.candidate_id == cand.id,
                        MatchingResult.organization_id == organization_id,
                    )
                ).all()
            )
            for mr in match_rows:
                mr.explanation_json = {
                    "anonymized": True,
                    "raw_cosine_similarity": (mr.explanation_json or {}).get("raw_cosine_similarity"),
                    "calibrated_confidence": (mr.explanation_json or {}).get("calibrated_confidence"),
                }
            self.db.execute(
                update(Recommendation)
                .where(
                    Recommendation.candidate_id == cand.id,
                    Recommendation.organization_id == organization_id,
                )
                .values(payload_json={"anonymized": True})
            )

            action = "candidate.anonymize"

        self.audit.record(
            organization_id=organization_id,
            actor_user_id=actor_user_id,
            action=action,
            resource_type="candidate",
            resource_id=str(candidate_id),
        )
        self.db.commit()
        # Only after the commit: a failed transaction must not leave a row pointing at a lost file
        if stored_path is not None:
            self._remove_stored_file(stored_path)


class JobService:
    def __init__(self, db: Session, settings: Settings) -> None:
        self.db = db
        self.settings = settings
        self.repo = JobRepository(db)
        self.audit = AuditRepository(db)
        self.taxonomy = get_taxonomy()

    def create(
        self,
        organization_id: uuid.UUID,
        actor_user_id: uuid.UUID,
        payload: JobCreate,
    ) -> Job:
        clean_desc, _ = sanitize_untrusted_text(payload.description)
        clean_resp, _ = sanitize_untrusted_text(payload.responsibilities)
        job = Job(
            organization_id=organization_id,
            title=payload.title.strip(),
            department=payload.department,
            location=payload.location,
            employment_type=payload.employment_type,
            seniority_level=payload.seniority_level,
            min_experience_years=payload.min_experience_years,
            max_experience_years=payload.max_experience_years,
            education_requirement=payload.education_requirement,
            description=clean_desc,
            responsibilities=clean_resp,
            status=payload.status,
            data_origin=payload.data_origin,
            created_by=actor_user_id,
        )
        self.db.add(job)
        self.db.flush()

        # Segment & canonicalize explicit requirements while keeping required vs. preferred distinct
        # Required takes precedence over preferred if the same canonical skill appears in both.
        req_rows: dict[str, tuple[str, str | None, str, float, float]] = {}
        for req in payload.requirements:
            extracted, _ = extract_skills_from_entry(
                req.raw_skill,
                self.taxonomy,
                requirement_type=req.requirement_type,
                source="explicit",
                allow_unknown_concise=True,
            )
            for item in extracted:
                existing = req_rows.get(item.canonical_name)
                if existing is None or (existing[2] == "preferred" and req.requirement_type == "required"):
                    req_rows[item.canonical_name] = (
                        item.raw_mention[:160],
                        item.taxonomy_id,
                        req.requirement_type,
                        req.weight,
                        req.min_years,
                    )

        # If no explicit requirements were supplied (or none resolved to skills), parse description/responsibilities
        if not req_rows and (clean_desc or clean_resp):
            parsed_jd = parse_job_description(clean_desc, clean_resp, self.taxonomy)
            for item in parsed_jd.required_skills:
                req_rows[item.canonical_name] = (item.raw_mention[:160], item.taxonomy_id, "required", 1.5, 0.0)
            for item in parsed_jd.preferred_skills:
                if item.canonical_name not in req_rows:
                    req_rows[item.canonical_name] = (item.raw_mention[:160], item.taxonomy_id, "preferred", 0.8, 0.0)

        for norm, (raw_m, tax_id, req_type, weight, min_yrs) in req_rows.items():
            self.db.add(
                JobRequirement(
                    job_id=job.id,
                    organization_id=organization_id,
                    raw_skill=raw_m,
                    normalized_skill=norm[:160],
                    taxonomy_id=tax_id,
                    requirement_type=req_type,
                    weight=weight,
                    min_years=min_yrs,
                )
            )

        self.audit.record(
            organization_id=organization_id,
            actor_user_id=actor_user_id,
            action="job.create",
            resource_type="job",
            resource_id=str(job.id),
            metadata={"requirements_count": len(req_rows)},
        )
        self.db.commit()
        return self.get(organization_id, job.id)

    def get(self, organization_id: uuid.UUID, job_id: uuid.UUID) -> Job:
        job = self.repo.get_by_id(organization_id, job_id)
        if job is None:
            raise NotFoundError("Job not found.")
        return job

    def list(
        self,
        organization_id: uuid.UUID,
        *,
        limit: int = 20,
        offset: int = 0,
        search: str | None = None,
        status: str | None = None,
    ) -> tuple[list[Job], int]:
        bounded_limit = max(1, min(limit, self.settings.max_page_size))
        return self.repo.list_paginated(
            organization_id,
            limit=bounded_limit,
            offset=max(0, offset),
            search=search,
            status=status,
        )

    def update(
        self,
        organization_id: uuid.UUID,
        actor_user_id: uuid.UUID,
        job_id: uuid.UUID,
        payload: JobUpdate,
    ) -> Job:
        job = self.get(organization_id, job_id)
        expected_version = payload.expected_version if payload.expected_version is not None else job.version
        if payload.expected_version is not None and payload.expected_version != job.version:
            raise ConflictError(
                f"Concurrent modification detected: expected version {payload.expected_version}, "
                f"current version is {job.version}."
            )

        data = payload.model_dump(exclude_unset=True, exclude={"requirements", "expected_version"})
        if "description" in data and data["description"] is not None:
            data["description"], _ = sanitize_untrusted_text(data["description"])
        if "responsibilities" in data and data["responsibilities"] is not None:
            data["responsibilities"], _ = sanitize_untrusted_text(data["responsibilities"])

        # Atomic conditional UPDATE prevents lost updates under PostgreSQL READ COMMITTED (F-05)
        new_version = expected_version + 1
        upd = cast(
            CursorResult[Any],
            self.db.execute(
                update(Job)
                .where(
                    Job.id == job.id,
                    Job.organization_id == organization_id,
                    Job.version == expected_version,
                )
                .values(version=new_version, **data)
            ),
        )
        if (upd.rowcount or 0) != 1:
            self.db.rollback()
            raise ConflictError(
                f"Concurrent modification detected: expected version {expected_version} is stale."
            )

        if payload.requirements is not None:
            self.db.refresh(job)
            job.requirements.clear()
            self.db.flush()
            req_rows_upd: dict[str, tuple[str, str | None, str, float, float]] = {}
            for req in payload.requirements:
                extracted, _ = extract_skills_from_entry(
                    req.raw_skill,
                    self.taxonomy,
                    requirement_type=req.requirement_type,
                    source="explicit",
                    allow_unknown_concise=True,
                )
                for item in extracted:
                    existing = req_rows_upd.get(item.canonical_name)
                    if existing is None or (existing[2] == "preferred" and req.requirement_type == "required"):
                        req_rows_upd[item.canonical_name] = (
                            item.raw_mention[:160],
                            item.taxonomy_id,
                            req.requirement_type,
                            req.weight,
                            req.min_years,
                        )
            for norm, (raw_m, tax_id, req_type, weight, min_yrs) in req_rows_upd.items():
                job.requirements.append(
                    JobRequirement(
                        job_id=job.id,
                        organization_id=organization_id,
                        raw_skill=raw_m,
                        normalized_skill=norm[:160],
                        taxonomy_id=tax_id,
                        requirement_type=req_type,
                        weight=weight,
                        min_years=min_yrs,
                    )
                )

        self.audit.record(
            organization_id=organization_id,
            actor_user_id=actor_user_id,
            action="job.update",
            resource_type="job",
            resource_id=str(job.id),
            metadata={"new_version": new_version},
        )
        self.db.commit()
        return self.get(organization_id, job_id)
