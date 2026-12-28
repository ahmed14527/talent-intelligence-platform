"""Seed a local development organization with clearly labeled synthetic candidates & jobs."""

from __future__ import annotations

import json

from backend.app.core.config import get_settings
from backend.app.database.base import Base
from backend.app.database.session import get_session_factory, init_db_engine
from backend.app.schemas.auth import RegisterRequest
from backend.app.schemas.talent import CandidateCreate, CandidateSkillIn, JobCreate, JobRequirementIn
from backend.app.services.auth_service import AuthService
from backend.app.services.talent_service import CandidateService, JobService
from ml.datasets.synthetic import SyntheticTalentAdapter


def main() -> None:
    settings = get_settings()
    engine = init_db_engine(settings.database_url)
    Base.metadata.create_all(bind=engine)
    db = get_session_factory()()

    try:
        auth_svc = AuthService(db, settings)
        try:
            tokens = auth_svc.register(
                RegisterRequest(
                    email="demo@talent-intel.ai",
                    password="DemoPassword!2026",
                    full_name="Demo Platform Owner",
                    organization_name="Demo Talent Labs",
                )
            )
            org_id, user_id = tokens.organization_id, tokens.user_id
        except Exception:
            tokens = auth_svc.login("demo@talent-intel.ai", "DemoPassword!2026")
            org_id, user_id = tokens.organization_id, tokens.user_id

        bundle = SyntheticTalentAdapter(num_candidates=12, num_jobs=6, candidates_per_job=6, seed=99).load()
        cand_svc = CandidateService(db, settings)
        job_svc = JobService(db, settings)

        for idx, row in enumerate(bundle.candidates.to_dict(orient="records"), start=1):
            skills = [CandidateSkillIn(raw_name=s) for s in json.loads(row["skills"])]
            cand_svc.create(
                org_id,
                user_id,
                CandidateCreate(
                    full_name=f"Synthetic Candidate {idx:02d}",
                    email=f"syn.cand{idx:02d}@synthetic.example.com",
                    location=row["location"],
                    current_role=row["current_role"],
                    years_experience=float(row["years_experience"]),
                    summary=row["summary"],
                    skills=skills,
                    data_origin="synthetic",
                ),
            )

        for row in bundle.jobs.to_dict(orient="records"):
            reqs = [
                JobRequirementIn(raw_skill=s, requirement_type="required", weight=1.5)
                for s in json.loads(row["required_skills"])
            ] + [
                JobRequirementIn(raw_skill=s, requirement_type="preferred", weight=0.8)
                for s in json.loads(row["preferred_skills"])
            ]
            job_svc.create(
                org_id,
                user_id,
                JobCreate(
                    title=row["title"],
                    location=row["location"],
                    seniority_level=row["seniority_level"],
                    min_experience_years=float(row["min_experience_years"]),
                    education_requirement=row["education_requirement"],
                    description=row["description"],
                    responsibilities=row["responsibilities"],
                    requirements=reqs,
                    data_origin="synthetic",
                ),
            )

        print(
            json.dumps(
                {
                    "seeded_org": "Demo Talent Labs",
                    "login_email": "demo@talent-intel.ai",
                    "login_password": "DemoPassword!2026",
                    "candidates_added": 12,
                    "jobs_added": 6,
                    "data_origin": "synthetic",
                },
                indent=2,
            )
        )
    finally:
        db.close()


if __name__ == "__main__":
    main()
