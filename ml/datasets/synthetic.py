"""Transparent Synthetic Talent Dataset Generator for development, CI, and smoke benchmarks.

IMPORTANT DISCLOSURE:
This generator produces strictly synthetic candidates, jobs, semantic match labels,
graded relevance labels, and career transition labels grounded in the ESCO/O*NET-aligned
taxonomy (`data/taxonomy/talent_taxonomy.json`).
It MUST NEVER be represented as real hiring outcomes. Every artifact carries
`data_origin = "synthetic"`.
"""

from __future__ import annotations

import json
import random
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from ml.datasets.base import (
    DatasetAdapter,
    DatasetBundle,
    DatasetMetadata,
    compute_dataframe_checksum,
    save_dataset_metadata,
)
from ml.datasets.taxonomy import TalentTaxonomy, get_taxonomy

_DEGREES = ["bachelors", "masters", "phd", "associate", "bootcamp"]
_DEGREE_RANK = {"bootcamp": 0, "associate": 1, "bachelors": 2, "masters": 3, "phd": 4}
_LOCATIONS = [
    "Remote",
    "New York, NY",
    "San Francisco, CA",
    "London, UK",
    "Berlin, DE",
    "Toronto, CA",
    "Cairo, EG",
    "Austin, TX",
]
_CERTIFICATIONS_BY_DOMAIN = {
    "ml_ai": ["AWS Machine Learning Specialty", "DeepLearning.AI Specialization", "TensorFlow Developer"],
    "cloud_devops": ["CKA (Kubernetes Administrator)", "AWS Solutions Architect", "HashiCorp Terraform Associate"],
    "security": ["CISSP", "OSCP", "AWS Security Specialty"],
    "data_engineering": ["Databricks Data Engineer", "Snowflake SnowPro Core"],
    "backend_systems": ["PostgreSQL Certified Associate", "AWS Developer Associate"],
    "frontend_web": ["W3C Web Accessibility Specialist"],
    "product_leadership": ["PMP", "Certified Scrum Product Owner"],
}
_SUMMARY_TEMPLATES = [
    "Experienced {title} with {years:.1f} years designing and operating production systems using {top_skills}. Focused on reliability, measurable outcomes, and clean architecture.",
    "Results-driven {title} ({years:.1f} yrs) specializing in {top_skills}. Delivered scalable platforms and mentored cross-functional teams across {location}.",
    "{title} with {years:.1f} years of hands-on delivery in {top_skills}. Strong background in {degree} studies and end-to-end ownership.",
]
_JOB_DESC_TEMPLATES = [
    "We are seeking a {seniority} {title} to build and scale mission-critical capabilities. You will work daily with {req_skills}, and collaborate closely with engineering and product stakeholders.",
    "Join our platform team as a {seniority} {title}. Core technical stack includes {req_skills}. Bonus experience with {pref_skills} will accelerate impact.",
]
_JOB_RESP_TEMPLATES = [
    "Design, implement, and test production modules using {req_skills}; review peer code; maintain SLOs and observability; partner on technical roadmap.",
    "Own architecture and delivery across {req_skills}; improve latency and reliability; document operational runbooks and mentor junior engineers.",
]


class SyntheticTalentAdapter(DatasetAdapter):
    """Deterministic generator producing structured synthetic talent datasets with group-isolated splits.

    Split strategy prevents data leakage:
    Jobs are partitioned strictly by `job_id` into train (70%), val (15%), and test (15%)
    so ranking/matching evaluation always tests on unseen job postings.
    """

    def __init__(
        self,
        *,
        num_candidates: int = 320,
        num_jobs: int = 90,
        candidates_per_job: int = 16,
        seed: int = 42,
        taxonomy: TalentTaxonomy | None = None,
    ) -> None:
        self.num_candidates = num_candidates
        self.num_jobs = num_jobs
        self.candidates_per_job = candidates_per_job
        self.seed = seed
        self.taxonomy = taxonomy or get_taxonomy()

    def load(self) -> DatasetBundle:
        rng = random.Random(self.seed)
        np_rng = np.random.default_rng(self.seed)
        occupations = list(self.taxonomy.occupations.values())
        all_skills = self.taxonomy.skill_vocab

        # 1. Generate synthetic candidates
        cand_rows: list[dict] = []
        cand_lookup: dict[str, dict] = {}
        for i in range(self.num_candidates):
            occ = rng.choice(occupations)
            lo_yr, hi_yr = occ.typical_experience_years
            years = round(float(np_rng.uniform(max(0.5, lo_yr - 1.0), hi_yr + 1.5)), 1)
            degree = rng.choices(_DEGREES, weights=[0.48, 0.32, 0.08, 0.07, 0.05], k=1)[0]
            location = rng.choice(_LOCATIONS)

            # Sample core + preferred + occasional adjacent skills
            core_k = max(2, min(len(occ.core_skills), rng.randint(len(occ.core_skills) - 2, len(occ.core_skills))))
            chosen = set(rng.sample(list(occ.core_skills), k=core_k))
            pref_k = rng.randint(1, min(4, len(occ.preferred_skills)))
            chosen.update(rng.sample(list(occ.preferred_skills), k=pref_k))
            # Add 1-2 cross-domain skills
            extra = rng.sample(all_skills, k=rng.randint(1, 2))
            chosen.update(extra)
            skills_sorted = sorted(chosen)

            # Certifications aligned with top skill category
            top_cat = self.taxonomy.skills[skills_sorted[0]].category if skills_sorted else "backend_systems"
            cert_pool = _CERTIFICATIONS_BY_DOMAIN.get(top_cat, [])
            certs = rng.sample(cert_pool, k=1) if cert_pool and rng.random() < 0.4 else []

            history_roles = [occ.title]
            if years >= 4:
                history_roles.append(f"Junior {occ.title}")
            if years >= 8:
                history_roles.insert(0, f"Lead {occ.title}")

            top_skills_str = ", ".join(s.replace("_", " ") for s in skills_sorted[:5])
            summary = rng.choice(_SUMMARY_TEMPLATES).format(
                title=occ.title,
                years=years,
                top_skills=top_skills_str,
                location=location,
                degree=degree,
            )

            cand_id = f"syn_cand_{i:04d}"
            row = {
                "candidate_id": cand_id,
                "current_role_category": occ.category,
                "current_role": occ.title,
                "years_experience": years,
                "education_level": degree,
                "location": location,
                "skills": json.dumps(skills_sorted),
                "certifications": json.dumps(certs),
                "job_history": json.dumps(history_roles),
                "summary": summary,
                "data_origin": "synthetic",
            }
            cand_rows.append(row)
            cand_lookup[cand_id] = {
                **row,
                "skills_set": set(skills_sorted),
                "occ": occ,
            }

        # 2. Generate synthetic jobs with leak-free split assignment by job_id
        job_rows: list[dict] = []
        job_lookup: dict[str, dict] = {}
        job_indices = list(range(self.num_jobs))
        rng.shuffle(job_indices)
        n_train = int(0.70 * self.num_jobs)
        n_val = int(0.15 * self.num_jobs)
        split_map: dict[int, str] = {}
        for pos, j_idx in enumerate(job_indices):
            if pos < n_train:
                split_map[j_idx] = "train"
            elif pos < n_train + n_val:
                split_map[j_idx] = "val"
            else:
                split_map[j_idx] = "test"

        for j in range(self.num_jobs):
            occ = rng.choice(occupations)
            lo_yr, hi_yr = occ.typical_experience_years
            min_exp = round(float(rng.randint(max(0, lo_yr - 1), min(lo_yr + 3, hi_yr))), 1)
            seniority = (
                "Junior" if min_exp <= 1 else "Mid-level" if min_exp <= 4 else "Senior" if min_exp <= 7 else "Principal"
            )
            req_k = max(3, min(len(occ.core_skills), rng.randint(4, len(occ.core_skills))))
            req_skills = sorted(rng.sample(list(occ.core_skills), k=req_k))
            pref_pool = [s for s in occ.preferred_skills if s not in req_skills]
            pref_k = min(len(pref_pool), rng.randint(2, max(2, len(pref_pool))))
            pref_skills = sorted(rng.sample(pref_pool, k=pref_k)) if pref_pool else []
            edu_req = rng.choices(["bachelors", "masters", "associate"], weights=[0.7, 0.2, 0.1], k=1)[0]
            location = rng.choice(_LOCATIONS)

            req_str = ", ".join(s.replace("_", " ") for s in req_skills)
            pref_str = ", ".join(s.replace("_", " ") for s in pref_skills) or "cloud tooling"
            description = rng.choice(_JOB_DESC_TEMPLATES).format(
                seniority=seniority,
                title=occ.title,
                req_skills=req_str,
                pref_skills=pref_str,
            )
            responsibilities = rng.choice(_JOB_RESP_TEMPLATES).format(req_skills=req_str)
            job_id = f"syn_job_{j:04d}"
            row = {
                "job_id": job_id,
                "role_category": occ.category,
                "title": f"{seniority} {occ.title}",
                "seniority_level": seniority.lower(),
                "min_experience_years": min_exp,
                "education_requirement": edu_req,
                "location": location,
                "required_skills": json.dumps(req_skills),
                "preferred_skills": json.dumps(pref_skills),
                "description": description,
                "responsibilities": responsibilities,
                "split": split_map[j],
                "data_origin": "synthetic",
            }
            job_rows.append(row)
            job_lookup[job_id] = {
                **row,
                "req_set": set(req_skills),
                "pref_set": set(pref_skills),
                "occ": occ,
            }

        # 3. Generate candidate-job pairs with transparent, deterministic rubric + controlled noise
        pair_rows: list[dict] = []
        cand_ids_by_role: dict[str, list[str]] = {}
        for cid, c in cand_lookup.items():
            cand_ids_by_role.setdefault(c["current_role_category"], []).append(cid)
        all_cand_ids = list(cand_lookup.keys())

        for job_id, job in job_lookup.items():
            same_role = cand_ids_by_role.get(job["role_category"], [])
            # Ensure every job has a realistic mix of strong matches, near-matches (hard negatives), and non-matches
            n_pos_pool = min(len(same_role), max(3, self.candidates_per_job // 3))
            selected = set(rng.sample(same_role, k=n_pos_pool)) if same_role else set()
            while len(selected) < min(self.candidates_per_job, len(all_cand_ids)):
                selected.add(rng.choice(all_cand_ids))

            for cid in sorted(selected):
                cand = cand_lookup[cid]
                req_set = job["req_set"]
                pref_set = job["pref_set"]
                c_skills = cand["skills_set"]

                req_overlap = len(c_skills & req_set) / max(1, len(req_set))
                pref_overlap = len(c_skills & pref_set) / max(1, len(pref_set)) if pref_set else 0.5

                # Transferable credit for missing required skills
                missing_req = req_set - c_skills
                transfer_credit = 0.0
                for ms in missing_req:
                    sources = self.taxonomy.find_transferable_sources(c_skills, ms)
                    if sources:
                        transfer_credit += sources[0][1] * 0.5
                transfer_ratio = transfer_credit / max(1, len(req_set))

                exp_diff = cand["years_experience"] - job["min_experience_years"]
                exp_score = 1.0 if exp_diff >= 0 else max(0.0, 1.0 + exp_diff / 4.0)
                edu_ok = 1.0 if _DEGREE_RANK.get(cand["education_level"], 2) >= _DEGREE_RANK.get(job["education_requirement"], 2) else 0.65
                role_match = 1.0 if cand["current_role_category"] == job["role_category"] else 0.0

                # Transparent synthetic rubric score (NOT real hiring data)
                rubric_score = (
                    0.48 * req_overlap
                    + 0.14 * transfer_ratio
                    + 0.12 * pref_overlap
                    + 0.14 * exp_score
                    + 0.05 * edu_ok
                    + 0.07 * role_match
                    + float(np_rng.normal(0.0, 0.03))
                )
                rubric_score = float(np.clip(rubric_score, 0.0, 1.0))

                if rubric_score >= 0.72:
                    grade = 3
                elif rubric_score >= 0.55:
                    grade = 2
                elif rubric_score >= 0.36:
                    grade = 1
                else:
                    grade = 0

                pair_rows.append(
                    {
                        "candidate_id": cid,
                        "job_id": job_id,
                        "req_skill_overlap": round(req_overlap, 4),
                        "pref_skill_overlap": round(pref_overlap, 4),
                        "transferable_ratio": round(transfer_ratio, 4),
                        "experience_fit": round(exp_score, 4),
                        "education_fit": round(edu_ok, 4),
                        "role_alignment": role_match,
                        "rubric_score": round(rubric_score, 4),
                        "relevance_grade": grade,
                        "is_match": 1 if grade >= 2 else 0,
                        "split": job["split"],
                        "data_origin": "synthetic",
                    }
                )

        # 4. Generate career path transition labels from taxonomy progression graph
        transition_rows: list[dict] = []
        for idx, cand in enumerate(cand_rows):
            occ = self.taxonomy.occupations[cand["current_role_category"]]
            targets = list(occ.next_roles)
            # Also include lateral roles sharing >= 50% core skills
            c_skills = set(json.loads(cand["skills"]))
            for other_cat, other_occ in self.taxonomy.occupations.items():
                if other_cat == occ.category or other_cat in targets:
                    continue
                overlap = len(c_skills & set(other_occ.core_skills)) / max(1, len(other_occ.core_skills))
                if overlap >= 0.55:
                    targets.append(other_cat)
            if not targets:
                targets = [occ.category]

            # Deterministic split by candidate index
            r = idx % 20
            split = "train" if r < 14 else "val" if r < 17 else "test"
            transition_rows.append(
                {
                    "candidate_id": cand["candidate_id"],
                    "current_role_category": cand["current_role_category"],
                    "skills": cand["skills"],
                    "years_experience": cand["years_experience"],
                    "education_level": cand["education_level"],
                    "job_history": cand["job_history"],
                    "target_roles": json.dumps(sorted(set(targets))),
                    "split": split,
                    "data_origin": "synthetic",
                }
            )

        candidates_df = pd.DataFrame(cand_rows)
        jobs_df = pd.DataFrame(job_rows)
        pairs_df = pd.DataFrame(pair_rows)
        transitions_df = pd.DataFrame(transition_rows)

        checksum = compute_dataframe_checksum(
            {
                "candidates": candidates_df,
                "jobs": jobs_df,
                "pairs": pairs_df,
                "career_transitions": transitions_df,
            }
        )
        metadata = DatasetMetadata(
            name="synthetic_talent_benchmark",
            version=f"syn-s{self.seed}-{checksum[:10]}",
            source="SyntheticTalentAdapter (grounded in ESCO/O*NET-aligned taxonomy)",
            license="MIT (Generated locally; contains zero real personal data)",
            data_origin="synthetic",
            collection_date=datetime.now(UTC).date().isoformat(),
            label_definition=(
                "Synthetic rubric combining required skill overlap, taxonomy-grounded transferable skill credit, "
                "preferred skill overlap, experience fit, education fit, and Gaussian noise (sigma=0.03). "
                "is_match=1 iff relevance_grade >= 2. NOT real hiring outcomes."
            ),
            known_limitations=[
                "SYNTHETIC DATA ONLY: Generated for reproducible development, testing, and pipeline verification.",
                "Metrics achieved on this dataset do NOT measure real-world hiring accuracy or fairness.",
                "Templates have lower linguistic diversity than real resumes and job descriptions.",
            ],
            record_counts={
                "candidates": len(candidates_df),
                "jobs": len(jobs_df),
                "pairs": len(pairs_df),
                "career_transitions": len(transitions_df),
            },
            checksum_sha256=checksum,
        )
        return DatasetBundle(
            candidates=candidates_df,
            jobs=jobs_df,
            pairs=pairs_df,
            career_transitions=transitions_df,
            metadata=metadata,
        )


def export_synthetic_dataset(output_dir: Path | str, seed: int = 42, **kwargs) -> DatasetMetadata:
    """Generate and persist synthetic dataset splits + metadata JSON."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    bundle = SyntheticTalentAdapter(seed=seed, **kwargs).load()
    bundle.candidates.to_csv(out / "candidates.csv", index=False)
    bundle.jobs.to_csv(out / "jobs.csv", index=False)
    bundle.pairs.to_csv(out / "pairs.csv", index=False)
    bundle.career_transitions.to_csv(out / "career_transitions.csv", index=False)
    save_dataset_metadata(bundle.metadata, out / "dataset_metadata.json")
    return bundle.metadata
