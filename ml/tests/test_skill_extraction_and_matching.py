"""Regression tests for requirement segmentation, descriptive skill canonicalization,
non-skill separation, hallucination prevention, and end-to-end Model A / Model B matching.
"""

from __future__ import annotations

import pytest

from ml.datasets.taxonomy import get_taxonomy
from ml.features.ranking_contract import (
    RANKING_FEATURE_CONTRACT_VERSION,
    extract_canonical_ranking_features,
    get_ranking_feature_contract_metadata,
)
from ml.inference.engine import CandidatePayload, InferenceEngine, JobPayload
from ml.preprocessing.resume_parser import parse_resume_text
from ml.preprocessing.skill_extractor import (
    extract_candidate_skills_from_sections,
    extract_skills_from_entry,
    normalize_skill_list,
    parse_job_description,
    segment_requirement_text,
)


def test_multiple_skills_in_single_sentence_and_separators() -> None:
    tax = get_taxonomy()
    raw = "Strong proficiency in Python. Experience with PyTorch; FastAPI, PostgreSQL and Redis."
    clauses = segment_requirement_text(raw)
    assert len(clauses) >= 5

    extracted, _ = extract_skills_from_entry(raw, tax, requirement_type="required")
    names = {s.canonical_name for s in extracted}
    assert names == {"python", "pytorch", "fastapi", "postgresql", "redis"}
    assert all(s.taxonomy_id is not None for s in extracted)
    # Never produce a merged compound sentence
    assert not any("strong_proficiency" in n or "._" in n for n in names)


def test_descriptive_skill_phrases_map_to_canonical_taxonomy_skills() -> None:
    tax = get_taxonomy()
    cases = [
        ("Strong proficiency in Python.", "python", "ESCO-SK-PY"),
        ("Experience with PyTorch.", "pytorch", "ESCO-SK-TORCH"),
        ("Knowledge of Transformers.", "deep_learning", "ESCO-SK-DL"),
        ("Hands-on experience with RAG and FastAPI.", None, None),
    ]
    for phrase, expected_canon, expected_id in cases[:3]:
        extracted, _ = extract_skills_from_entry(phrase, tax)
        assert len(extracted) == 1
        assert extracted[0].canonical_name == expected_canon
        assert extracted[0].taxonomy_id == expected_id

    rag_extracted, _ = extract_skills_from_entry(cases[3][0], tax)
    rag_names = {s.canonical_name for s in rag_extracted}
    assert rag_names == {"information_retrieval", "fastapi"}


def test_python_vs_pytorch_and_pytorch_vs_tensorflow_distinction() -> None:
    tax = get_taxonomy()
    py_only, _ = extract_skills_from_entry("Strong proficiency in Python.", tax)
    assert [s.canonical_name for s in py_only] == ["python"]

    pt_only, _ = extract_skills_from_entry("Experience with PyTorch.", tax)
    assert [s.canonical_name for s in pt_only] == ["pytorch"]

    tf_only, _ = extract_skills_from_entry("Experience with TensorFlow.", tax)
    assert [s.canonical_name for s in tf_only] == ["tensorflow"]

    # Ranking feature check: PyTorch-only candidate vs TensorFlow required job has 0 direct overlap + transferable credit
    vec = extract_canonical_ranking_features(
        candidate_skills=["pytorch"],
        candidate_years=4.0,
        candidate_education="bachelors",
        candidate_role_category="ml_engineer",
        job_required_skills=["tensorflow"],
        job_preferred_skills=[],
        job_min_years=3.0,
        job_education="bachelors",
        job_role_category="ml_engineer",
        semantic_similarity=0.5,
        calibrated_confidence=0.6,
        taxonomy=tax,
    )
    req_overlap = vec[2]
    transferable_ratio = vec[4]
    assert req_overlap == pytest.approx(0.0)
    assert transferable_ratio > 0.0  # PyTorch -> TensorFlow grounded transfer edge


def test_programming_language_vs_spoken_languages_and_non_skill_preservation() -> None:
    tax = get_taxonomy()
    jd = (
        "Senior level. "
        "Minimum 5+ years of experience. "
        "Bachelor's degree in Computer Science. "
        "AWS Certified Solutions Architect. "
        "Programming languages: Python. "
        "Fluent in English and Arabic. "
        "Preferred: Docker and Kubernetes."
    )
    parsed = parse_job_description(jd, taxonomy=tax)
    req_names = {s.canonical_name for s in parsed.required_skills}
    pref_names = {s.canonical_name for s in parsed.preferred_skills}

    assert req_names == {"python"}
    assert pref_names == {"docker", "kubernetes"}
    # Spoken languages, education, certifications, seniority, years must NOT pollute skills
    all_skills = req_names | pref_names
    assert not (all_skills & {"english", "arabic", "bachelors", "senior"})
    assert "english" in parsed.spoken_languages
    assert "arabic" in parsed.spoken_languages
    assert parsed.min_experience_years == pytest.approx(5.0)
    assert parsed.detected_education == "bachelors"
    assert len(parsed.certifications) >= 1
    assert len(parsed.seniority_signals) >= 1


def test_candidate_cv_skills_across_projects_experience_and_deduplication() -> None:
    tax = get_taxonomy()
    extracted = extract_candidate_skills_from_sections(
        explicit_skills=["Python", "Strong experience with PyTorch"],
        summary="AI engineer building RAG systems with Python and Transformers.",
        experience_texts=[
            "ML Engineer: Built production FastAPI microservices backed by PostgreSQL and Redis.",
            "Personal Project: Trained Deep Learning models in PyTorch and Python.",
        ],
        taxonomy=tax,
    )
    names = [s.canonical_name for s in extracted]
    # Deduplicated: no repeated canonical names
    assert len(names) == len(set(names))
    assert {
        "python",
        "pytorch",
        "deep_learning",
        "fastapi",
        "information_retrieval",
        "postgresql",
        "redis",
    }.issubset(set(names))


def test_unknown_skills_and_prose_false_positives_are_not_hallucinated() -> None:
    tax = get_taxonomy()
    # Prose with "CV", "go to", "in search of", "the rest of", and unknown tool "QuantumFluxDB"
    prose = (
        "Candidate CV is ready to go beyond expectations in search of the rest of the team. "
        "Also evaluated QuantumFluxDB in a lab."
    )
    parsed = parse_resume_text(prose, tax)
    extracted_names = {s["canonical_name"] for s in parsed.extracted_skills}
    # Must NOT hallucinate computer_vision ("CV"), go ("go beyond"), information_retrieval ("search"), rest_api ("rest")
    assert extracted_names == set()

    # Explicit unknown skill keeps a clean slug with taxonomy_id=None (never hallucinated to an unrelated ESCO skill)
    unknown_sk, _ = extract_skills_from_entry("Experience with QuantumFluxDB", tax, allow_unknown_concise=True)
    assert len(unknown_sk) == 1
    assert unknown_sk[0].canonical_name == "quantumfluxdb"
    assert unknown_sk[0].taxonomy_id is None


def test_mixed_arabic_and_english_job_description() -> None:
    tax = get_taxonomy()
    mixed_jd = (
        "المتطلبات: خبرة قوية في Python و PyTorch. معرفة بـ FastAPI، PostgreSQL و Redis. "
        "بكالوريوس علوم حاسب، خبرة 4 سنوات، إجادة اللغة الإنجليزية والعربية.\n"
        "يفضل: Docker و Kubernetes."
    )
    parsed = parse_job_description(mixed_jd, taxonomy=tax)
    req_names = {s.canonical_name for s in parsed.required_skills}
    pref_names = {s.canonical_name for s in parsed.preferred_skills}

    assert {"python", "pytorch", "fastapi", "postgresql", "redis"}.issubset(req_names)
    assert {"docker", "kubernetes"}.issubset(pref_names)
    assert req_names.isdisjoint(pref_names)
    assert parsed.detected_education == "bachelors"
    assert parsed.min_experience_years == pytest.approx(4.0)
    assert "الإنجليزية" in parsed.spoken_languages or "العربية" in parsed.spoken_languages


def test_legacy_compound_skill_healing_and_end_to_end_matching_pipeline() -> None:
    tax = get_taxonomy()
    # Verify exact 64-skill taxonomy vocabulary and ranking feature contract SHA remain untouched
    assert len(tax.skill_vocab) == 64
    meta = get_ranking_feature_contract_metadata()
    assert meta["contract_version"] == RANKING_FEATURE_CONTRACT_VERSION
    assert meta["num_features"] == 10

    # Heal legacy already-stored mangled string from the reported failure
    healed = normalize_skill_list(["strong_proficiency_in_python._experience_with_pytorch"], tax)
    assert healed == ["python", "pytorch"]

    # Re-run exact reported scenario through real registered models (matching:v2 & ranking:v3)
    cand = CandidatePayload(
        candidate_id="cand-e2e-real",
        current_role="ML Engineer",
        skills=["Python", "PyTorch", "Deep Learning", "Transformers", "FastAPI", "RAG", "PostgreSQL", "Redis"],
        years_experience=4.0,
        education_level="bachelors",
        summary=(
            "ML Engineer experienced in Python, PyTorch, Deep Learning, Transformers, "
            "FastAPI, RAG, PostgreSQL, and Redis."
        ),
    )
    job = JobPayload(
        job_id="job-e2e-real",
        title="Machine Learning Engineer",
        required_skills=["Strong proficiency in Python. Experience with PyTorch."],
        preferred_skills=["Experience with Docker and Kubernetes"],
        min_experience_years=3.0,
        education_requirement="bachelors",
        description="Strong proficiency in Python. Experience with PyTorch.",
    )

    eng = InferenceEngine(registry_dir="models_store", device="cpu")
    eng.load_all_available()
    try:
        m = eng.score_match(cand, job, model_version="v2")
        exp = m["explanation"]
        assert exp["matched_required_skills"] == ["python", "pytorch"]
        assert exp["missing_required_skills"] == []
        assert "Matched 2/2 required skills" in exp["summary"]
        assert "strong_proficiency" not in exp["summary"]

        # Genuinely missing required skill (kubernetes) must still be reported as missing
        job_with_missing = JobPayload(
            job_id="job-e2e-missing",
            title="Machine Learning Engineer",
            required_skills=["Strong proficiency in Python. Experience with PyTorch. Experience with Kubernetes."],
            preferred_skills=[],
            min_experience_years=3.0,
            education_requirement="bachelors",
            description="Strong proficiency in Python. Experience with PyTorch. Experience with Kubernetes.",
        )
        m_miss = eng.score_match(cand, job_with_missing, model_version="v2")
        assert m_miss["explanation"]["matched_required_skills"] == ["python", "pytorch"]
        assert m_miss["explanation"]["missing_required_skills"] == ["kubernetes"]

        # Model B ranking must reflect full required-skill overlap and improve over corrupted input
        r = eng.rank_candidates([cand], job, matching_version="v2", ranking_version="v3")
        top = r["ranked_candidates"][0]
        assert top["explanation"]["matched_required_skills"] == ["python", "pytorch"]
        assert top["explanation"]["missing_required_skills"] == []
    finally:
        eng.shutdown()
