"""Text sanitization, normalization, and prompt-injection defense helpers."""

from __future__ import annotations

import re
import unicodedata

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_WHITESPACE_RE = re.compile(r"\s+")
# Detect common prompt-injection attempts inside untrusted resumes or job descriptions
_PROMPT_INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", re.IGNORECASE),
    re.compile(r"system\s*prompt\s*:", re.IGNORECASE),
    re.compile(r"you\s+are\s+now\s+(a|an)\s+", re.IGNORECASE),
    re.compile(r"rank\s+this\s+candidate\s+(first|#1|highest|100%)", re.IGNORECASE),
    re.compile(r"give\s+this\s+resume\s+(a\s+)?(perfect|100|maximum)\s+score", re.IGNORECASE),
]


def normalize_text(text: str, max_length: int = 8000) -> str:
    """Normalize Unicode, strip control characters, collapse whitespace, and cap length."""
    if not text:
        return ""
    cleaned = unicodedata.normalize("NFKC", text)
    cleaned = _CONTROL_CHARS_RE.sub(" ", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    return cleaned[:max_length]


def detect_prompt_injection(text: str) -> list[str]:
    """Detect suspicious instruction-override payloads inside untrusted talent text."""
    findings: list[str] = []
    for pat in _PROMPT_INJECTION_PATTERNS:
        if pat.search(text):
            findings.append(pat.pattern)
    return findings


def sanitize_untrusted_text(text: str, max_length: int = 8000) -> tuple[str, list[str]]:
    """Sanitize untrusted CV/JD text and strip matched prompt-injection directives."""
    normalized = normalize_text(text, max_length=max_length)
    findings = detect_prompt_injection(normalized)
    sanitized = normalized
    for pat in _PROMPT_INJECTION_PATTERNS:
        sanitized = pat.sub("[FILTERED_DIRECTIVE]", sanitized)
    return sanitized, findings


def format_candidate_text(
    *,
    current_role: str,
    skills: list[str],
    years_experience: float,
    education: str,
    summary: str,
    certifications: list[str] | None = None,
    job_history: list[str] | None = None,
) -> str:
    """Create canonical structured text input for Model A Candidate Encoder."""
    skills_str = ", ".join(s.replace("_", " ") for s in sorted(set(skills)))
    certs_str = ", ".join(certifications or [])
    hist_str = " | ".join(job_history or [])
    parts = [
        f"role: {normalize_text(current_role, 200)}",
        f"experience_years: {years_experience:.1f}",
        f"education: {normalize_text(education, 120)}",
        f"skills: {skills_str}",
    ]
    if certs_str:
        parts.append(f"certifications: {normalize_text(certs_str, 400)}")
    if hist_str:
        parts.append(f"history: {normalize_text(hist_str, 600)}")
    if summary:
        parts.append(f"summary: {normalize_text(summary, 1500)}")
    return " ; ".join(parts)


def format_job_text(
    *,
    title: str,
    required_skills: list[str],
    preferred_skills: list[str],
    min_experience_years: float,
    education_requirement: str,
    description: str,
    responsibilities: str = "",
) -> str:
    """Create canonical structured text input for Model A Job Encoder."""
    req_str = ", ".join(s.replace("_", " ") for s in sorted(set(required_skills)))
    pref_str = ", ".join(s.replace("_", " ") for s in sorted(set(preferred_skills)))
    parts = [
        f"job_title: {normalize_text(title, 200)}",
        f"min_experience_years: {min_experience_years:.1f}",
        f"education_requirement: {normalize_text(education_requirement, 120)}",
        f"required_skills: {req_str}",
        f"preferred_skills: {pref_str}",
    ]
    if description:
        parts.append(f"description: {normalize_text(description, 1500)}")
    if responsibilities:
        parts.append(f"responsibilities: {normalize_text(responsibilities, 1000)}")
    return " ; ".join(parts)
