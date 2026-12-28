"""Deterministic, prompt-injection-safe resume parser producing structured candidate data."""

from __future__ import annotations

import io
import re
import zipfile
from dataclasses import dataclass, field
from xml.etree import ElementTree

from ml.datasets.taxonomy import TalentTaxonomy, get_taxonomy
from ml.preprocessing.text import sanitize_untrusted_text

_YEARS_RE = re.compile(r"(\d{1,2}(?:\.\d)?)\+?\s*(?:years?|yrs?)\s+(?:of\s+)?(?:experience|exp)", re.IGNORECASE)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_DEGREE_PATTERNS = [
    ("phd", re.compile(r"\b(ph\.?d\.?|doctorate|doctoral)\b", re.IGNORECASE)),
    ("masters", re.compile(r"\b(m\.?s\.?|m\.?sc\.?|master(?:'s)?|mba)\b", re.IGNORECASE)),
    ("bachelors", re.compile(r"\b(b\.?s\.?|b\.?sc\.?|b\.?eng\.?|bachelor(?:'s)?)\b", re.IGNORECASE)),
    ("associate", re.compile(r"\b(associate(?:'s)?\s+degree)\b", re.IGNORECASE)),
]


@dataclass
class ParsedResume:
    sanitized_text: str
    extracted_skills: list[dict[str, str]]
    estimated_years_experience: float
    detected_education: str
    detected_email: str | None
    prompt_injection_flags: list[str] = field(default_factory=list)
    summary_excerpt: str = ""


def extract_text_from_bytes(content: bytes, extension: str) -> str:
    """Safely extract text from .txt, .docx, or simple .pdf uploads without executing code."""
    ext = extension.lower()
    if ext == ".txt":
        return content.decode("utf-8", errors="replace")
    if ext == ".docx":
        try:
            with zipfile.ZipFile(io.BytesIO(content)) as zf:
                if "word/document.xml" not in zf.namelist():
                    return ""
                xml_bytes = zf.read("word/document.xml")
                root = ElementTree.fromstring(xml_bytes)  # noqa: S314 - bounded ZIP entry
                texts = [elem.text for elem in root.iter() if elem.text]
                return " ".join(texts)
        except Exception:
            return ""
    if ext == ".pdf":
        # Lightweight deterministic ASCII/UTF-8 text stream extractor (avoids vulnerable external binaries)
        raw = content.decode("latin-1", errors="ignore")
        chunks = re.findall(r"\(([^()]{2,200})\)", raw)
        if chunks:
            return " ".join(chunks)
        printable = re.findall(r"[A-Za-z0-9@.,:+/#\-\s]{6,}", raw)
        return " ".join(printable[:200])
    return ""


def parse_resume_text(raw_text: str, taxonomy: TalentTaxonomy | None = None) -> ParsedResume:
    """Parse untrusted resume text into normalized skills, experience, education, and security flags."""
    tax = taxonomy or get_taxonomy()
    sanitized, injection_flags = sanitize_untrusted_text(raw_text, max_length=16000)

    skills_pairs = tax.extract_skills_from_text(sanitized)
    extracted_skills = [
        {"canonical_name": name, "taxonomy_id": tax_id} for name, tax_id in skills_pairs
    ]

    years_matches = [float(m.group(1)) for m in _YEARS_RE.finditer(sanitized)]
    estimated_years = min(45.0, max(years_matches)) if years_matches else 0.0

    detected_edu = "bachelors"
    for level, pat in _DEGREE_PATTERNS:
        if pat.search(sanitized):
            detected_edu = level
            break

    email_match = _EMAIL_RE.search(sanitized)
    detected_email = email_match.group(0) if email_match else None

    summary_excerpt = sanitized[:600]
    return ParsedResume(
        sanitized_text=sanitized,
        extracted_skills=extracted_skills,
        estimated_years_experience=estimated_years,
        detected_education=detected_edu,
        detected_email=detected_email,
        prompt_injection_flags=injection_flags,
        summary_excerpt=summary_excerpt,
    )
