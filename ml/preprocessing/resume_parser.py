"""Hardened, prompt-injection-safe resume parser with DOCX ZIP-bomb defense & pypdf support (F-11)."""

from __future__ import annotations

import io
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from xml.etree import ElementTree

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from ml.datasets.taxonomy import TalentTaxonomy, get_taxonomy
from ml.preprocessing.text import sanitize_untrusted_text

MAX_DOCX_COMPRESSED_BYTES = 5 * 1024 * 1024  # 5 MiB
MAX_DOCX_UNCOMPRESSED_TOTAL_BYTES = 10 * 1024 * 1024  # 10 MiB
MAX_DOCX_SINGLE_ENTRY_BYTES = 5 * 1024 * 1024  # 5 MiB
MAX_DOCX_ENTRIES = 200
MAX_DOCX_COMPRESSION_RATIO = 100.0
MAX_PDF_PAGES = 50
MAX_EXTRACTED_TEXT_CHARS = 100_000

_YEARS_RE = re.compile(r"(\d{1,2}(?:\.\d)?)\+?\s*(?:years?|yrs?)\s+(?:of\s+)?(?:experience|exp)", re.IGNORECASE)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_DEGREE_PATTERNS = [
    ("phd", re.compile(r"\b(ph\.?d\.?|doctorate|doctoral)\b", re.IGNORECASE)),
    ("masters", re.compile(r"\b(m\.?s\.?|m\.?sc\.?|master(?:'s)?|mba)\b", re.IGNORECASE)),
    ("bachelors", re.compile(r"\b(b\.?s\.?|b\.?sc\.?|b\.?eng\.?|bachelor(?:'s)?)\b", re.IGNORECASE)),
    ("associate", re.compile(r"\b(associate(?:'s)?\s+degree)\b", re.IGNORECASE)),
]


class DocumentSecurityError(ValueError):
    """Raised when an uploaded DOCX/PDF fails structural, ZIP-bomb, encryption, or parser checks."""


@dataclass
class DocumentExtractionResult:
    text: str
    page_count: int = 1
    requires_ocr: bool = False
    warnings: list[str] = field(default_factory=list)


@dataclass
class ParsedResume:
    sanitized_text: str
    extracted_skills: list[dict[str, str]]
    estimated_years_experience: float
    detected_education: str
    detected_email: str | None
    prompt_injection_flags: list[str] = field(default_factory=list)
    summary_excerpt: str = ""
    requires_ocr: bool = False


def _validate_docx_archive(zf: zipfile.ZipFile, compressed_size: int) -> None:
    if compressed_size > MAX_DOCX_COMPRESSED_BYTES:
        raise DocumentSecurityError("DOCX exceeds maximum compressed archive size.")

    infos = zf.infolist()
    if len(infos) == 0:
        raise DocumentSecurityError("DOCX archive is empty.")
    if len(infos) > MAX_DOCX_ENTRIES:
        raise DocumentSecurityError(
            f"DOCX archive contains {len(infos)} entries (limit: {MAX_DOCX_ENTRIES})."
        )

    seen_names: set[str] = set()
    total_uncompressed = 0
    for info in infos:
        name = info.filename
        if name in seen_names:
            raise DocumentSecurityError(f"Duplicate ZIP entry detected in DOCX: '{name}'.")
        seen_names.add(name)

        # Reject encrypted ZIP entries
        if info.flag_bits & 0x1:
            raise DocumentSecurityError("Encrypted DOCX/ZIP archives are not permitted.")

        # Reject path traversal or absolute paths
        norm_name = name.replace("\\", "/")
        parts = PurePosixPath(norm_name).parts
        if (
            norm_name.startswith("/")
            or ":" in norm_name
            or ".." in parts
        ):
            raise DocumentSecurityError(f"Suspicious archive path traversal entry: '{name}'.")

        if info.file_size > MAX_DOCX_SINGLE_ENTRY_BYTES:
            raise DocumentSecurityError(
                f"DOCX entry '{name}' exceeds single-entry uncompressed size limit."
            )
        total_uncompressed += info.file_size
        if total_uncompressed > MAX_DOCX_UNCOMPRESSED_TOTAL_BYTES:
            raise DocumentSecurityError("DOCX archive exceeds total uncompressed size limit (ZIP-bomb guard).")

        if info.compress_size > 0:
            ratio = info.file_size / float(info.compress_size)
            if ratio > MAX_DOCX_COMPRESSION_RATIO and info.file_size > 65536:
                raise DocumentSecurityError(
                    f"DOCX entry '{name}' exceeds safe compression ratio ({ratio:.1f}x)."
                )


def _read_bounded_zip_entry(zf: zipfile.ZipFile, entry_name: str, max_bytes: int) -> bytes:
    """Stream-read a ZIP entry with a hard decompressed byte cap (does not trust ZIP headers)."""
    chunks: list[bytes] = []
    total = 0
    with zf.open(entry_name, "r") as stream:
        while True:
            chunk = stream.read(65536)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise DocumentSecurityError("DOCX entry exceeded decompressed byte cap during streaming.")
            chunks.append(chunk)
    return b"".join(chunks)


def _extract_docx_document(content: bytes) -> DocumentExtractionResult:
    try:
        zf = zipfile.ZipFile(io.BytesIO(content))
    except zipfile.BadZipFile as exc:
        raise DocumentSecurityError("Uploaded DOCX is not a valid ZIP archive.") from exc

    with zf:
        _validate_docx_archive(zf, len(content))
        if "word/document.xml" not in zf.namelist():
            raise DocumentSecurityError("DOCX archive is missing required 'word/document.xml'.")

        xml_bytes = _read_bounded_zip_entry(zf, "word/document.xml", MAX_DOCX_SINGLE_ENTRY_BYTES)
        # Reject XML entity / DTD expansion payloads (billion laughs / XXE)
        head_lower = xml_bytes[:4096].lower()
        if b"<!doctype" in head_lower or b"<!entity" in head_lower:
            raise DocumentSecurityError("Disallowed XML DOCTYPE/ENTITY declaration in DOCX.")

        try:
            root = ElementTree.fromstring(xml_bytes)  # noqa: S314 - bounded + DTD/ENTITY blocked
        except ElementTree.ParseError as exc:
            raise DocumentSecurityError("Malformed XML inside DOCX document.") from exc

        texts = [elem.text.strip() for elem in root.iter() if elem.text and elem.text.strip()]
        combined = " ".join(texts)[:MAX_EXTRACTED_TEXT_CHARS]
        return DocumentExtractionResult(text=combined, page_count=1, requires_ocr=False)


def _extract_pdf_document(content: bytes) -> DocumentExtractionResult:
    try:
        reader = PdfReader(io.BytesIO(content), strict=False)
    except (PdfReadError, ValueError, OSError) as exc:
        raise DocumentSecurityError(f"Malformed or unreadable PDF document: {exc}") from exc

    if reader.is_encrypted:
        raise DocumentSecurityError("Encrypted PDF documents are not supported.")

    num_pages = len(reader.pages)
    if num_pages == 0:
        raise DocumentSecurityError("PDF document contains zero pages.")
    if num_pages > MAX_PDF_PAGES:
        raise DocumentSecurityError(
            f"PDF exceeds maximum allowed page count ({num_pages} > {MAX_PDF_PAGES})."
        )

    page_texts: list[str] = []
    total_chars = 0
    for page in reader.pages:
        try:
            txt = (page.extract_text() or "").strip()
        except Exception as exc:
            raise DocumentSecurityError(f"Failed to extract PDF page content: {exc}") from exc
        if txt:
            remaining = MAX_EXTRACTED_TEXT_CHARS - total_chars
            if remaining <= 0:
                break
            clipped = txt[:remaining]
            page_texts.append(clipped)
            total_chars += len(clipped)

    combined = "\n".join(page_texts).strip()
    if not combined:
        # Image-only PDF: explicitly classify as requiring OCR rather than pretending it parsed cleanly
        return DocumentExtractionResult(
            text="",
            page_count=num_pages,
            requires_ocr=True,
            warnings=["PDF contains no extractable text layer; OCR is required."],
        )
    return DocumentExtractionResult(text=combined, page_count=num_pages, requires_ocr=False)


def extract_document(content: bytes, extension: str) -> DocumentExtractionResult:
    """Safely validate and extract text from .txt, .docx, or .pdf bytes."""
    ext = extension.lower()
    if ext == ".txt":
        return DocumentExtractionResult(
            text=content.decode("utf-8", errors="replace")[:MAX_EXTRACTED_TEXT_CHARS],
            page_count=1,
            requires_ocr=False,
        )
    if ext == ".docx":
        return _extract_docx_document(content)
    if ext == ".pdf":
        return _extract_pdf_document(content)
    raise DocumentSecurityError(f"Unsupported document extension: '{extension}'.")


def extract_text_from_bytes(content: bytes, extension: str) -> str:
    """Safely extract text from .txt, .docx, or .pdf uploads without executing code."""
    return extract_document(content, extension).text


def parse_resume_text(
    raw_text: str,
    taxonomy: TalentTaxonomy | None = None,
    *,
    requires_ocr: bool = False,
) -> ParsedResume:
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
        requires_ocr=requires_ocr,
    )
