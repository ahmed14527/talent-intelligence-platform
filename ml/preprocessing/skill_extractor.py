"""Deterministic requirement segmentation, non-skill classification, and taxonomy skill extraction.

Prevents multi-skill descriptive requirements (e.g., "Strong proficiency in Python. Experience with PyTorch")
from collapsing into mangled compound strings like
"strong_proficiency_in_python._experience_with_pytorch", while preserving clear separation between:
  - Canonical technical/professional skills (required vs. preferred)
  - Experience & years-of-experience requirements
  - Education requirements
  - Certifications
  - Spoken languages (distinct from programming languages)
  - Seniority signals

Supports English and mixed Arabic/English job descriptions and CVs without external LLM calls
or hallucinated skills.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

from ml.datasets.taxonomy import TalentTaxonomy, get_taxonomy

# Dotted/slashed technical tokens and degree abbreviations protected before sentence splitting
_PROTECTED_TOKENS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bnode\.js\b", re.IGNORECASE), "__TOK_NODEJS__"),
    (re.compile(r"\breact\.js\b", re.IGNORECASE), "__TOK_REACTJS__"),
    (re.compile(r"\bvue\.js\b", re.IGNORECASE), "__TOK_VUEJS__"),
    (re.compile(r"\bnext\.js\b", re.IGNORECASE), "__TOK_NEXTJS__"),
    (re.compile(r"\basp\.net\b", re.IGNORECASE), "__TOK_ASPNET__"),
    (re.compile(r"(?<!\w)\.net\b", re.IGNORECASE), "__TOK_DOTNET__"),
    (re.compile(r"\bci/cd\b", re.IGNORECASE), "__TOK_CICD__"),
    (re.compile(r"\ba/b\s+testing\b", re.IGNORECASE), "__TOK_ABTEST__"),
    (re.compile(r"\bph\.d\.?", re.IGNORECASE), "__TOK_PHD__"),
    (re.compile(r"\bm\.sc\.?", re.IGNORECASE), "__TOK_MSC__"),
    (re.compile(r"\bb\.sc\.?", re.IGNORECASE), "__TOK_BSC__"),
    (re.compile(r"\bm\.s\.", re.IGNORECASE), "__TOK_MS__"),
    (re.compile(r"\bb\.s\.", re.IGNORECASE), "__TOK_BS__"),
    (re.compile(r"\bb\.eng\.?", re.IGNORECASE), "__TOK_BENG__"),
    (re.compile(r"\be\.g\.", re.IGNORECASE), "__TOK_EG__"),
    (re.compile(r"\bi\.e\.", re.IGNORECASE), "__TOK_IE__"),
    # Protect decimals / version numbers like 3.5, 3.12, 2.0
    (re.compile(r"(\d+)\.(\d+)"), r"\1__DOT__\2"),
)

_RESTORE_MAP: tuple[tuple[str, str], ...] = (
    ("__TOK_NODEJS__", "node.js"),
    ("__TOK_REACTJS__", "react.js"),
    ("__TOK_VUEJS__", "vue.js"),
    ("__TOK_NEXTJS__", "next.js"),
    ("__TOK_ASPNET__", "asp.net"),
    ("__TOK_DOTNET__", ".net"),
    ("__TOK_CICD__", "ci/cd"),
    ("__TOK_ABTEST__", "a/b testing"),
    ("__TOK_PHD__", "ph.d."),
    ("__TOK_MSC__", "m.sc."),
    ("__TOK_BSC__", "b.sc."),
    ("__TOK_MS__", "m.s."),
    ("__TOK_BS__", "b.s."),
    ("__TOK_BENG__", "b.eng."),
    ("__TOK_EG__", "e.g."),
    ("__TOK_IE__", "i.e."),
    ("__DOT__", "."),
)

# Clause & skill list delimiters (English + Arabic punctuation, bullets, conjunctions)
_BULLET_LINE_RE = re.compile(r"(?:^|\n)\s*(?:[-*•▪▫●○–—]|\d+[.)])\s+")
_PRIMARY_SPLIT_RE = re.compile(
    r"(?:\r?\n+|[;؛|•▪●]|(?:\.(?:\s+|$))|[۔!?]+(?:\s+|$)|[,،]+(?:\s+|$))"
)
_CONJUNCTION_SPLIT_RE = re.compile(
    r"(?:\s+(?:and|or|plus|as\s+well\s+as|along\s+with|including)\s+|"
    r"\s+و\s+|(?<=\s)و(?=[A-Za-z]))",
    re.IGNORECASE,
)

# Descriptive boilerplate prefixes & suffixes to strip when isolating standalone unknown skills
_BOILERPLATE_PREFIX_RE = re.compile(
    r"^(?:"
    r"(?:strong|deep|solid|proven|extensive|demonstrated|excellent|good|working|practical|hands[\s\-]on|prior|advanced|expert|production)?\s*"
    r"(?:proficiency|proficient|experience|experienced|knowledge|familiarity|familiar|expertise|background|understanding|competency|skills?|mastery|fluency|exposure|track\s+record)\s+"
    r"(?:in|with|of|using|on|building|developing|deploying|working\s+with)?\s*"
    r"|(?:ability\s+to\s+(?:work\s+with|use|build\s+with|develop\s+in|write))\s+"
    r"|(?:must\s+have|required|preferred|nice\s+to\s+have|bonus|desired|mandatory|essential)\s*[:\-]?\s*"
    r"|(?:programming\s+languages?|frameworks?|tools?|technologies|tech\s+stack|databases?)\s*[:\-]\s*"
    r"|(?:خبرة\s+(?:قوية|عملية|متقدمة|جيدة)?\s*(?:في|بـ|مع)\s*)"
    r"|(?:إجادة\s*(?:تامة\s*)?(?:لـ|في|للغة|لغة)?\s*)"
    r"|(?:معرفة\s*(?:جيدة|قوية|عملية)?\s*(?:بـ|في|ب)\s*)"
    r"|(?:مهارات\s*(?:قوية)?\s*(?:في|بـ)?\s*)"
    r")+",
    re.IGNORECASE,
)
_BOILERPLATE_SUFFIX_RE = re.compile(
    r"\s+(?:experience|proficiency|skills?|knowledge|expertise|background|required|preferred|mandatory|a\s+plus|is\s+a\s+plus|in\s+production)$",
    re.IGNORECASE,
)

# Non-skill requirement detectors
_YEARS_REQ_RE = re.compile(
    r"(?:\b(\d{1,2}(?:\.\d)?)\+?\s*(?:to\s+\d{1,2}\s+)?(?:years?|yrs?)\b|"
    r"(?:خبرة\s*(?:لا\s+تقل\s+عن\s*)?(\d{1,2})\s*(?:سنوات|سنة|أعوام)))",
    re.IGNORECASE,
)
_EDUCATION_RE = re.compile(
    r"\b(?:bachelor(?:'s)?|master(?:'s)?|ph\.?d\.?|doctorate|doctoral|mba|b\.?sc\.?|m\.?sc\.?|b\.?s\.?|m\.?s\.?|b\.?eng\.?|associate(?:'s)?\s+degree|degree\s+in|university\s+degree)\b|"
    r"(?:بكالوريوس|ماجستير|دكتوراه|درجة\s+جامعية)",
    re.IGNORECASE,
)
_CERTIFICATION_RE = re.compile(
    r"\b(?:certified|certification|certificate|aws\s+certified|gcp\s+certified|azure\s+certified|cka|ckad|cks|pmp|cissp|cism|ccna|comptia|scrum\s+master\s+certified)\b|"
    r"(?:شهادة\s+معتمدة|معتمد\s+من)",
    re.IGNORECASE,
)
_SPOKEN_LANGUAGES: frozenset[str] = frozenset(
    {
        "english",
        "arabic",
        "french",
        "german",
        "spanish",
        "italian",
        "portuguese",
        "chinese",
        "mandarin",
        "japanese",
        "korean",
        "russian",
        "turkish",
        "hindi",
        "urdu",
        "dutch",
        "swedish",
        "polish",
        "العربية",
        "الإنجليزية",
        "الانجليزية",
        "الفرنسية",
        "الألمانية",
    }
)
_SPOKEN_LANG_CONTEXT_RE = re.compile(
    r"\b(?:fluent|fluency|native|bilingual|spoken\s+languages?|written\s+and\s+spoken|communication\s+in|proficiency\s+in\s+(?:english|arabic|french|german|spanish))\b|"
    r"(?:اللغة\s+العربية|اللغة\s+الإنجليزية|اللغة\s+الانجليزية|إجادة\s+اللغة|تحدث\s+وكتابة)",
    re.IGNORECASE,
)
_SENIORITY_RE = re.compile(
    r"^\s*(?:junior|mid[\s\-]?level|senior|staff|principal|lead|entry[\s\-]?level|intern|director|vp|manager|head\s+of)(?:\s+(?:level|role|position|engineer|developer))?\s*$",
    re.IGNORECASE,
)

# Section headers separating required vs preferred inside free-text job descriptions
_PREFERRED_HEADER_RE = re.compile(
    r"(?:^|\n)\s*(?:preferred|nice[\s\-]to[\s\-]have|bonus|desired|good\s+to\s+have|plus|يفضل|مهارات\s+إضافية|ميزة\s+إضافية)\s*(?:skills?|qualifications?|requirements?)?\s*[:\-]?",
    re.IGNORECASE,
)
_REQUIRED_HEADER_RE = re.compile(
    r"(?:^|\n)\s*(?:required|must[\s\-]have|minimum|essential|qualifications?|requirements?|المتطلبات|المهارات\s+المطلوبة)\s*(?:skills?|qualifications?|requirements?)?\s*[:\-]?",
    re.IGNORECASE,
)

# Generic non-skill words that must never become standalone unknown skills
_NON_SKILL_STOPWORDS: frozenset[str] = frozenset(
    {
        "experience",
        "proficiency",
        "strong",
        "skills",
        "skill",
        "knowledge",
        "ability",
        "required",
        "preferred",
        "minimum",
        "years",
        "year",
        "degree",
        "education",
        "bachelors",
        "masters",
        "phd",
        "language",
        "languages",
        "spoken",
        "fluent",
        "native",
        "communication",
        "teamwork",
        "collaboration",
        "problem",
        "solving",
        "problem solving",
        "software",
        "engineering",
        "software engineering",
        "computer",
        "science",
        "computer science",
        "development",
        "production",
        "systems",
        "candidate",
        "role",
        "position",
        "senior",
        "junior",
        "mid",
        "level",
        "certification",
        "certifications",
        "certified",
        "and",
        "or",
        "with",
        "in",
        "of",
        "for",
        "to",
        "the",
        "a",
        "an",
    }
)


@dataclass(frozen=True)
class ExtractedSkill:
    canonical_name: str
    taxonomy_id: str | None
    raw_mention: str
    requirement_type: str = "required"
    source: str = "explicit"


@dataclass
class ParsedRequirements:
    required_skills: list[ExtractedSkill] = field(default_factory=list)
    preferred_skills: list[ExtractedSkill] = field(default_factory=list)
    experience_requirements: list[str] = field(default_factory=list)
    min_experience_years: float | None = None
    education_requirements: list[str] = field(default_factory=list)
    detected_education: str | None = None
    certifications: list[str] = field(default_factory=list)
    spoken_languages: list[str] = field(default_factory=list)
    seniority_signals: list[str] = field(default_factory=list)
    ignored_non_skill_clauses: list[str] = field(default_factory=list)


def _protect_tokens(text: str) -> str:
    protected = text
    for pat, repl in _PROTECTED_TOKENS:
        protected = pat.sub(repl, protected)
    return protected


def _restore_tokens(text: str) -> str:
    restored = text
    for placeholder, orig in _RESTORE_MAP:
        restored = restored.replace(placeholder, orig)
    return restored


def _unmangle_legacy_compound(raw_text: str, taxonomy: TalentTaxonomy) -> str:
    """Convert legacy mangled compound slugs (e.g. 'strong_proficiency_in_python._experience_with_pytorch')
    back into normal spaced prose for re-segmentation, while leaving genuine canonical keys intact.
    """
    stripped = raw_text.strip()
    lower = stripped.lower()
    if lower in taxonomy.skills or lower in taxonomy.alias_to_canonical:
        return stripped
    # Detect legacy mangled prose: multiple underscores or punctuation embedded alongside underscores
    if "_" in stripped and (" " not in stripped) and (
        stripped.count("_") >= 3 or any(ch in stripped for ch in ".,;:/!?")
    ):
        return stripped.replace("_", " ")
    return stripped


def segment_requirement_text(text: str) -> list[str]:
    """Segment free-form requirement text into independent clauses/skill mentions.

    Handles periods, commas, semicolons, newlines, bullets, Arabic punctuation (`،`, `؛`, `و`),
    and coordinating conjunctions (`and`, `or`, `plus`, `as well as`) without breaking dotted
    technical tokens (`Node.js`, `.NET`, `M.Sc.`, `Python 3.12`).
    """
    if not text or not text.strip():
        return []
    normalized = unicodedata.normalize("NFKC", text).strip()
    normalized = _BULLET_LINE_RE.sub("\n", normalized)
    protected = _protect_tokens(normalized)

    raw_chunks = _PRIMARY_SPLIT_RE.split(protected)
    clauses: list[str] = []
    for chunk in raw_chunks:
        chunk = chunk.strip()
        if not chunk:
            continue
        # Split on coordinating conjunctions
        sub_chunks = _CONJUNCTION_SPLIT_RE.split(chunk)
        for sub in sub_chunks:
            restored = _restore_tokens(sub).strip(" \t\r\n.,;:!؟،؛-•*()")
            if not restored:
                continue
            # Handle slash-separated skill pairs like "Python/PyTorch" (not CI/CD or A/B, already protected)
            if "/" in restored and "http" not in restored.lower():
                slash_parts = [p.strip(" \t.,;:-") for p in restored.split("/") if p.strip()]
                if len(slash_parts) >= 2 and all(len(p) <= 40 for p in slash_parts):
                    clauses.extend(slash_parts)
                    continue
            clauses.append(restored)
    return clauses


def strip_descriptive_phrases(clause: str) -> str:
    """Remove descriptive boilerplate ('Strong proficiency in', 'Experience with', Arabic equivalents)."""
    cleaned = unicodedata.normalize("NFKC", clause).strip()
    cleaned = _BOILERPLATE_PREFIX_RE.sub("", cleaned).strip(" \t.,;:!؟،؛-•*()")
    cleaned = _BOILERPLATE_SUFFIX_RE.sub("", cleaned).strip(" \t.,;:!؟،؛-•*()")
    return cleaned


def _detect_spoken_languages(clause: str) -> list[str]:
    lower = clause.lower()
    tokens = re.findall(r"[a-zA-Z]+|[\u0600-\u06FF]+", lower)
    found: list[str] = []
    for tok in tokens:
        if tok in _SPOKEN_LANGUAGES and tok not in found:
            found.append(tok)
    return found


def _is_programming_language_context(clause: str) -> bool:
    return bool(re.search(r"\bprogramming\s+languages?\b|\bscripting\s+languages?\b", clause, re.IGNORECASE))


def _is_pure_non_skill_clause(clause: str, extracted_taxonomy_skills: list[tuple[str, str]]) -> str | None:
    """Classify non-skill requirement clauses (education, certifications, spoken languages, seniority, pure years)."""
    stripped = clause.strip()
    if not stripped:
        return "empty"

    # Spoken languages (unless programming language context or taxonomy skill found)
    spoken = _detect_spoken_languages(stripped)
    if spoken and not extracted_taxonomy_skills and not _is_programming_language_context(stripped):
        return "spoken_language"
    if _SPOKEN_LANG_CONTEXT_RE.search(stripped) and not extracted_taxonomy_skills:
        return "spoken_language"

    # Education requirement (when no technical taxonomy skill is attached)
    if _EDUCATION_RE.search(stripped) and not extracted_taxonomy_skills:
        return "education"

    # Certification requirement (keep distinct from raw skill slugs)
    if _CERTIFICATION_RE.search(stripped):
        return "certification"

    # Seniority-only clause
    if _SENIORITY_RE.match(stripped):
        return "seniority"

    # Pure years-of-experience clause (no taxonomy skill mentioned)
    if _YEARS_REQ_RE.search(stripped) and not extracted_taxonomy_skills:
        return "experience"

    return None


def _is_valid_unknown_skill_phrase(phrase: str) -> bool:
    """Return True ONLY for concise, plausible standalone unknown skill names (never full prose sentences)."""
    if not phrase:
        return False
    low = phrase.lower().strip()
    if len(low) < 2 or len(low) > 48:
        return False
    if low in _NON_SKILL_STOPWORDS or low in _SPOKEN_LANGUAGES:
        return False
    # Reject anything containing sentence punctuation or Arabic prose sentences
    if any(ch in phrase for ch in ".!?;؟،"):
        return False
    # Reject Arabic-only prose phrases as unknown skill slugs (Arabic text must match taxonomy or non-skill buckets)
    if not re.search(r"[A-Za-z0-9]", phrase):
        return False
    words = [w for w in re.split(r"\s+", low) if w]
    if len(words) == 0 or len(words) > 3:
        return False
    # Reject clauses where all words are stopwords or numbers
    if all(w in _NON_SKILL_STOPWORDS or w.isdigit() for w in words):
        return False
    # Reject verb-led prose fragments
    return words[0] not in {
        "build",
        "design",
        "work",
        "develop",
        "manage",
        "lead",
        "create",
        "maintain",
        "write",
        "have",
        "be",
        "must",
        "should",
        "will",
        "can",
    }


def extract_skills_from_entry(
    raw_text: str,
    taxonomy: TalentTaxonomy | None = None,
    *,
    requirement_type: str = "required",
    source: str = "explicit",
    allow_unknown_concise: bool = True,
) -> tuple[list[ExtractedSkill], ParsedRequirements]:
    """Segment and normalize a single structured requirement or skill input string.

    - Maps descriptive phrases ("Strong proficiency in Python. Experience with PyTorch")
      into separate canonical skills (`python`, `pytorch`) with grounded `taxonomy_id`s.
    - Classifies education, experience, certifications, spoken languages, and seniority
      into `ParsedRequirements` instead of polluting skill lists.
    - Never hallucinates taxonomy skills for unknown terms.
    """
    tax = taxonomy or get_taxonomy()
    meta = ParsedRequirements()
    if not raw_text or not raw_text.strip():
        return [], meta

    cleaned_input = _unmangle_legacy_compound(raw_text, tax)

    # Fast path: exact standalone canonical skill or alias (e.g., "Python", "PyTorch", "Go", "CV")
    exact_canon, exact_tax_id = tax.normalize_skill(cleaned_input)
    if exact_tax_id is not None:
        sk = ExtractedSkill(
            canonical_name=exact_canon,
            taxonomy_id=exact_tax_id,
            raw_mention=cleaned_input.strip()[:160],
            requirement_type=requirement_type,
            source=source,
        )
        if requirement_type == "preferred":
            meta.preferred_skills.append(sk)
        else:
            meta.required_skills.append(sk)
        return [sk], meta

    clauses = segment_requirement_text(cleaned_input)
    results: list[ExtractedSkill] = []
    seen: set[str] = set()

    for clause in clauses:
        # Record non-skill structured signals whenever present
        yrs_match = _YEARS_REQ_RE.search(clause)
        if yrs_match:
            val_str = yrs_match.group(1) or yrs_match.group(2)
            if val_str:
                yrs = float(val_str)
                meta.experience_requirements.append(clause)
                if meta.min_experience_years is None or yrs > meta.min_experience_years:
                    meta.min_experience_years = yrs

        if _EDUCATION_RE.search(clause):
            meta.education_requirements.append(clause)
            low_c = clause.lower()
            if any(k in low_c for k in ("phd", "ph.d", "doctorate", "دكتوراه")):
                meta.detected_education = "phd"
            elif any(k in low_c for k in ("master", "m.sc", "m.s.", "mba", "ماجستير")):
                meta.detected_education = meta.detected_education or "masters"
            elif any(k in low_c for k in ("bachelor", "b.sc", "b.s.", "b.eng", "بكالوريوس")):
                meta.detected_education = meta.detected_education or "bachelors"

        spoken_here = _detect_spoken_languages(clause)
        for lang in spoken_here:
            if lang not in meta.spoken_languages:
                meta.spoken_languages.append(lang)

        if _CERTIFICATION_RE.search(clause):
            meta.certifications.append(clause)
            continue

        if _SENIORITY_RE.match(clause):
            meta.seniority_signals.append(clause)
            continue

        # Try exact match after stripping descriptive boilerplate (handles standalone "Go", "C++", "PyTorch")
        stripped_core = strip_descriptive_phrases(clause)
        core_canon, core_tax_id = tax.normalize_skill(stripped_core) if stripped_core else ("", None)

        extracted_pairs: list[tuple[str, str]] = []
        if core_tax_id is not None:
            extracted_pairs.append((core_canon, core_tax_id))
        else:
            extracted_pairs = tax.extract_skills_from_text(clause, strict_prose=True)

        non_skill_cat = _is_pure_non_skill_clause(clause, extracted_pairs)
        if non_skill_cat is not None and not extracted_pairs:
            meta.ignored_non_skill_clauses.append(clause)
            continue

        if extracted_pairs:
            for canon, tax_id in extracted_pairs:
                if canon in seen:
                    continue
                seen.add(canon)
                mention = stripped_core if (len(extracted_pairs) == 1 and stripped_core) else canon
                sk = ExtractedSkill(
                    canonical_name=canon,
                    taxonomy_id=tax_id,
                    raw_mention=mention[:160],
                    requirement_type=requirement_type,
                    source=source,
                )
                results.append(sk)
                if requirement_type == "preferred":
                    meta.preferred_skills.append(sk)
                else:
                    meta.required_skills.append(sk)
        elif allow_unknown_concise and _is_valid_unknown_skill_phrase(stripped_core):
            # Concise explicit unknown skill (e.g. "Elixir", "QuantumFluxDB") — keep clean slug, taxonomy_id=None
            slug, _ = tax.normalize_skill(stripped_core)
            if slug and slug not in seen and slug not in _NON_SKILL_STOPWORDS:
                seen.add(slug)
                sk = ExtractedSkill(
                    canonical_name=slug[:120],
                    taxonomy_id=None,
                    raw_mention=stripped_core[:160],
                    requirement_type=requirement_type,
                    source=source,
                )
                results.append(sk)
                if requirement_type == "preferred":
                    meta.preferred_skills.append(sk)
                else:
                    meta.required_skills.append(sk)
        else:
            meta.ignored_non_skill_clauses.append(clause)

    return results, meta


def parse_job_description(
    description: str,
    responsibilities: str = "",
    taxonomy: TalentTaxonomy | None = None,
) -> ParsedRequirements:
    """Parse free-text job description/responsibilities into required vs. preferred skills & metadata.

    Only grounded taxonomy skills are extracted from free-text prose (zero hallucinated unknown tokens).
    """
    tax = taxonomy or get_taxonomy()
    combined = "\n".join(part for part in (description, responsibilities) if part and part.strip())
    parsed = ParsedRequirements()
    if not combined.strip():
        return parsed

    # Split text into required vs. preferred sections using explicit section headers
    current_type = "required"
    req_seen: set[str] = set()
    pref_seen: set[str] = set()

    for line in combined.splitlines():
        line_stripped = line.strip()
        if not line_stripped:
            continue
        if _PREFERRED_HEADER_RE.search(line_stripped) and not _REQUIRED_HEADER_RE.search(line_stripped):
            current_type = "preferred"
            # Remove the header prefix so any inline skills after "Preferred: Docker, Kubernetes" are parsed
            line_stripped = _PREFERRED_HEADER_RE.sub("", line_stripped).strip()
            if not line_stripped:
                continue
        elif _REQUIRED_HEADER_RE.search(line_stripped):
            current_type = "required"
            line_stripped = _REQUIRED_HEADER_RE.sub("", line_stripped).strip()
            if not line_stripped:
                continue

        # Also handle inline "Preferred: ..." inside a single line
        inline_pref = re.split(
            r"\b(?:preferred|nice[\s\-]to[\s\-]have|bonus|يفضل)\s*[:\-]\s*",
            line_stripped,
            maxsplit=1,
            flags=re.IGNORECASE,
        )
        segments = [(inline_pref[0], current_type)]
        if len(inline_pref) == 2 and inline_pref[1].strip():
            segments.append((inline_pref[1], "preferred"))

        for seg_text, seg_type in segments:
            if not seg_text.strip():
                continue
            skills, sub_meta = extract_skills_from_entry(
                seg_text,
                tax,
                requirement_type=seg_type,
                source="description",
                allow_unknown_concise=False,  # Free prose: never hallucinate non-taxonomy words
            )
            parsed.experience_requirements.extend(sub_meta.experience_requirements)
            if sub_meta.min_experience_years is not None and (
                parsed.min_experience_years is None
                or sub_meta.min_experience_years > parsed.min_experience_years
            ):
                parsed.min_experience_years = sub_meta.min_experience_years
            parsed.education_requirements.extend(sub_meta.education_requirements)
            if sub_meta.detected_education and not parsed.detected_education:
                parsed.detected_education = sub_meta.detected_education
            parsed.certifications.extend(sub_meta.certifications)
            for lang in sub_meta.spoken_languages:
                if lang not in parsed.spoken_languages:
                    parsed.spoken_languages.append(lang)
            parsed.seniority_signals.extend(sub_meta.seniority_signals)

            for sk in skills:
                if seg_type == "required":
                    if sk.canonical_name not in req_seen:
                        req_seen.add(sk.canonical_name)
                        parsed.required_skills.append(sk)
                        # If previously added as preferred, promote to required
                        if sk.canonical_name in pref_seen:
                            pref_seen.discard(sk.canonical_name)
                            parsed.preferred_skills = [
                                p for p in parsed.preferred_skills if p.canonical_name != sk.canonical_name
                            ]
                else:
                    if sk.canonical_name not in req_seen and sk.canonical_name not in pref_seen:
                        pref_seen.add(sk.canonical_name)
                        parsed.preferred_skills.append(sk)

    return parsed


def extract_candidate_skills_from_sections(
    *,
    explicit_skills: list[str] | None = None,
    summary: str = "",
    raw_resume_text: str = "",
    experience_texts: list[str] | None = None,
    taxonomy: TalentTaxonomy | None = None,
) -> list[ExtractedSkill]:
    """Extract & deduplicate canonical skills across all candidate CV/profile sections.

    - Explicit skills accept descriptive entries and concise unknown skills (`taxonomy_id=None`).
    - Free-text sections (summary, project descriptions, professional experiences, resume text)
      extract ONLY grounded canonical taxonomy skills (zero hallucinations).
    """
    tax = taxonomy or get_taxonomy()
    out: list[ExtractedSkill] = []
    seen: set[str] = set()

    for raw in explicit_skills or []:
        if not raw or not raw.strip():
            continue
        extracted, _ = extract_skills_from_entry(
            raw, tax, requirement_type="candidate", source="explicit", allow_unknown_concise=True
        )
        for sk in extracted:
            if sk.canonical_name not in seen:
                seen.add(sk.canonical_name)
                out.append(sk)

    prose_blocks: list[tuple[str, str]] = []
    if summary:
        prose_blocks.append((summary, "summary"))
    if raw_resume_text:
        prose_blocks.append((raw_resume_text, "resume"))
    for exp_txt in experience_texts or []:
        if exp_txt:
            prose_blocks.append((exp_txt, "experience"))

    for block, src in prose_blocks:
        extracted, _ = extract_skills_from_entry(
            block, tax, requirement_type="candidate", source=src, allow_unknown_concise=False
        )
        for sk in extracted:
            if sk.canonical_name not in seen:
                seen.add(sk.canonical_name)
                out.append(sk)

    return out


def normalize_skill_list(
    skills: list[str],
    taxonomy: TalentTaxonomy | None = None,
) -> list[str]:
    """Fast-path canonicalizer for inference & feature extraction; heals descriptive/legacy compound strings."""
    tax = taxonomy or get_taxonomy()
    result: list[str] = []
    seen: set[str] = set()

    for raw in skills:
        if not raw or not str(raw).strip():
            continue
        s = str(raw).strip()
        # O(1) fast path for already-canonical taxonomy keys (training & clean serving)
        if s in tax.skills:
            if s not in seen:
                seen.add(s)
                result.append(s)
            continue

        canon, tax_id = tax.normalize_skill(s)
        if tax_id is not None:
            if canon not in seen:
                seen.add(canon)
                result.append(canon)
            continue

        # Segment descriptive, multi-skill, or legacy mangled strings
        extracted, _ = extract_skills_from_entry(
            s, tax, requirement_type="required", source="inference_heal", allow_unknown_concise=True
        )
        for sk in extracted:
            if sk.canonical_name not in seen:
                seen.add(sk.canonical_name)
                result.append(sk.canonical_name)

    return result
