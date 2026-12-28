"""ESCO/O*NET-aligned skill and occupation taxonomy loader and normalizer."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

DEFAULT_TAXONOMY_PATH = (
    Path(__file__).resolve().parents[2] / "data" / "taxonomy" / "talent_taxonomy.json"
)


@dataclass(frozen=True)
class SkillEntry:
    id: str
    canonical_name: str
    category: str
    aliases: tuple[str, ...]
    transferable_to: tuple[tuple[str, float], ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class OccupationEntry:
    id: str
    category: str
    title: str
    core_skills: tuple[str, ...]
    preferred_skills: tuple[str, ...]
    typical_experience_years: tuple[int, int]
    next_roles: tuple[str, ...]


class TalentTaxonomy:
    """In-memory normalized skill & occupation graph backed by ESCO/O*NET-aligned JSON."""

    def __init__(self, path: Path | str = DEFAULT_TAXONOMY_PATH) -> None:
        self.path = Path(path)
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        self.metadata: dict = raw.get("metadata", {})

        self.skills: dict[str, SkillEntry] = {}
        self.alias_to_canonical: dict[str, str] = {}
        self.skill_vocab: list[str] = []
        self.skill_to_idx: dict[str, int] = {}

        for item in raw["skills"]:
            canonical = self._clean_key(item["canonical_name"])
            aliases = tuple(self._clean_key(a) for a in item.get("aliases", []))
            transfers = tuple(
                (self._clean_key(t["skill"]), float(t["weight"]))
                for t in item.get("transferable_to", [])
            )
            entry = SkillEntry(
                id=item["id"],
                canonical_name=canonical,
                category=item["category"],
                aliases=aliases,
                transferable_to=transfers,
            )
            self.skills[canonical] = entry
            self.alias_to_canonical[canonical] = canonical
            self.alias_to_canonical[canonical.replace("_", " ")] = canonical
            for alias in aliases:
                self.alias_to_canonical[alias] = canonical

        self.skill_vocab = sorted(self.skills.keys())
        self.skill_to_idx = {name: i for i, name in enumerate(self.skill_vocab)}

        self.occupations: dict[str, OccupationEntry] = {}
        self.occupation_vocab: list[str] = []
        self.occupation_to_idx: dict[str, int] = {}
        for occ in raw["occupations"]:
            cat = self._clean_key(occ["category"])
            occ_entry = OccupationEntry(
                id=occ["id"],
                category=cat,
                title=occ["title"],
                core_skills=tuple(self._clean_key(s) for s in occ["core_skills"]),
                preferred_skills=tuple(self._clean_key(s) for s in occ["preferred_skills"]),
                typical_experience_years=(
                    int(occ["typical_experience_years"][0]),
                    int(occ["typical_experience_years"][1]),
                ),
                next_roles=tuple(self._clean_key(r) for r in occ.get("next_roles", [])),
            )
            self.occupations[cat] = occ_entry
        self.occupation_vocab = sorted(self.occupations.keys())
        self.occupation_to_idx = {c: i for i, c in enumerate(self.occupation_vocab)}

        # Precompute reverse transferability lookup: target_skill -> [(source_skill, weight)]
        self.reverse_transfers: dict[str, list[tuple[str, float]]] = {
            s: [] for s in self.skill_vocab
        }
        for src, entry in self.skills.items():
            for tgt, weight in entry.transferable_to:
                if tgt in self.reverse_transfers:
                    self.reverse_transfers[tgt].append((src, weight))

    @staticmethod
    def _clean_key(text: str) -> str:
        cleaned = text.strip().lower()
        cleaned = re.sub(r"\s+", " ", cleaned)
        return cleaned

    def normalize_skill(self, raw_skill: str) -> tuple[str, str | None]:
        """Map raw skill string to (canonical_name, taxonomy_id or None)."""
        key = self._clean_key(raw_skill).strip(".,;:!()[]{}\"'`•-*")
        if key in self.alias_to_canonical:
            canon = self.alias_to_canonical[key]
            return canon, self.skills[canon].id
        underscored = key.replace(" ", "_").replace("-", "_")
        if underscored in self.alias_to_canonical:
            canon = self.alias_to_canonical[underscored]
            return canon, self.skills[canon].id
        return underscored, None

    # Short/common English aliases that can cause false positives in free-form prose
    _PROSE_AMBIGUOUS_ALIASES: dict[str, re.Pattern[str]] = {
        # "cv" in "candidate CV" / "resume/cv" must not falsely trigger computer_vision
        "cv": re.compile(r"\b(computer\s+vision|opencv|image\s+recognition|object\s+detection|vision\s+model)\b", re.IGNORECASE),
        # "go" as English verb ("go to", "to go", "go beyond") must not trigger Go language
        "go": re.compile(
            r"(?:\bGolang\b|\bGo\s+(?:programming|language|developer|engineer|backend|services?|microservices?)\b|"
            r"(?:in|with|using|of|skills?:|,|/|;)\s+Go\b(?!(?:\s+(?:to|beyond|through|into|from|on|up|down|out|back|ahead|for|with|about|around|over|under|by|at|as|in)\b)))"
        ),
        # "search" in "in search of" / "job search" must not trigger information_retrieval
        "search": re.compile(r"\b(search\s+(?:engine|ranking|retrieval|relevance|indexing)|semantic\s+search|vector\s+search|elasticsearch)\b", re.IGNORECASE),
        # "rest" in "the rest of" must not trigger rest_api
        "rest": re.compile(r"\b(rest\s*apis?|restful|rest\s+services?|rest\s+endpoints?)\b", re.IGNORECASE),
        # "spring" as season must not trigger spring_boot
        "spring": re.compile(r"\b(spring\s*boot|spring\s+framework|spring\s+cloud|spring\s+mvc|java\s+spring)\b", re.IGNORECASE),
        # "spark" as verb ("spark interest") must not trigger apache_spark
        "spark": re.compile(r"\b(apache\s+spark|pyspark|spark\s+sql|spark\s+streaming|databricks|hadoop|etl)\b", re.IGNORECASE),
        # "bi" inside ordinary prose (only allow uppercase BI or "power bi" / "business intelligence")
        "bi": re.compile(r"(?:\bPower\s*BI\b|\bBI\s+(?:tools?|dashboards?|reporting|analytics)\b|\bbusiness\s+intelligence\b)", re.IGNORECASE),
    }

    def extract_skills_from_text(self, text: str, *, strict_prose: bool = True) -> list[tuple[str, str]]:
        """Deterministically extract canonical taxonomy skills mentioned in free text.

        When `strict_prose=True` (default), guards short/ambiguous aliases (e.g., `cv`,
        `go`, `search`, `rest`, `spring`, `spark`, `bi`) against common English prose
        false positives so unrelated words are never hallucinated as technical skills.
        """
        if not text or not text.strip():
            return []
        # Replace non-technical characters (including Arabic script & punctuation) with spaces
        # while preserving +, #, ., /, - inside technical identifiers like C++, C#, Node.js, CI/CD.
        lowered = " " + re.sub(r"[^a-z0-9+#./\-\s]", " ", text.lower()) + " "
        found: dict[str, str] = {}
        # Sort longest aliases first so multi-word aliases match accurately
        for alias, canon in sorted(
            self.alias_to_canonical.items(), key=lambda kv: len(kv[0]), reverse=True
        ):
            if len(alias) <= 1:
                continue
            if (
                strict_prose
                and alias in self._PROSE_AMBIGUOUS_ALIASES
                and not self._PROSE_AMBIGUOUS_ALIASES[alias].search(text)
            ):
                continue
            # Disallow matching inside hyphenated English words (e.g., "bi-weekly", "on-the-go")
            pattern = r"(?<![a-z0-9_\-])" + re.escape(alias) + r"(?![a-z0-9_\-])"
            if re.search(pattern, lowered):
                found[canon] = self.skills[canon].id
        return sorted(found.items())

    def find_transferable_sources(
        self, candidate_skills: set[str], missing_skill: str
    ) -> list[tuple[str, float]]:
        """Return candidate skills that have a grounded taxonomy transfer edge to missing_skill."""
        canon, _ = self.normalize_skill(missing_skill)
        sources = self.reverse_transfers.get(canon, [])
        matches = [(src, weight) for src, weight in sources if src in candidate_skills]
        matches.sort(key=lambda item: item[1], reverse=True)
        return matches

    def encode_skills_multihot(self, skills: list[str]) -> list[float]:
        """Encode skill names into a multi-hot vector aligned with `self.skill_vocab`."""
        vec = [0.0] * len(self.skill_vocab)
        for s in skills:
            canon, _ = self.normalize_skill(s)
            idx = self.skill_to_idx.get(canon)
            if idx is not None:
                vec[idx] = 1.0
        return vec


@lru_cache(maxsize=4)
def get_taxonomy(path: str | None = None) -> TalentTaxonomy:
    return TalentTaxonomy(path or DEFAULT_TAXONOMY_PATH)
