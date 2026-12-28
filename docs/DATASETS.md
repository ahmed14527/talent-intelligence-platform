# Dataset Documentation & Lineage

**Last Updated:** 2026-12-28 (F-03 Remediation)

---

## 1. Supported Dataset Adapters & Trusted Origin Taxonomy (`ml/datasets/base.py`)

Every dataset ingested into the platform passes through a `DatasetAdapter` returning a standardized `DatasetBundle` (`candidates`, `jobs`, `pairs`, `career_transitions`, and immutable `DatasetMetadata`).

### Standardized `data_origin` Categories
| Category | Meaning | Eligible for `production` Models? |
|---|---|---|
| `synthetic` | Locally generated benchmark data (`SyntheticTalentAdapter`). Contains zero real personal data or hiring outcomes. | **NO (Fail-Closed Blocked)** |
| `public_licensed` | Externally published datasets with verified commercial/research license compliance and documented provenance. | Only after leakage checks, calibration, feature-contract & fairness verification |
| `consented_real_world` | Real-world candidate/job interaction datasets collected with explicit legal/privacy consent. | Only after leakage checks, calibration, feature-contract & fairness verification |
| `internal_annotated` | Domain-expert annotated evaluation sets produced under documented annotation guidelines. | Only after leakage checks, calibration, feature-contract & fairness verification |

*(Legacy labels `real_public` and `proprietary` are accepted on read for backward compatibility only and still require trusted server-side `governance.real_data_verified = true` before any promotion.)*

---

## 2. Included Synthetic Benchmark Datasets & Taxonomy

### A. Taxonomy (`data/taxonomy/talent_taxonomy.json`)
- **Coverage:** 64 canonical skills across 8 technical/business domains, 14 occupation families, and 134 skill transferability edges.
- **Provenance Honesty Notice:** Skill and occupation identifiers (e.g., `ESCO-SK-PY`, `ONET-15-2051-ML`) are **locally authored conceptual mappings** inspired by ESCO v1.1 and O*NET 28.x domains — they are **not** verbatim official ESCO UUID URIs or official O*NET SOC database exports, and all 134 transferability weights are manually authored domain heuristics. Before citing official ESCO/O*NET records in production, import authentic upstream CSV/RDF exports and preserve verbatim CC BY 4.0 attribution notices.

### B. Historical Dataset (`data/processed/synthetic_v1` — Preserved Read-Only)
- **Version:** `syn-s42-32f433896a` (`seed=42`, `data_origin="synthetic"`).
- **Records:** 320 candidates, 90 jobs, 1,440 pairs (992 train / 208 val / 240 test), 320 career transitions.
- **Confirmed Audit Defect (F-03):** Split solely by `job_id`, resulting in **92.5% (222/240) test pair candidate overlap** (162/173 unique test candidates appeared in training). Preserved untouched solely for historical reproducibility of `v1` artifacts.

### C. Remediated Split Dataset (`data/processed/synthetic_v2_candidate_disjoint`)
- **Version:** `syn-s42-32f433896a` (same underlying synthetic entities, repartitioned deterministically via `ml/datasets/splits.py` with `split_strategy="candidate_disjoint"`, `seed=42`).
- **License:** MIT (generated locally; zero PII; zero real hiring outcomes).
- **Split Manifest:** `data/processed/synthetic_v2_candidate_disjoint/split_manifest.json` — enforces **0% candidate overlap** across `train` / `val` / `test` for both `pairs` and `career_transitions` (`assert_split_integrity()`).
- **Temporal Validation:** `NOT_AVAILABLE_SYNTHETIC_NO_TIMESTAMPS` (no timestamps are fabricated for synthetic records).

---

## 3. Synthetic Label Definitions & Circularity Audit

| Task / Model | Exact Generator Formula (`ml/datasets/synthetic.py` / `ml/training/train.py`) | Circularity / Leakage Risk |
|---|---|---|
| **Model A (Matching)** & **Model B (Ranking)** | `rubric_score = 0.48*req_overlap + 0.14*transfer_ratio + 0.12*pref_overlap + 0.14*exp_score + 0.05*edu_ok + 0.07*role_match + N(0, 0.03)`; `grade` bucketed at `0.36 / 0.55 / 0.72`; `is_match = 1` iff `grade >= 2`. | **High circularity for Model B:** features `2..7` fed to Model B are the exact 6 deterministic rubric terms. Model A receives the raw underlying multi-hot skills, experience, education, and templated text enumerating those skills. |
| **Model C (Skill Gap)** | `gap_target = (is_req \| is_pref) & ~has_skill`; `imp_target = 1.0` (req) / `0.55` (pref) / `0.0`; `transfer_target = max taxonomy edge weight from candidate skills`. | **Direct deterministic target:** `gap_target` is an exact boolean function of the model's own multi-hot inputs `(cand_skills, job_req, job_pref)`. |
| **Model D (Career Path)** | `target_roles = occ.next_roles ∪ {other_occ : core_skill_overlap >= 0.55}`. | **Deterministic graph target:** labels are computed directly from the candidate's current occupation and skill set via the static taxonomy graph. |

---

## 4. Explicit Limitations & Ethical Requirements

1. **Synthetic Benchmarks Are NOT Hiring Evidence:** High ROC-AUC, NDCG, or F1 on synthetic data confirms neural architecture convergence and pipeline integrity ONLY — it provides **zero evidence** of real-world recruiting relevance, employment probability, or candidate job success.
2. **Low Linguistic Variance:** Candidate summaries and job descriptions come from 2–3 fixed templates per table, far simpler than real resumes and job postings.
3. **Fairness & Regulatory Compliance:** Any real-world dataset onboarded via `PublicCSVDatasetAdapter` must undergo demographic bias/disparate-impact auditing and comply with applicable regulations (e.g., EU AI Act high-risk employment systems, NYC Local Law 144) before qualifying for `governance.fairness_reviewed = true`.
