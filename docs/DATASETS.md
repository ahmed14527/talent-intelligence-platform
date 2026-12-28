# Dataset Documentation & Lineage

## 1. Supported Dataset Adapters (`ml/datasets/base.py`)
The platform abstracts all dataset ingestion behind the `DatasetAdapter` interface returning a standardized `DatasetBundle` (`candidates`, `jobs`, `pairs`, `career_transitions`, and `DatasetMetadata`):
1. **`PublicCSVDatasetAdapter`** (`ml/datasets/base.py`): Ingests external public or licensed resume/job corpora (`candidates.csv`, `jobs.csv`, `pairs.csv`, optional `career_transitions.csv`).
2. **`TalentTaxonomy`** (`ml/datasets/taxonomy.py`): Loads `data/taxonomy/talent_taxonomy.json` aligned with ESCO v1.1 and O*NET 28.x concepts (CC BY 4.0 reference ontologies).
3. **`SyntheticTalentAdapter`** (`ml/datasets/synthetic.py`): Transparent, deterministic synthetic data generator strictly tagged with `data_origin="synthetic"` for local development, CI, and smoke benchmarking.

## 2. Included Taxonomy & Synthetic Development Dataset

| Field | Value |
| :--- | :--- |
| **Taxonomy Source** | Curated ESCO v1.1 / O*NET 28.x aligned ontology (`data/taxonomy/talent_taxonomy.json`) |
| **Taxonomy Coverage** | 64 canonical skills across 8 domains + 14 O*NET-coded occupation families + grounded transferability graph edges |
| **Synthetic Dataset Source** | Local deterministic `SyntheticTalentAdapter` (seed `42`) |
| **License** | MIT (zero real personal or proprietary hiring data) |
| **Data Origin Tag** | `synthetic` (propagated to `dataset_metadata.json`, MLflow tags, `manifest.json`, and UI banners) |
| **Split Policy** | Strict `job_id` group partition (70% train / 15% val / 15% test) enforced by a Pandera + leakage gate |
| **Label Definition** | Deterministic rubric combining required skill overlap (0.48), taxonomy transferable credit (0.14), preferred skill overlap (0.12), experience fit (0.14), education fit (0.05), role alignment (0.07), and Gaussian noise ($\sigma=0.03$). Relevance grades `0..3`; binary match `is_match = 1` iff `relevance_grade >= 2`. |

## 3. Known Limitations & Ethical Governance
- **NOT Real Hiring Outcomes**: Synthetic labels reflect domain-rubric alignment, NOT historical hiring, interview pass-through, or on-the-job performance.
- **Linguistic Diversity**: Synthetic summaries and job descriptions are template-generated and exhibit lower lexical variance than real resumes.
- **Fairness Requirement**: Before using any model trained on real hiring corpora in production recruiting decisions, conduct disparate impact / subgroup fairness audits and comply with applicable regulations (e.g., EU AI Act high-risk employment requirements, NYC Local Law 144).

## 4. Integrating Public Licensed Datasets
Compatible public resources (verify upstream license terms prior to commercial training):
- **ESCO Classification Exports**: https://esco.ec.europa.eu/ (CC BY 4.0)
- **O*NET Database**: https://www.onetcenter.org/database.html (CC BY 4.0)
- Export normalized CSV tables to `data/raw/<dataset_name>/` and instantiate `PublicCSVDatasetAdapter("data/raw/<dataset_name>")`.
