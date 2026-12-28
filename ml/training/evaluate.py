"""Independently verify and recompute evaluation metrics for a registered model artifact.

Loads the immutable checkpoint + tokenizer directly from `models_store/`, verifies SHA-256
and manifest consistency, enforces fail-closed split leakage checks, and recomputes all
metrics from scratch with full provenance metadata.

Usage:
    python -m ml.training.evaluate --model-name matching --model-version v2
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ml.datasets.pipeline import load_processed_bundle
from ml.datasets.splits import SplitStrategy, apply_split_strategy, assert_split_integrity
from ml.datasets.taxonomy import get_taxonomy
from ml.evaluation.metrics import (
    evaluate_matching_predictions,
    evaluate_multilabel_predictions,
    evaluate_ranking_groups,
)
from ml.models.career_path import CareerPathConfig, CareerPathRecommenderNet
from ml.models.matching import DualEncoderMatchingModel, MatchingModelConfig
from ml.models.ranking import RANKING_FEATURE_NAMES, CandidateRankerNet, RankingModelConfig
from ml.models.skill_gap import SkillGapConfig, SkillGapPredictorNet
from ml.preprocessing.tokenizer import TalentTokenizer
from ml.registry.store import ModelRegistry
from ml.training.train import (
    MatchingPairDataset,
    _build_ranking_groups,
    _filter_evaluable_groups,
    _prepare_matching_records,
    _score_pairs_with_matching_model,
)
from ml.training.utils import DEGREE_TO_IDX, get_git_revision

METRIC_IMPL_VERSION = "2.0"


def evaluate_registered_model(
    *,
    model_name: str,
    model_version: str | None = None,
    registry_dir: str = "./models_store",
    recompute: bool = True,
    split_strategy_override: SplitStrategy | None = None,
) -> dict[str, Any]:
    registry = ModelRegistry(registry_dir)
    record = registry.get_version(model_name, model_version)
    if record is None:
        raise SystemExit(f"Model '{model_name}:{model_version or 'latest'}' not found in {registry_dir}")
    ckpt_path = registry.verify_artifact_integrity(record, check_manifest=True)

    recomputed: dict[str, Any] | None = None
    split_id: str | None = record.split_manifest_sha256
    effective_strategy: SplitStrategy = (
        split_strategy_override
        or (record.split_strategy if record.split_strategy in ("candidate_disjoint", "job_disjoint", "strict_cold_start") else "candidate_disjoint")  # type: ignore[assignment]
    )

    if recompute:
        data_cfg = (record.config or {}).get("data", {})
        data_dir = Path(data_cfg.get("processed_dir", "./data/processed/synthetic_v1"))
        if (data_dir / "dataset_metadata.json").exists():
            raw_bundle = load_processed_bundle(data_dir)
            seed = int(data_cfg.get("seed", record.seed))
            bundle, split_manifest = apply_split_strategy(
                raw_bundle, split_strategy=effective_strategy, seed=seed
            )
            assert_split_integrity(bundle, effective_strategy)
            split_id = split_manifest.split_fingerprint_sha256

            payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            taxonomy = get_taxonomy()

            if model_name == "matching":
                m_cfg = MatchingModelConfig(**payload["model_config"])
                model = DualEncoderMatchingModel(m_cfg)
                model.load_state_dict(payload["model_state_dict"])
                model.eval()
                tok = TalentTokenizer.load(
                    Path(record.artifact_dir) / "tokenizer.json",
                    max_length=m_cfg.max_length,
                    expected_sha256=record.tokenizer_checksum_sha256,
                )
                splits, _ = _prepare_matching_records(bundle, taxonomy)
                ds = MatchingPairDataset(splits["test"], tok, taxonomy, m_cfg.max_length)
                y_true, sims, probs = [], [], []
                by_job: dict[str, tuple[list[float], list[float]]] = {}
                with torch.inference_mode():
                    for i in range(len(ds)):
                        item = ds[i]
                        out = model(
                            item["cand_input_ids"].unsqueeze(0),
                            item["cand_attention_mask"].unsqueeze(0),
                            item["cand_struct"].unsqueeze(0),
                            item["job_input_ids"].unsqueeze(0),
                            item["job_attention_mask"].unsqueeze(0),
                            item["job_struct"].unsqueeze(0),
                        )
                        sc = float(out["similarity_score"].item())
                        pr = float(out["calibrated_confidence"].item())
                        y_true.append(float(item["label"].item()))
                        sims.append(sc)
                        probs.append(pr)
                        by_job.setdefault(item["job_id"], ([], []))[0].append(float(item["grade"].item()))
                        by_job[item["job_id"]][1].append(sc)
                recomputed = {
                    "test": evaluate_matching_predictions(np.array(y_true), np.array(sims), np.array(probs)),
                    "test_retrieval": evaluate_ranking_groups(list(by_job.values())),
                }
            elif model_name == "ranking":
                cfg_d = {
                    **payload["model_config"],
                    "hidden_dims": tuple(payload["model_config"]["hidden_dims"]),
                    "feature_names": tuple(payload["model_config"].get("feature_names", RANKING_FEATURE_NAMES)),
                }
                r_model = CandidateRankerNet(RankingModelConfig(**cfg_d))
                r_model.load_state_dict(payload["model_state_dict"])
                r_model.eval()
                upstream_ver = payload.get("upstream_matching_version")
                pair_scores: dict[tuple[str, str], tuple[float, float]] | None = None
                if upstream_ver:
                    m_rec = registry.get_version("matching", upstream_ver)
                    if m_rec is not None:
                        m_ckpt = registry.verify_artifact_integrity(m_rec, check_manifest=False)
                        m_payload = torch.load(m_ckpt, map_location="cpu", weights_only=False)
                        m_cfg = MatchingModelConfig(**m_payload["model_config"])
                        m_model = DualEncoderMatchingModel(m_cfg)
                        m_model.load_state_dict(m_payload["model_state_dict"])
                        m_model.eval()
                        m_tok = TalentTokenizer.load(
                            Path(m_rec.artifact_dir) / "tokenizer.json",
                            max_length=m_cfg.max_length,
                            expected_sha256=m_rec.tokenizer_checksum_sha256,
                        )
                        m_splits, _ = _prepare_matching_records(bundle, taxonomy)
                        pair_scores = _score_pairs_with_matching_model(
                            m_model, m_tok, m_splits["test"], taxonomy, torch.device("cpu")
                        )
                groups = _build_ranking_groups(bundle, taxonomy, pair_matching_scores=pair_scores)
                eval_g, audit = _filter_evaluable_groups(groups["test"])
                eff_g = eval_g or groups["test"]
                eval_pairs = []
                with torch.inference_mode():
                    for g in eff_g:
                        sc_arr = r_model(torch.from_numpy(g["features"])).numpy()
                        eval_pairs.append((g["grades"].tolist(), sc_arr.tolist()))
                recomputed = {
                    "test": evaluate_ranking_groups(eval_pairs),
                    "test_group_audit": audit,
                }
            elif model_name == "skill_gap":
                sg_model = SkillGapPredictorNet(SkillGapConfig(**payload["model_config"]))
                sg_model.load_state_dict(payload["model_state_dict"])
                sg_model.eval()
                cands = {r["candidate_id"]: r for r in bundle.candidates.to_dict(orient="records")}
                jobs = {r["job_id"]: r for r in bundle.jobs.to_dict(orient="records")}
                n_skills = len(taxonomy.skill_vocab)
                c_sk, j_req, j_pref, exp, gap_y, imp_y, tr_y = [], [], [], [], [], [], []
                for row in bundle.pairs[bundle.pairs["split"] == "test"].to_dict(orient="records"):
                    c = cands[row["candidate_id"]]
                    j = jobs[row["job_id"]]
                    c_list = json.loads(c["skills"])
                    c_vec = taxonomy.encode_skills_multihot(c_list)
                    r_vec = taxonomy.encode_skills_multihot(json.loads(j["required_skills"]))
                    p_vec = taxonomy.encode_skills_multihot(json.loads(j["preferred_skills"]))
                    c_set = set(c_list)
                    gt, it, tt = [0.0] * n_skills, [0.0] * n_skills, [0.0] * n_skills
                    for idx, sn in enumerate(taxonomy.skill_vocab):
                        if (r_vec[idx] > 0.5 or p_vec[idx] > 0.5) and c_vec[idx] <= 0.5:
                            gt[idx] = 1.0
                        it[idx] = 1.0 if r_vec[idx] > 0.5 else (0.55 if p_vec[idx] > 0.5 else 0.0)
                        if c_vec[idx] <= 0.5:
                            srcs = taxonomy.find_transferable_sources(c_set, sn)
                            if srcs:
                                tt[idx] = float(srcs[0][1])
                    c_sk.append(c_vec)
                    j_req.append(r_vec)
                    j_pref.append(p_vec)
                    exp.append([min(1.0, float(c["years_experience"]) / 20.0), min(1.0, float(j["min_experience_years"]) / 20.0)])
                    gap_y.append(gt)
                    imp_y.append(it)
                    tr_y.append(tt)
                with torch.inference_mode():
                    out = sg_model(
                        torch.tensor(c_sk, dtype=torch.float32),
                        torch.tensor(j_req, dtype=torch.float32),
                        torch.tensor(j_pref, dtype=torch.float32),
                        torch.tensor(exp, dtype=torch.float32),
                    )
                    m = evaluate_multilabel_predictions(np.array(gap_y), out["gap_probs"].numpy())
                    imp_mae = float(torch.mean(torch.abs(out["importance_scores"] - torch.tensor(imp_y))).item())
                    tr_mae = float(torch.mean(torch.abs(out["transfer_scores"] - torch.tensor(tr_y))).item())
                recomputed = {"test": {**m, "importance_mae": round(imp_mae, 4), "transfer_mae": round(tr_mae, 4)}}
            elif model_name == "career_path":
                cp_model = CareerPathRecommenderNet(CareerPathConfig(**payload["model_config"]))
                cp_model.load_state_dict(payload["model_state_dict"])
                cp_model.eval()
                n_roles = len(taxonomy.occupation_vocab)
                sk, r_i, e_i, num, tgt = [], [], [], [], []
                for row in bundle.career_transitions[bundle.career_transitions["split"] == "test"].to_dict(orient="records"):
                    sk.append(taxonomy.encode_skills_multihot(json.loads(row["skills"])))
                    r_i.append(taxonomy.occupation_to_idx.get(row["current_role_category"], n_roles))
                    e_i.append(DEGREE_TO_IDX.get(str(row["education_level"]).lower(), 2))
                    hist = json.loads(row.get("job_history", "[]"))
                    num.append([min(1.0, float(row["years_experience"]) / 20.0), min(1.0, len(hist) / 6.0)])
                    tv = [0.0] * n_roles
                    for tr in json.loads(row["target_roles"]):
                        ti = taxonomy.occupation_to_idx.get(tr)
                        if ti is not None:
                            tv[ti] = 1.0
                    tgt.append(tv)
                with torch.inference_mode():
                    out = cp_model(
                        torch.tensor(sk, dtype=torch.float32),
                        torch.tensor(r_i, dtype=torch.long),
                        torch.tensor(e_i, dtype=torch.long),
                        torch.tensor(num, dtype=torch.float32),
                    )
                    m = evaluate_multilabel_predictions(np.array(tgt), out["recommendation_scores"].numpy())
                recomputed = {"test": m}

    return {
        "model_name": record.model_name,
        "version": record.version,
        "stage": record.stage,
        "data_origin": record.data_origin,
        "dataset_version": record.dataset_version,
        "split_id": split_id,
        "split_strategy": effective_strategy,
        "training_run_id": record.training_run_id,
        "artifact_verified": True,
        "checkpoint_path": str(ckpt_path),
        "artifact_checksum_sha256": record.artifact_checksum_sha256,
        "tokenizer_checksum_sha256": record.tokenizer_checksum_sha256,
        "evaluation_code_revision": get_git_revision(),
        "metric_implementation_version": METRIC_IMPL_VERSION,
        "evaluated_at": datetime.now(UTC).isoformat(),
        "recorded_metrics": record.metrics,
        "recomputed_metrics": recomputed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify and recompute evaluation metrics for a registered model.")
    parser.add_argument("--model-name", type=str, default="matching")
    parser.add_argument("--model-version", type=str, default=None)
    parser.add_argument("--registry-dir", type=str, default="./models_store")
    parser.add_argument("--no-recompute", action="store_true")
    parser.add_argument("--split-strategy", type=str, default=None)
    args = parser.parse_args()

    report = evaluate_registered_model(
        model_name=args.model_name,
        model_version=args.model_version,
        registry_dir=args.registry_dir,
        recompute=not args.no_recompute,
        split_strategy_override=args.split_strategy,  # type: ignore[arg-type]
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
