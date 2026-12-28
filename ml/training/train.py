"""Config-driven PyTorch training CLI for all 4 Talent Intelligence models.

Usage:
    python -m ml.training.train --config configs/matching.yaml
    python -m ml.training.train --config configs/ranking.yaml
    python -m ml.training.train --config configs/skill_gap.yaml
    python -m ml.training.train --config configs/career_path.yaml
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader, Dataset

from ml.datasets.base import DatasetBundle
from ml.datasets.pipeline import load_processed_bundle, run_data_pipeline
from ml.datasets.synthetic import SyntheticTalentAdapter
from ml.datasets.taxonomy import TalentTaxonomy, get_taxonomy
from ml.evaluation.metrics import (
    evaluate_matching_predictions,
    evaluate_multilabel_predictions,
    evaluate_ranking_groups,
)
from ml.models.career_path import CareerPathConfig, CareerPathRecommenderNet
from ml.models.matching import DualEncoderMatchingModel, InfoNCELoss, MatchingModelConfig
from ml.models.ranking import (
    CandidateRankerNet,
    ClassicalRankingBaseline,
    RankingModelConfig,
    build_ranking_loss,
)
from ml.models.skill_gap import SkillGapConfig, SkillGapPredictorNet
from ml.preprocessing.text import format_candidate_text, format_job_text
from ml.preprocessing.tokenizer import TalentTokenizer
from ml.registry.store import ModelRegistry, RegisteredModelRecord
from ml.training.utils import (
    DEGREE_TO_IDX,
    MLflowTracker,
    build_candidate_struct_vector,
    build_job_struct_vector,
    compute_config_hash,
    compute_pair_ranking_features,
    get_git_revision,
    resolve_device,
    set_deterministic_seed,
)


def _ensure_dataset(cfg: dict[str, Any]) -> DatasetBundle:
    data_dir = Path(cfg["data"]["processed_dir"])
    if (data_dir / "dataset_metadata.json").exists():
        return load_processed_bundle(data_dir)
    seed = int(cfg["data"].get("seed", cfg.get("seed", 42)))
    adapter = SyntheticTalentAdapter(
        num_candidates=int(cfg["data"].get("num_candidates", 320)),
        num_jobs=int(cfg["data"].get("num_jobs", 90)),
        candidates_per_job=int(cfg["data"].get("candidates_per_job", 16)),
        seed=seed,
    )
    bundle, _ = run_data_pipeline(data_dir, adapter=adapter, seed=seed)
    return bundle


# ---------------------------------------------------------------------------
# MODEL A: Candidate-Job Semantic Matching Dataset & Trainer
# ---------------------------------------------------------------------------
class MatchingPairDataset(Dataset):
    def __init__(
        self,
        records: list[dict[str, Any]],
        tokenizer: TalentTokenizer,
        taxonomy: TalentTaxonomy,
        max_length: int,
    ) -> None:
        self.records = records
        cand_texts = [r["cand_text"] for r in records]
        job_texts = [r["job_text"] for r in records]
        self.cand_ids, self.cand_mask = tokenizer.encode_batch(cand_texts, max_length=max_length)
        self.job_ids, self.job_mask = tokenizer.encode_batch(job_texts, max_length=max_length)
        self.cand_struct = [r["cand_struct"] for r in records]
        self.job_struct = [r["job_struct"] for r in records]
        self.labels = [int(r["is_match"]) for r in records]
        self.grades = [int(r["relevance_grade"]) for r in records]
        self.job_keys = [r["job_id"] for r in records]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return {
            "cand_input_ids": torch.tensor(self.cand_ids[idx], dtype=torch.long),
            "cand_attention_mask": torch.tensor(self.cand_mask[idx], dtype=torch.long),
            "cand_struct": torch.tensor(self.cand_struct[idx], dtype=torch.float32),
            "job_input_ids": torch.tensor(self.job_ids[idx], dtype=torch.long),
            "job_attention_mask": torch.tensor(self.job_mask[idx], dtype=torch.long),
            "job_struct": torch.tensor(self.job_struct[idx], dtype=torch.float32),
            "label": torch.tensor(self.labels[idx], dtype=torch.float32),
            "grade": torch.tensor(self.grades[idx], dtype=torch.float32),
            "job_id": self.job_keys[idx],
        }


def _prepare_matching_records(
    bundle: DatasetBundle, taxonomy: TalentTaxonomy
) -> tuple[dict[str, list[dict[str, Any]]], list[str]]:
    cands = {row["candidate_id"]: row for row in bundle.candidates.to_dict(orient="records")}
    jobs = {row["job_id"]: row for row in bundle.jobs.to_dict(orient="records")}

    cand_cache: dict[str, tuple[str, list[float]]] = {}
    all_texts: list[str] = []
    for cid, c in cands.items():
        skills = json.loads(c["skills"])
        certs = json.loads(c.get("certifications", "[]"))
        history = json.loads(c.get("job_history", "[]"))
        txt = format_candidate_text(
            current_role=c["current_role"],
            skills=skills,
            years_experience=float(c["years_experience"]),
            education=c["education_level"],
            summary=c["summary"],
            certifications=certs,
            job_history=history,
        )
        struct = build_candidate_struct_vector(
            skills, float(c["years_experience"]), c["education_level"], len(certs), taxonomy
        )
        cand_cache[cid] = (txt, struct)
        all_texts.append(txt)

    job_cache: dict[str, tuple[str, list[float]]] = {}
    for jid, j in jobs.items():
        req = json.loads(j["required_skills"])
        pref = json.loads(j["preferred_skills"])
        txt = format_job_text(
            title=j["title"],
            required_skills=req,
            preferred_skills=pref,
            min_experience_years=float(j["min_experience_years"]),
            education_requirement=j["education_requirement"],
            description=j["description"],
            responsibilities=j.get("responsibilities", ""),
        )
        struct = build_job_struct_vector(
            req, pref, float(j["min_experience_years"]), j["education_requirement"], taxonomy
        )
        job_cache[jid] = (txt, struct)
        all_texts.append(txt)

    splits: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for row in bundle.pairs.to_dict(orient="records"):
        cid, jid = row["candidate_id"], row["job_id"]
        c_txt, c_struct = cand_cache[cid]
        j_txt, j_struct = job_cache[jid]
        splits[row["split"]].append(
            {
                "candidate_id": cid,
                "job_id": jid,
                "cand_text": c_txt,
                "cand_struct": c_struct,
                "job_text": j_txt,
                "job_struct": j_struct,
                "is_match": int(row["is_match"]),
                "relevance_grade": int(row["relevance_grade"]),
            }
        )
    return splits, all_texts


def train_matching_model(cfg: dict[str, Any], resume_checkpoint: Path | None = None) -> RegisteredModelRecord:
    seed = int(cfg.get("seed", 42))
    set_deterministic_seed(seed)
    device = resolve_device(cfg["training"].get("device", "auto"))
    use_amp = bool(cfg["training"].get("amp", True)) and device.type == "cuda"
    taxonomy = get_taxonomy()
    bundle = _ensure_dataset(cfg)

    splits, all_texts = _prepare_matching_records(bundle, taxonomy)
    max_len = int(cfg["model"].get("max_length", 128))
    vocab_size = int(cfg["model"].get("vocab_size", 2048))
    tokenizer = TalentTokenizer.train_from_texts(all_texts, vocab_size=vocab_size, max_length=max_len)

    train_ds = MatchingPairDataset(splits["train"], tokenizer, taxonomy, max_len)
    val_ds = MatchingPairDataset(splits["val"], tokenizer, taxonomy, max_len)
    test_ds = MatchingPairDataset(splits["test"], tokenizer, taxonomy, max_len)

    batch_size = int(cfg["training"].get("batch_size", 32))
    pin_mem = device.type == "cuda"
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, pin_memory=pin_mem)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, pin_memory=pin_mem)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, pin_memory=pin_mem)

    m_cfg = MatchingModelConfig(
        vocab_size=tokenizer.vocab_size,
        max_length=max_len,
        d_model=int(cfg["model"].get("d_model", 128)),
        nhead=int(cfg["model"].get("nhead", 4)),
        num_layers=int(cfg["model"].get("num_layers", 2)),
        dim_feedforward=int(cfg["model"].get("dim_feedforward", 256)),
        dropout=float(cfg["model"].get("dropout", 0.15)),
        embedding_dim=int(cfg["model"].get("embedding_dim", 128)),
        candidate_struct_dim=len(taxonomy.skill_vocab) + 3,
        job_struct_dim=len(taxonomy.skill_vocab) * 2 + 2,
        temperature=float(cfg["model"].get("temperature", 0.07)),
        learnable_temperature=bool(cfg["model"].get("learnable_temperature", True)),
        use_cross_attention=bool(cfg["model"].get("use_cross_attention", False)),
        hard_negative_weight=float(cfg["model"].get("hard_negative_weight", 0.35)),
        hard_negative_top_k=int(cfg["model"].get("hard_negative_top_k", 4)),
    )
    model = DualEncoderMatchingModel(m_cfg).to(device)
    criterion = InfoNCELoss(
        hard_negative_weight=m_cfg.hard_negative_weight,
        hard_negative_top_k=m_cfg.hard_negative_top_k,
    )

    epochs = int(cfg["training"].get("epochs", 12))
    lr = float(cfg["training"].get("learning_rate", 1.5e-3))
    weight_decay = float(cfg["training"].get("weight_decay", 1e-2))
    grad_accum = max(1, int(cfg["training"].get("gradient_accumulation_steps", 1)))
    max_grad_norm = float(cfg["training"].get("max_grad_norm", 1.0))
    patience = int(cfg["training"].get("early_stopping_patience", 4))

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_epoch = 0
    best_val_auc = -1.0
    best_state: dict[str, Any] | None = None
    if resume_checkpoint and resume_checkpoint.exists():
        ckpt = torch.load(resume_checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_val_auc = float(ckpt.get("best_val_auc", -1.0))

    tracker = MLflowTracker(
        experiment_name=cfg.get("mlflow", {}).get("experiment_name", "talent-matching"),
        enabled=bool(cfg.get("mlflow", {}).get("enabled", True)),
    )

    def _collect_eval(loader: DataLoader) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[tuple[list[float], list[float]]]]:
        model.eval()
        y_true, sims, probs = [], [], []
        by_job: dict[str, tuple[list[float], list[float]]] = {}
        with torch.inference_mode():
            for batch in loader:
                out = model(
                    batch["cand_input_ids"].to(device),
                    batch["cand_attention_mask"].to(device),
                    batch["cand_struct"].to(device),
                    batch["job_input_ids"].to(device),
                    batch["job_attention_mask"].to(device),
                    batch["job_struct"].to(device),
                )
                s = out["similarity_score"].cpu().numpy()
                p = out["calibrated_confidence"].cpu().numpy()
                y = batch["label"].numpy()
                g = batch["grade"].numpy()
                y_true.extend(y.tolist())
                sims.extend(s.tolist())
                probs.extend(p.tolist())
                for jid, gr, sc in zip(batch["job_id"], g.tolist(), s.tolist(), strict=False):
                    by_job.setdefault(jid, ([], []))[0].append(gr)
                    by_job[jid][1].append(sc)
        return np.array(y_true), np.array(sims), np.array(probs), list(by_job.values())

    history: list[dict[str, Any]] = []
    no_improve = 0
    version = str(cfg.get("version", "v1"))

    with tracker.start_run(run_name=f"matching-{version}", tags={"data_origin": bundle.metadata.data_origin}):
        tracker.log_params({**m_cfg.to_dict(), **cfg["training"], "dataset_version": bundle.metadata.version, "seed": seed})

        for epoch in range(start_epoch, epochs):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            running_loss = 0.0
            steps = 0
            for step_idx, batch in enumerate(train_loader):
                with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                    out = model(
                        batch["cand_input_ids"].to(device),
                        batch["cand_attention_mask"].to(device),
                        batch["cand_struct"].to(device),
                        batch["job_input_ids"].to(device),
                        batch["job_attention_mask"].to(device),
                        batch["job_struct"].to(device),
                    )
                    loss_dict = criterion(
                        out["candidate_embedding"],
                        out["job_embedding"],
                        batch["label"].to(device),
                        model.temperature,
                    )
                    loss = loss_dict["loss"] / grad_accum

                scaler.scale(loss).backward()
                if (step_idx + 1) % grad_accum == 0 or (step_idx + 1) == len(train_loader):
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)

                running_loss += float(loss_dict["loss"].item())
                steps += 1

            scheduler.step()
            val_y, val_sim, val_prob, _ = _collect_eval(val_loader)
            val_metrics = evaluate_matching_predictions(val_y, val_sim, val_prob)
            train_loss = running_loss / max(1, steps)
            epoch_record = {"epoch": epoch + 1, "train_loss": round(train_loss, 4), **{f"val_{k}": v for k, v in val_metrics.items()}}
            history.append(epoch_record)
            tracker.log_metrics({"train_loss": train_loss, **{f"val_{k}": v for k, v in val_metrics.items()}}, step=epoch + 1)

            if val_metrics["roc_auc"] > best_val_auc:
                best_val_auc = val_metrics["roc_auc"]
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    break

        if best_state is not None:
            model.load_state_dict(best_state)

        # Fit Platt calibration strictly on held-out validation similarities
        val_y, val_sim, _, _ = _collect_eval(val_loader)
        model.calibration.fit_validation(
            torch.tensor(val_sim, dtype=torch.float32, device=device),
            torch.tensor(val_y, dtype=torch.float32, device=device),
        )
        # Re-evaluate calibrated validation and final unseen test split
        val_y, val_sim, val_prob, val_groups = _collect_eval(val_loader)
        test_y, test_sim, test_prob, test_groups = _collect_eval(test_loader)

        val_final = evaluate_matching_predictions(val_y, val_sim, val_prob)
        test_final = evaluate_matching_predictions(test_y, test_sim, test_prob)
        test_rank = evaluate_ranking_groups(test_groups)

        metrics = {
            "val": val_final,
            "test": test_final,
            "test_retrieval": test_rank,
            "epochs_ran": len(history),
            "temperature": round(float(model.temperature.item()), 4),
            "calibration_target": "binary_semantic_match_validation_split",
        }
        tracker.log_metrics({f"test_{k}": v for k, v in test_final.items()})
        tracker.log_metrics({f"test_retrieval_{k}": v for k, v in test_rank.items()})

        with tempfile.TemporaryDirectory() as tmpdir:
            art_dir = Path(tmpdir)
            tokenizer.save(art_dir / "tokenizer.json")
            ckpt_path = art_dir / "model.pt"
            torch.save(
                {
                    "model_name": "matching",
                    "version": version,
                    "model_config": m_cfg.to_dict(),
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "epoch": len(history) - 1,
                    "best_val_auc": best_val_auc,
                    "skill_vocab": taxonomy.skill_vocab,
                    "reference_scores": test_prob.tolist(),
                },
                ckpt_path,
            )
            (art_dir / "training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
            (art_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
            tracker.log_artifacts(art_dir)

            registry = ModelRegistry(cfg.get("registry_dir", "./models_store"))
            record = registry.register_model(
                model_name="matching",
                version=version,
                source_artifact_dir=art_dir,
                checkpoint_filename="model.pt",
                dataset_version=bundle.metadata.version,
                data_origin=bundle.metadata.data_origin,
                git_revision=get_git_revision(),
                seed=seed,
                config={**cfg, "config_hash": compute_config_hash(cfg)},
                metrics=metrics,
                stage=cfg.get("stage", "staging"),
                mlflow_run_id=tracker.run_id,
                allow_overwrite_non_prod=bool(cfg.get("allow_overwrite_non_prod", False)),
            )
            if cfg.get("promote_to_production", False):
                record = registry.promote_to_production("matching", version)
            return record


# ---------------------------------------------------------------------------
# MODEL B: Candidate Learning-to-Rank Trainer (+ Classical Baseline)
# ---------------------------------------------------------------------------
def _build_ranking_groups(
    bundle: DatasetBundle, taxonomy: TalentTaxonomy
) -> dict[str, list[dict[str, Any]]]:
    cands = {row["candidate_id"]: row for row in bundle.candidates.to_dict(orient="records")}
    jobs = {row["job_id"]: row for row in bundle.jobs.to_dict(orient="records")}

    grouped: dict[str, dict[str, list[dict[str, Any]]]] = {"train": {}, "val": {}, "test": {}}
    for row in bundle.pairs.to_dict(orient="records"):
        c = cands[row["candidate_id"]]
        j = jobs[row["job_id"]]
        c_skills = json.loads(c["skills"])
        j_req = json.loads(j["required_skills"])
        j_pref = json.loads(j["preferred_skills"])
        # Use rubric-free deterministic cosine proxy on multi-hot skills if matching scores not precomputed
        c_vec = np.array(taxonomy.encode_skills_multihot(c_skills), dtype=np.float32)
        j_vec = np.array(taxonomy.encode_skills_multihot(j_req + j_pref), dtype=np.float32)
        sim_proxy = float(np.dot(c_vec, j_vec) / (np.linalg.norm(c_vec) * np.linalg.norm(j_vec) + 1e-8))
        feats = compute_pair_ranking_features(
            candidate_skills=c_skills,
            candidate_years=float(c["years_experience"]),
            candidate_education=c["education_level"],
            candidate_role_category=c["current_role_category"],
            job_required_skills=j_req,
            job_preferred_skills=j_pref,
            job_min_years=float(j["min_experience_years"]),
            job_education=j["education_requirement"],
            job_role_category=j["role_category"],
            semantic_similarity=sim_proxy,
            calibrated_confidence=0.5 * (sim_proxy + 1.0),
            taxonomy=taxonomy,
        )
        grouped[row["split"]].setdefault(row["job_id"], []).append(
            {
                "candidate_id": row["candidate_id"],
                "features": feats,
                "grade": int(row["relevance_grade"]),
            }
        )

    out: dict[str, list[dict[str, Any]]] = {}
    for split, job_map in grouped.items():
        out[split] = [
            {
                "job_id": jid,
                "features": np.array([item["features"] for item in items], dtype=np.float32),
                "grades": np.array([item["grade"] for item in items], dtype=np.float32),
            }
            for jid, items in sorted(job_map.items())
        ]
    return out


def _collate_ranking_groups(groups: list[dict[str, Any]]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    max_len = max(len(g["grades"]) for g in groups)
    n_feat = groups[0]["features"].shape[1]
    bsz = len(groups)
    feats = torch.zeros((bsz, max_len, n_feat), dtype=torch.float32)
    grades = torch.zeros((bsz, max_len), dtype=torch.float32)
    mask = torch.zeros((bsz, max_len), dtype=torch.bool)
    for i, g in enumerate(groups):
        L = len(g["grades"])
        feats[i, :L] = torch.from_numpy(g["features"])
        grades[i, :L] = torch.from_numpy(g["grades"])
        mask[i, :L] = True
    return feats, grades, mask


def train_ranking_model(cfg: dict[str, Any]) -> RegisteredModelRecord:
    seed = int(cfg.get("seed", 42))
    set_deterministic_seed(seed)
    device = resolve_device(cfg["training"].get("device", "auto"))
    taxonomy = get_taxonomy()
    bundle = _ensure_dataset(cfg)
    groups = _build_ranking_groups(bundle, taxonomy)

    # 1. Fit & evaluate classical scikit-learn GBDT baseline first (reproducible baseline)
    x_tr = np.vstack([g["features"] for g in groups["train"]])
    y_tr = np.concatenate([g["grades"] for g in groups["train"]])
    baseline = ClassicalRankingBaseline(random_state=seed).fit(x_tr, y_tr)
    baseline_test_groups = [
        (g["grades"].tolist(), baseline.predict(g["features"]).tolist()) for g in groups["test"]
    ]
    baseline_metrics = evaluate_ranking_groups(baseline_test_groups)

    # 2. Train PyTorch Learning-to-Rank model
    r_mode = cfg["model"].get("ranking_mode", "listwise")
    r_cfg = RankingModelConfig(
        num_features=x_tr.shape[1],
        hidden_dims=tuple(cfg["model"].get("hidden_dims", [64, 32])),
        dropout=float(cfg["model"].get("dropout", 0.15)),
        ranking_mode=r_mode,
    )
    model = CandidateRankerNet(r_cfg).to(device)
    criterion = build_ranking_loss(r_mode)

    epochs = int(cfg["training"].get("epochs", 40))
    lr = float(cfg["training"].get("learning_rate", 3e-3))
    patience = int(cfg["training"].get("early_stopping_patience", 8))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    train_f, train_g, train_m = _collate_ranking_groups(groups["train"])
    val_f, val_g, val_m = _collate_ranking_groups(groups["val"])

    def _eval_groups(split_groups: list[dict[str, Any]]) -> dict[str, float]:
        model.eval()
        eval_pairs = []
        with torch.inference_mode():
            for g in split_groups:
                sc = model(torch.from_numpy(g["features"]).to(device)).cpu().numpy()
                eval_pairs.append((g["grades"].tolist(), sc.tolist()))
        return evaluate_ranking_groups(eval_pairs)

    best_ndcg = -1.0
    best_state: dict[str, Any] | None = None
    no_improve = 0
    history: list[dict[str, Any]] = []
    version = str(cfg.get("version", "v1"))

    tracker = MLflowTracker(
        experiment_name=cfg.get("mlflow", {}).get("experiment_name", "talent-ranking"),
        enabled=bool(cfg.get("mlflow", {}).get("enabled", True)),
    )
    with tracker.start_run(run_name=f"ranking-{r_mode}-{version}", tags={"data_origin": bundle.metadata.data_origin}):
        tracker.log_params({**r_cfg.to_dict(), **cfg["training"], "dataset_version": bundle.metadata.version, "seed": seed})
        batch_groups = int(cfg["training"].get("batch_size", 16))
        n_train = train_f.size(0)
        for epoch in range(epochs):
            model.train()
            perm = torch.randperm(n_train)
            epoch_loss = 0.0
            n_steps = 0
            for start in range(0, n_train, batch_groups):
                idx = perm[start : start + batch_groups]
                bf = train_f[idx].to(device)
                bg = train_g[idx].to(device)
                bm = train_m[idx].to(device)
                optimizer.zero_grad(set_to_none=True)
                scores = model(bf)
                loss = criterion(scores, bg, bm)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                epoch_loss += float(loss.item())
                n_steps += 1
            scheduler.step()
            val_m_dict = _eval_groups(groups["val"])
            history.append({"epoch": epoch + 1, "train_loss": round(epoch_loss / max(1, n_steps), 4), **{f"val_{k}": v for k, v in val_m_dict.items()}})
            tracker.log_metrics({"train_loss": epoch_loss / max(1, n_steps), **{f"val_{k}": v for k, v in val_m_dict.items()}}, step=epoch + 1)

            if val_m_dict["ndcg_at_5"] > best_ndcg:
                best_ndcg = val_m_dict["ndcg_at_5"]
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    break

        if best_state is not None:
            model.load_state_dict(best_state)

        val_final = _eval_groups(groups["val"])
        test_final = _eval_groups(groups["test"])
        metrics = {
            "ranking_mode": r_mode,
            "val": val_final,
            "test": test_final,
            "classical_gbdt_baseline_test": baseline_metrics,
            "epochs_ran": len(history),
        }
        tracker.log_metrics({f"test_{k}": v for k, v in test_final.items()})
        tracker.log_metrics({f"baseline_test_{k}": v for k, v in baseline_metrics.items()})

        with tempfile.TemporaryDirectory() as tmpdir:
            art_dir = Path(tmpdir)
            torch.save(
                {
                    "model_name": "ranking",
                    "version": version,
                    "model_config": r_cfg.to_dict(),
                    "model_state_dict": model.state_dict(),
                },
                art_dir / "model.pt",
            )
            (art_dir / "training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
            (art_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
            tracker.log_artifacts(art_dir)

            registry = ModelRegistry(cfg.get("registry_dir", "./models_store"))
            record = registry.register_model(
                model_name="ranking",
                version=version,
                source_artifact_dir=art_dir,
                checkpoint_filename="model.pt",
                dataset_version=bundle.metadata.version,
                data_origin=bundle.metadata.data_origin,
                git_revision=get_git_revision(),
                seed=seed,
                config={**cfg, "config_hash": compute_config_hash(cfg)},
                metrics=metrics,
                stage=cfg.get("stage", "staging"),
                mlflow_run_id=tracker.run_id,
                allow_overwrite_non_prod=bool(cfg.get("allow_overwrite_non_prod", False)),
            )
            if cfg.get("promote_to_production", False):
                record = registry.promote_to_production("ranking", version)
            return record


# ---------------------------------------------------------------------------
# MODEL C: Skill Gap Prediction Trainer
# ---------------------------------------------------------------------------
def train_skill_gap_model(cfg: dict[str, Any]) -> RegisteredModelRecord:
    seed = int(cfg.get("seed", 42))
    set_deterministic_seed(seed)
    device = resolve_device(cfg["training"].get("device", "auto"))
    taxonomy = get_taxonomy()
    bundle = _ensure_dataset(cfg)

    cands = {r["candidate_id"]: r for r in bundle.candidates.to_dict(orient="records")}
    jobs = {r["job_id"]: r for r in bundle.jobs.to_dict(orient="records")}
    n_skills = len(taxonomy.skill_vocab)

    splits: dict[str, dict[str, list[Any]]] = {
        s: {"c_sk": [], "j_req": [], "j_pref": [], "exp": [], "gap_y": [], "imp_y": [], "tr_y": []}
        for s in ("train", "val", "test")
    }
    for row in bundle.pairs.to_dict(orient="records"):
        c = cands[row["candidate_id"]]
        j = jobs[row["job_id"]]
        c_list = json.loads(c["skills"])
        j_req_list = json.loads(j["required_skills"])
        j_pref_list = json.loads(j["preferred_skills"])
        c_set = set(c_list)

        c_vec = taxonomy.encode_skills_multihot(c_list)
        req_vec = taxonomy.encode_skills_multihot(j_req_list)
        pref_vec = taxonomy.encode_skills_multihot(j_pref_list)

        gap_target = [0.0] * n_skills
        imp_target = [0.0] * n_skills
        tr_target = [0.0] * n_skills
        for idx, skill_name in enumerate(taxonomy.skill_vocab):
            is_req = req_vec[idx] > 0.5
            is_pref = pref_vec[idx] > 0.5
            has_skill = c_vec[idx] > 0.5
            if (is_req or is_pref) and not has_skill:
                gap_target[idx] = 1.0
            if is_req:
                imp_target[idx] = 1.0
            elif is_pref:
                imp_target[idx] = 0.55
            if not has_skill:
                sources = taxonomy.find_transferable_sources(c_set, skill_name)
                if sources:
                    tr_target[idx] = float(sources[0][1])

        sp = splits[row["split"]]
        sp["c_sk"].append(c_vec)
        sp["j_req"].append(req_vec)
        sp["j_pref"].append(pref_vec)
        sp["exp"].append([min(1.0, float(c["years_experience"]) / 20.0), min(1.0, float(j["min_experience_years"]) / 20.0)])
        sp["gap_y"].append(gap_target)
        sp["imp_y"].append(imp_target)
        sp["tr_y"].append(tr_target)

    def _to_tensors(sp_name: str) -> dict[str, torch.Tensor]:
        return {k: torch.tensor(v, dtype=torch.float32) for k, v in splits[sp_name].items()}

    tr_t, val_t, te_t = _to_tensors("train"), _to_tensors("val"), _to_tensors("test")

    sg_cfg = SkillGapConfig(
        num_skills=n_skills,
        hidden_dim=int(cfg["model"].get("hidden_dim", 128)),
        dropout=float(cfg["model"].get("dropout", 0.15)),
    )
    model = SkillGapPredictorNet(sg_cfg).to(device)
    epochs = int(cfg["training"].get("epochs", 25))
    batch_size = int(cfg["training"].get("batch_size", 64))
    lr = float(cfg["training"].get("learning_rate", 3e-3))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)

    version = str(cfg.get("version", "v1"))
    tracker = MLflowTracker(
        experiment_name=cfg.get("mlflow", {}).get("experiment_name", "talent-skill-gap"),
        enabled=bool(cfg.get("mlflow", {}).get("enabled", True)),
    )
    best_f1 = -1.0
    best_state = None
    history: list[dict[str, Any]] = []

    with tracker.start_run(run_name=f"skill-gap-{version}", tags={"data_origin": bundle.metadata.data_origin}):
        tracker.log_params({**sg_cfg.to_dict(), **cfg["training"], "dataset_version": bundle.metadata.version, "seed": seed})
        n_tr = tr_t["c_sk"].size(0)
        for epoch in range(epochs):
            model.train()
            perm = torch.randperm(n_tr)
            total_loss = 0.0
            steps = 0
            for start in range(0, n_tr, batch_size):
                batch_idx = perm[start : start + batch_size]
                optimizer.zero_grad(set_to_none=True)
                out = model(
                    tr_t["c_sk"][batch_idx].to(device),
                    tr_t["j_req"][batch_idx].to(device),
                    tr_t["j_pref"][batch_idx].to(device),
                    tr_t["exp"][batch_idx].to(device),
                )
                loss_gap = F.binary_cross_entropy_with_logits(out["gap_logits"], tr_t["gap_y"][batch_idx].to(device))
                loss_imp = F.mse_loss(out["importance_scores"], tr_t["imp_y"][batch_idx].to(device))
                loss_tr = F.mse_loss(out["transfer_scores"], tr_t["tr_y"][batch_idx].to(device))
                loss = loss_gap + 0.5 * loss_imp + 0.5 * loss_tr
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                total_loss += float(loss.item())
                steps += 1

            model.eval()
            with torch.inference_mode():
                val_out = model(
                    val_t["c_sk"].to(device), val_t["j_req"].to(device), val_t["j_pref"].to(device), val_t["exp"].to(device)
                )
                val_m = evaluate_multilabel_predictions(val_t["gap_y"].numpy(), val_out["gap_probs"].cpu().numpy())
            history.append({"epoch": epoch + 1, "train_loss": round(total_loss / max(1, steps), 4), **{f"val_{k}": v for k, v in val_m.items()}})
            tracker.log_metrics({"train_loss": total_loss / max(1, steps), **{f"val_{k}": v for k, v in val_m.items()}}, step=epoch + 1)
            if val_m["micro_f1"] > best_f1:
                best_f1 = val_m["micro_f1"]
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if best_state is not None:
            model.load_state_dict(best_state)
        model.eval()
        with torch.inference_mode():
            te_out = model(te_t["c_sk"].to(device), te_t["j_req"].to(device), te_t["j_pref"].to(device), te_t["exp"].to(device))
            te_m = evaluate_multilabel_predictions(te_t["gap_y"].numpy(), te_out["gap_probs"].cpu().numpy())
            imp_mae = float(torch.mean(torch.abs(te_out["importance_scores"].cpu() - te_t["imp_y"])).item())
            tr_mae = float(torch.mean(torch.abs(te_out["transfer_scores"].cpu() - te_t["tr_y"])).item())

        metrics = {
            "test": {**te_m, "importance_mae": round(imp_mae, 4), "transfer_mae": round(tr_mae, 4)},
            "epochs_ran": len(history),
        }
        tracker.log_metrics({f"test_{k}": v for k, v in te_m.items()})

        with tempfile.TemporaryDirectory() as tmpdir:
            art_dir = Path(tmpdir)
            torch.save(
                {
                    "model_name": "skill_gap",
                    "version": version,
                    "model_config": sg_cfg.to_dict(),
                    "model_state_dict": model.state_dict(),
                    "skill_vocab": taxonomy.skill_vocab,
                },
                art_dir / "model.pt",
            )
            (art_dir / "training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
            (art_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
            tracker.log_artifacts(art_dir)

            registry = ModelRegistry(cfg.get("registry_dir", "./models_store"))
            record = registry.register_model(
                model_name="skill_gap",
                version=version,
                source_artifact_dir=art_dir,
                checkpoint_filename="model.pt",
                dataset_version=bundle.metadata.version,
                data_origin=bundle.metadata.data_origin,
                git_revision=get_git_revision(),
                seed=seed,
                config={**cfg, "config_hash": compute_config_hash(cfg)},
                metrics=metrics,
                stage=cfg.get("stage", "staging"),
                mlflow_run_id=tracker.run_id,
                allow_overwrite_non_prod=bool(cfg.get("allow_overwrite_non_prod", False)),
            )
            if cfg.get("promote_to_production", False):
                record = registry.promote_to_production("skill_gap", version)
            return record


# ---------------------------------------------------------------------------
# MODEL D: Multi-Label Career Path Recommender Trainer
# ---------------------------------------------------------------------------
def train_career_path_model(cfg: dict[str, Any]) -> RegisteredModelRecord:
    seed = int(cfg.get("seed", 42))
    set_deterministic_seed(seed)
    device = resolve_device(cfg["training"].get("device", "auto"))
    taxonomy = get_taxonomy()
    bundle = _ensure_dataset(cfg)

    n_skills = len(taxonomy.skill_vocab)
    n_roles = len(taxonomy.occupation_vocab)

    splits: dict[str, dict[str, list[Any]]] = {
        s: {"skills": [], "role_idx": [], "edu_idx": [], "num": [], "targets": []}
        for s in ("train", "val", "test")
    }
    for row in bundle.career_transitions.to_dict(orient="records"):
        sp = splits[row["split"]]
        sp["skills"].append(taxonomy.encode_skills_multihot(json.loads(row["skills"])))
        sp["role_idx"].append(taxonomy.occupation_to_idx.get(row["current_role_category"], n_roles))
        sp["edu_idx"].append(DEGREE_TO_IDX.get(str(row["education_level"]).lower(), 2))
        hist = json.loads(row.get("job_history", "[]"))
        sp["num"].append([min(1.0, float(row["years_experience"]) / 20.0), min(1.0, len(hist) / 6.0)])
        target_vec = [0.0] * n_roles
        for t_role in json.loads(row["target_roles"]):
            t_idx = taxonomy.occupation_to_idx.get(t_role)
            if t_idx is not None:
                target_vec[t_idx] = 1.0
        sp["targets"].append(target_vec)

    def _to_t(sp_name: str) -> dict[str, torch.Tensor]:
        sp = splits[sp_name]
        return {
            "skills": torch.tensor(sp["skills"], dtype=torch.float32),
            "role_idx": torch.tensor(sp["role_idx"], dtype=torch.long),
            "edu_idx": torch.tensor(sp["edu_idx"], dtype=torch.long),
            "num": torch.tensor(sp["num"], dtype=torch.float32),
            "targets": torch.tensor(sp["targets"], dtype=torch.float32),
        }

    tr_t, val_t, te_t = _to_t("train"), _to_t("val"), _to_t("test")
    cp_cfg = CareerPathConfig(
        num_skills=n_skills,
        num_roles=n_roles,
        hidden_dim=int(cfg["model"].get("hidden_dim", 128)),
        dropout=float(cfg["model"].get("dropout", 0.2)),
    )
    model = CareerPathRecommenderNet(cp_cfg).to(device)
    epochs = int(cfg["training"].get("epochs", 40))
    batch_size = int(cfg["training"].get("batch_size", 32))
    lr = float(cfg["training"].get("learning_rate", 4e-3))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)

    version = str(cfg.get("version", "v1"))
    tracker = MLflowTracker(
        experiment_name=cfg.get("mlflow", {}).get("experiment_name", "talent-career-path"),
        enabled=bool(cfg.get("mlflow", {}).get("enabled", True)),
    )
    best_map = -1.0
    best_state = None
    history: list[dict[str, Any]] = []

    with tracker.start_run(run_name=f"career-path-{version}", tags={"data_origin": bundle.metadata.data_origin}):
        tracker.log_params({**cp_cfg.to_dict(), **cfg["training"], "dataset_version": bundle.metadata.version, "seed": seed})
        n_tr = tr_t["skills"].size(0)
        for epoch in range(epochs):
            model.train()
            perm = torch.randperm(n_tr)
            total_loss = 0.0
            steps = 0
            for start in range(0, n_tr, batch_size):
                batch_idx = perm[start : start + batch_size]
                optimizer.zero_grad(set_to_none=True)
                out = model(
                    tr_t["skills"][batch_idx].to(device),
                    tr_t["role_idx"][batch_idx].to(device),
                    tr_t["edu_idx"][batch_idx].to(device),
                    tr_t["num"][batch_idx].to(device),
                )
                loss = F.binary_cross_entropy_with_logits(out["logits"], tr_t["targets"][batch_idx].to(device))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                total_loss += float(loss.item())
                steps += 1

            model.eval()
            with torch.inference_mode():
                val_out = model(
                    val_t["skills"].to(device),
                    val_t["role_idx"].to(device),
                    val_t["edu_idx"].to(device),
                    val_t["num"].to(device),
                )
                val_m = evaluate_multilabel_predictions(
                    val_t["targets"].numpy(), val_out["recommendation_scores"].cpu().numpy()
                )
            history.append({"epoch": epoch + 1, "train_loss": round(total_loss / max(1, steps), 4), **{f"val_{k}": v for k, v in val_m.items()}})
            tracker.log_metrics({"train_loss": total_loss / max(1, steps), **{f"val_{k}": v for k, v in val_m.items()}}, step=epoch + 1)
            if val_m["mean_ap"] > best_map:
                best_map = val_m["mean_ap"]
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if best_state is not None:
            model.load_state_dict(best_state)
        model.eval()
        with torch.inference_mode():
            te_out = model(
                te_t["skills"].to(device),
                te_t["role_idx"].to(device),
                te_t["edu_idx"].to(device),
                te_t["num"].to(device),
            )
            te_m = evaluate_multilabel_predictions(
                te_t["targets"].numpy(), te_out["recommendation_scores"].cpu().numpy()
            )
        metrics = {
            "test": te_m,
            "epochs_ran": len(history),
            "score_semantics": "career_path_recommendation_score_not_hiring_probability",
        }
        tracker.log_metrics({f"test_{k}": v for k, v in te_m.items()})

        with tempfile.TemporaryDirectory() as tmpdir:
            art_dir = Path(tmpdir)
            torch.save(
                {
                    "model_name": "career_path",
                    "version": version,
                    "model_config": cp_cfg.to_dict(),
                    "model_state_dict": model.state_dict(),
                    "skill_vocab": taxonomy.skill_vocab,
                    "occupation_vocab": taxonomy.occupation_vocab,
                },
                art_dir / "model.pt",
            )
            (art_dir / "training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
            (art_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
            tracker.log_artifacts(art_dir)

            registry = ModelRegistry(cfg.get("registry_dir", "./models_store"))
            record = registry.register_model(
                model_name="career_path",
                version=version,
                source_artifact_dir=art_dir,
                checkpoint_filename="model.pt",
                dataset_version=bundle.metadata.version,
                data_origin=bundle.metadata.data_origin,
                git_revision=get_git_revision(),
                seed=seed,
                config={**cfg, "config_hash": compute_config_hash(cfg)},
                metrics=metrics,
                stage=cfg.get("stage", "staging"),
                mlflow_run_id=tracker.run_id,
                allow_overwrite_non_prod=bool(cfg.get("allow_overwrite_non_prod", False)),
            )
            if cfg.get("promote_to_production", False):
                record = registry.promote_to_production("career_path", version)
            return record


def train_from_config(config_path: Path | str, resume_checkpoint: Path | None = None) -> RegisteredModelRecord:
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    model_type = cfg["model_type"]
    if model_type == "matching":
        return train_matching_model(cfg, resume_checkpoint=resume_checkpoint)
    if model_type == "ranking":
        return train_ranking_model(cfg)
    if model_type == "skill_gap":
        return train_skill_gap_model(cfg)
    if model_type == "career_path":
        return train_career_path_model(cfg)
    raise ValueError(f"Unknown model_type: {model_type}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a Talent Intelligence PyTorch model from YAML config.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML training config")
    parser.add_argument("--resume", type=str, default=None, help="Optional checkpoint path for recovery")
    args = parser.parse_args()

    record = train_from_config(args.config, resume_checkpoint=Path(args.resume) if args.resume else None)
    print(json.dumps(record.to_dict(), indent=2))


if __name__ == "__main__":
    main()
