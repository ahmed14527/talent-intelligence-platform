"""Config-driven PyTorch training CLI for all 4 Talent Intelligence models.

Enforces F-03 data integrity and governance invariants:
- Entity-aware splitting (`candidate_disjoint`, `job_disjoint`, `strict_cold_start`, `temporal`).
- Fail-closed automated leakage gates (`assert_split_integrity`) executed before training.
- Train-only tokenizer fitting with serialized `tokenizer_provenance.json` and SHA-256 checksum.
- Complete immutable `training_manifest.json` and `split_manifest.json` saved per run.
- Fail-closed model registry governance (synthetic models register as `experimental`, never `production`).

Usage:
    python -m ml.training.train --config configs/matching.yaml
    python -m ml.training.train --config configs/ranking.yaml
    python -m ml.training.train --config configs/skill_gap.yaml
    python -m ml.training.train --config configs/career_path.yaml
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader, Dataset

from ml.datasets.base import DatasetBundle
from ml.datasets.pipeline import load_processed_bundle, run_data_pipeline
from ml.datasets.splits import (
    SplitManifest,
    SplitStrategy,
    apply_split_strategy,
    assert_split_integrity,
)
from ml.datasets.synthetic import SyntheticTalentAdapter
from ml.datasets.taxonomy import TalentTaxonomy, get_taxonomy
from ml.evaluation.metrics import (
    evaluate_matching_predictions,
    evaluate_multilabel_predictions,
    evaluate_ranking_groups,
)
from ml.features.ranking_contract import (
    extract_canonical_ranking_features,
    get_ranking_feature_contract_metadata,
    validate_ranking_feature_matrix,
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
    get_git_revision,
    resolve_device,
    set_deterministic_seed,
)


def _ensure_dataset_with_split(
    cfg: dict[str, Any],
) -> tuple[DatasetBundle, SplitManifest]:
    """Load or generate dataset, enforce requested split strategy, and run fail-closed leakage gates."""
    data_cfg = cfg["data"]
    data_dir = Path(data_cfg["processed_dir"])
    seed = int(data_cfg.get("seed", cfg.get("seed", 42)))
    split_strategy: SplitStrategy = data_cfg.get("split_strategy", "candidate_disjoint")
    ratios_raw = data_cfg.get("split_ratios", [0.70, 0.15, 0.15])
    ratios = (float(ratios_raw[0]), float(ratios_raw[1]), float(ratios_raw[2]))

    if (data_dir / "dataset_metadata.json").exists():
        raw_bundle = load_processed_bundle(data_dir)
    else:
        adapter = SyntheticTalentAdapter(
            num_candidates=int(data_cfg.get("num_candidates", 320)),
            num_jobs=int(data_cfg.get("num_jobs", 90)),
            candidates_per_job=int(data_cfg.get("candidates_per_job", 16)),
            seed=seed,
        )
        raw_bundle, _ = run_data_pipeline(
            data_dir, adapter=adapter, seed=seed, split_strategy=split_strategy
        )

    # Always deterministically enforce the requested split strategy and verify zero leakage
    split_bundle, split_manifest = apply_split_strategy(
        raw_bundle,
        split_strategy=split_strategy,
        seed=seed,
        ratios=ratios,
    )
    assert_split_integrity(split_bundle, split_strategy)
    return split_bundle, split_manifest


def _build_training_manifest(
    *,
    model_name: str,
    version: str,
    training_run_id: str,
    bundle: DatasetBundle,
    split_manifest: SplitManifest,
    model_config: dict[str, Any],
    optimizer_config: dict[str, Any],
    seed: int,
    duration_seconds: float,
    best_checkpoint_info: dict[str, Any],
    mlflow_run_id: str | None,
    tokenizer_checksum_sha256: str | None = None,
    preprocessing_notes: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "model_name": model_name,
        "model_version": version,
        "training_run_id": training_run_id,
        "git_commit": get_git_revision(),
        "python_version": sys.version.split()[0],
        "pytorch_version": torch.__version__,
        "dataset_version": bundle.metadata.version,
        "dataset_fingerprint_sha256": bundle.metadata.checksum_sha256,
        "data_origin": bundle.metadata.data_origin,
        "split_strategy": split_manifest.split_strategy,
        "split_manifest_sha256": split_manifest.split_fingerprint_sha256,
        "tokenizer_checksum_sha256": tokenizer_checksum_sha256,
        "preprocessing_manifest": {
            "static_transforms": [
                "years_experience / 20.0 (clipped [0, 1])",
                "education_level -> ordinal_rank / 4.0",
                "certifications_count / 5.0 (clipped [0, 1])",
                "static ESCO/O*NET-aligned taxonomy multi-hot encoding",
            ],
            "learned_transforms_train_only": tokenizer_checksum_sha256 is not None,
            "notes": preprocessing_notes or [],
        },
        "model_architecture_config": model_config,
        "optimizer_config": optimizer_config,
        "seed": seed,
        "training_duration_seconds": round(duration_seconds, 3),
        "best_checkpoint_info": best_checkpoint_info,
        "evaluation_report_file": "metrics.json",
        "split_manifest_file": "split_manifest.json",
        "mlflow_run_id": mlflow_run_id,
        "mlflow_tracking_status": "logged" if mlflow_run_id else "unavailable_or_failed",
        "created_at": datetime.now(UTC).isoformat(),
    }


def _default_governance_metadata(
    *,
    bundle: DatasetBundle,
    split_manifest: SplitManifest,
    feature_contract_compatible: bool = True,
    notes: list[str] | None = None,
) -> dict[str, Any]:
    is_synthetic = str(bundle.metadata.data_origin).strip().lower() == "synthetic"
    return {
        "real_data_verified": False if is_synthetic else False,
        "production_eligible": False,
        "leakage_verified": split_manifest.leakage_checks_passed,
        "evaluation_verified": True,
        "feature_contract_compatible": feature_contract_compatible,
        "fairness_reviewed": False,
        "documentation_complete": True,
        "split_strategy": split_manifest.split_strategy,
        "notes": notes or [],
    }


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
    """Build split records and return texts STRICTLY from the training split only."""
    cands = {row["candidate_id"]: row for row in bundle.candidates.to_dict(orient="records")}
    jobs = {row["job_id"]: row for row in bundle.jobs.to_dict(orient="records")}

    cand_cache: dict[str, tuple[str, list[float]]] = {}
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

    splits: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    train_cand_ids: set[str] = set()
    train_job_ids: set[str] = set()

    for row in bundle.pairs.to_dict(orient="records"):
        cid, jid = row["candidate_id"], row["job_id"]
        sp = row["split"]
        c_txt, c_struct = cand_cache[cid]
        j_txt, j_struct = job_cache[jid]
        if sp == "train":
            train_cand_ids.add(cid)
            train_job_ids.add(jid)
        splits[sp].append(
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

    # STRICT TRAIN-ONLY CORPUS: never includes validation-only or test-only texts!
    train_only_texts: list[str] = [cand_cache[cid][0] for cid in sorted(train_cand_ids)] + [
        job_cache[jid][0] for jid in sorted(train_job_ids)
    ]
    return splits, train_only_texts


def train_matching_model(
    cfg: dict[str, Any], resume_checkpoint: Path | None = None
) -> RegisteredModelRecord:
    t0 = time.perf_counter()
    seed = int(cfg.get("seed", 42))
    set_deterministic_seed(seed)
    device = resolve_device(cfg["training"].get("device", "auto"))
    use_amp = bool(cfg["training"].get("amp", True)) and device.type == "cuda"
    taxonomy = get_taxonomy()
    bundle, split_manifest = _ensure_dataset_with_split(cfg)

    splits, train_only_texts = _prepare_matching_records(bundle, taxonomy)
    max_len = int(cfg["model"].get("max_length", 128))
    vocab_size = int(cfg["model"].get("vocab_size", 2048))
    cfg_hash = compute_config_hash(cfg)

    # Fit tokenizer strictly on training split texts only (or load matching tokenizer on resume)
    if resume_checkpoint and resume_checkpoint.exists():
        resume_tok = resume_checkpoint.parent / "tokenizer.json"
        if resume_tok.exists():
            tokenizer = TalentTokenizer.load(resume_tok, max_length=max_len)
        else:
            tokenizer = TalentTokenizer.train_from_texts(
                train_only_texts,
                vocab_size=vocab_size,
                max_length=max_len,
                corpus_split="train_only",
                training_dataset_version=bundle.metadata.version,
                training_dataset_fingerprint=bundle.metadata.checksum_sha256,
                training_split_fingerprint=split_manifest.split_fingerprint_sha256,
                seed=seed,
                config_hash=cfg_hash,
            )
    else:
        tokenizer = TalentTokenizer.train_from_texts(
            train_only_texts,
            vocab_size=vocab_size,
            max_length=max_len,
            corpus_split="train_only",
            training_dataset_version=bundle.metadata.version,
            training_dataset_fingerprint=bundle.metadata.checksum_sha256,
            training_split_fingerprint=split_manifest.split_fingerprint_sha256,
            seed=seed,
            config_hash=cfg_hash,
        )

    train_ds = MatchingPairDataset(splits["train"], tokenizer, taxonomy, max_len)
    val_ds = MatchingPairDataset(splits["val"], tokenizer, taxonomy, max_len)
    test_ds = MatchingPairDataset(splits["test"], tokenizer, taxonomy, max_len)

    # Record UNK statistics on val/test to confirm genuine OOV handling
    val_unk_stats = tokenizer.encode_with_unk_stats(
        [r["cand_text"] for r in splits["val"]] + [r["job_text"] for r in splits["val"]],
        max_length=max_len,
    )
    test_unk_stats = tokenizer.encode_with_unk_stats(
        [r["cand_text"] for r in splits["test"]] + [r["job_text"] for r in splits["test"]],
        max_length=max_len,
    )

    batch_size = int(cfg["training"].get("batch_size", 32))
    pin_mem = device.type == "cuda"
    g = torch.Generator()
    g.manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, pin_memory=pin_mem, generator=g)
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
    best_epoch = 0
    best_state: dict[str, Any] | None = None
    if resume_checkpoint and resume_checkpoint.exists():
        ckpt = torch.load(resume_checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "scheduler_state_dict" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_val_auc = float(ckpt.get("best_val_auc", -1.0))

    tracker = MLflowTracker(
        experiment_name=cfg.get("mlflow", {}).get("experiment_name", "talent-matching"),
        enabled=bool(cfg.get("mlflow", {}).get("enabled", True)),
    )

    def _collect_eval(
        loader: DataLoader,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[tuple[list[float], list[float]]]]:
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
                g_arr = batch["grade"].numpy()
                y_true.extend(y.tolist())
                sims.extend(s.tolist())
                probs.extend(p.tolist())
                for jid, gr, sc in zip(batch["job_id"], g_arr.tolist(), s.tolist(), strict=False):
                    by_job.setdefault(jid, ([], []))[0].append(gr)
                    by_job[jid][1].append(sc)
        return np.array(y_true), np.array(sims), np.array(probs), list(by_job.values())

    history: list[dict[str, Any]] = []
    no_improve = 0
    version = str(cfg.get("version", "v2"))
    training_run_id = f"matching-{version}-{uuid.uuid4().hex[:8]}"

    with tracker.start_run(
        run_name=f"matching-{version}",
        tags={
            "data_origin": bundle.metadata.data_origin,
            "split_strategy": split_manifest.split_strategy,
        },
    ):
        tracker.log_params(
            {
                **m_cfg.to_dict(),
                **cfg["training"],
                "dataset_version": bundle.metadata.version,
                "split_strategy": split_manifest.split_strategy,
                "seed": seed,
            }
        )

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
                        pair_similarity=out["similarity_score"],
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
            epoch_record = {
                "epoch": epoch + 1,
                "train_loss": round(train_loss, 4),
                **{f"val_{k}": v for k, v in val_metrics.items()},
            }
            history.append(epoch_record)
            tracker.log_metrics(
                {"train_loss": train_loss, **{f"val_{k}": v for k, v in val_metrics.items()}},
                step=epoch + 1,
            )

            if val_metrics["roc_auc"] > best_val_auc:
                best_val_auc = val_metrics["roc_auc"]
                best_epoch = epoch + 1
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    break

        if best_state is not None:
            model.load_state_dict(best_state)

        # Fit Platt calibration strictly on held-out validation similarities (NEVER test)
        val_y, val_sim, _, _ = _collect_eval(val_loader)
        model.calibration.fit_validation(
            torch.tensor(val_sim, dtype=torch.float32, device=device),
            torch.tensor(val_y, dtype=torch.float32, device=device),
        )
        # Re-evaluate calibrated validation and final isolated test split
        val_y, val_sim, val_prob, _ = _collect_eval(val_loader)
        test_y, test_sim, test_prob, test_groups = _collect_eval(test_loader)

        val_final = evaluate_matching_predictions(val_y, val_sim, val_prob)
        test_final = evaluate_matching_predictions(test_y, test_sim, test_prob)
        test_rank = evaluate_ranking_groups(test_groups)

        duration = time.perf_counter() - t0
        metrics = {
            "split_strategy": split_manifest.split_strategy,
            "split_fingerprint_sha256": split_manifest.split_fingerprint_sha256,
            "data_origin": bundle.metadata.data_origin,
            "val": val_final,
            "test": test_final,
            "test_retrieval": test_rank,
            "ranking_query_audit": split_manifest.ranking_query_audit,
            "tokenizer_fitting_corpus": "train_only",
            "tokenizer_val_unk_rate": val_unk_stats["unk_rate"],
            "tokenizer_test_unk_rate": test_unk_stats["unk_rate"],
            "epochs_ran": len(history),
            "best_epoch": best_epoch,
            "temperature": round(float(model.temperature.item()), 4),
            "calibration_target": "binary_semantic_match_validation_split",
            "score_semantics": "calibrated_synthetic_rubric_confidence_not_hiring_probability"
            if bundle.metadata.data_origin == "synthetic"
            else "calibrated_match_confidence_not_hiring_probability",
        }
        tracker.log_metrics({f"test_{k}": v for k, v in test_final.items()})
        tracker.log_metrics({f"test_retrieval_{k}": v for k, v in test_rank.items()})

        with tempfile.TemporaryDirectory() as tmpdir:
            art_dir = Path(tmpdir)
            tok_sha = tokenizer.save(art_dir / "tokenizer.json")
            split_manifest.save(art_dir / "split_manifest.json")

            ckpt_path = art_dir / "model.pt"
            torch.save(
                {
                    "model_name": "matching",
                    "version": version,
                    "training_run_id": training_run_id,
                    "model_config": m_cfg.to_dict(),
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "epoch": len(history) - 1,
                    "best_val_auc": best_val_auc,
                    "skill_vocab": taxonomy.skill_vocab,
                    "tokenizer_checksum_sha256": tok_sha,
                    "split_strategy": split_manifest.split_strategy,
                    "split_manifest_sha256": split_manifest.split_fingerprint_sha256,
                    "reference_scores": test_prob.tolist(),
                },
                ckpt_path,
            )
            (art_dir / "training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
            (art_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
            t_manifest = _build_training_manifest(
                model_name="matching",
                version=version,
                training_run_id=training_run_id,
                bundle=bundle,
                split_manifest=split_manifest,
                model_config=m_cfg.to_dict(),
                optimizer_config={"optimizer": "AdamW", "lr": lr, "weight_decay": weight_decay},
                seed=seed,
                duration_seconds=duration,
                best_checkpoint_info={"best_epoch": best_epoch, "best_val_roc_auc": best_val_auc},
                mlflow_run_id=tracker.run_id,
                tokenizer_checksum_sha256=tok_sha,
                preprocessing_notes=[
                    "TalentTokenizer fitted strictly on unique train-split candidate & job texts only.",
                    "PlattCalibrationHead fitted strictly on held-out validation similarities.",
                ],
            )
            (art_dir / "training_manifest.json").write_text(json.dumps(t_manifest, indent=2), encoding="utf-8")
            tracker.log_artifacts(art_dir)

            registry = ModelRegistry(cfg.get("registry_dir", "./models_store"))
            gov = _default_governance_metadata(
                bundle=bundle,
                split_manifest=split_manifest,
                feature_contract_compatible=True,
                notes=[
                    "Synthetic benchmark training only; real-world hiring performance is UNVALIDATED."
                    if bundle.metadata.data_origin == "synthetic"
                    else "Verify real-world fairness & approver sign-off before promotion."
                ],
            )
            record = registry.register_model(
                model_name="matching",
                version=version,
                source_artifact_dir=art_dir,
                checkpoint_filename="model.pt",
                dataset_version=bundle.metadata.version,
                data_origin=bundle.metadata.data_origin,
                git_revision=get_git_revision(),
                seed=seed,
                config={**cfg, "config_hash": cfg_hash},
                metrics=metrics,
                stage=cfg.get("stage", "experimental"),
                mlflow_run_id=tracker.run_id,
                allow_overwrite_non_prod=bool(cfg.get("allow_overwrite_non_prod", False)),
                training_run_id=training_run_id,
                split_strategy=split_manifest.split_strategy,
                split_manifest_sha256=split_manifest.split_fingerprint_sha256,
                tokenizer_checksum_sha256=tok_sha,
                leakage_checks_passed=True,
                governance=gov,
            )
            if cfg.get("promote_to_production", False):
                record = registry.promote_to_production("matching", version)
            return record


# ---------------------------------------------------------------------------
# MODEL B: Candidate Learning-to-Rank Trainer (+ OOF Model A Features, F-08)
# ---------------------------------------------------------------------------
def _score_pairs_with_matching_model(
    model: DualEncoderMatchingModel,
    tokenizer: TalentTokenizer,
    records: list[dict[str, Any]],
    taxonomy: TalentTaxonomy,
    device: torch.device,
) -> dict[tuple[str, str], tuple[float, float]]:
    if not records:
        return {}
    ds = MatchingPairDataset(records, tokenizer, taxonomy, model.config.max_length)
    loader = DataLoader(ds, batch_size=64, shuffle=False)
    model.eval()
    scores_map: dict[tuple[str, str], tuple[float, float]] = {}
    offset = 0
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
            sims = out["similarity_score"].cpu().numpy()
            confs = out["calibrated_confidence"].cpu().numpy()
            bsz = len(sims)
            for i in range(bsz):
                rec = records[offset + i]
                scores_map[(rec["candidate_id"], rec["job_id"])] = (float(sims[i]), float(confs[i]))
            offset += bsz
    return scores_map


def _compute_model_a_oof_and_eval_scores(
    bundle: DatasetBundle,
    taxonomy: TalentTaxonomy,
    *,
    registry_dir: Path | str,
    upstream_matching_version: str | None,
    oof_folds: int,
    oof_epochs: int,
    seed: int,
    device: torch.device,
) -> tuple[dict[tuple[str, str], tuple[float, float]], str]:
    """Generate leakage-free Model A (similarity, calibrated_confidence) features for Model B (F-08).

    - `train` pairs: K-fold candidate-disjoint Out-of-Fold (OOF) Model A predictions so no training
      pair is scored by a Model A that trained on that candidate.
    - `val` and `test` pairs: Scored by the exact registered upstream Model A checkpoint + tokenizer,
      guaranteeing numerical parity with online serving (`InferenceEngine.rank_candidates`).
    """
    registry = ModelRegistry(registry_dir)
    match_rec = registry.get_version("matching", upstream_matching_version)
    if match_rec is None:
        raise RuntimeError(
            f"Upstream matching model '{upstream_matching_version or 'active'}' not found in "
            f"{registry_dir}. Train Model A before training Model B with use_model_a_oof=True."
        )
    ckpt_path = registry.verify_artifact_integrity(match_rec, check_manifest=False)
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    base_cfg = MatchingModelConfig(**payload["model_config"])
    upstream_model = DualEncoderMatchingModel(base_cfg).to(device)
    upstream_model.load_state_dict(payload["model_state_dict"])
    upstream_model.eval()
    upstream_tok = TalentTokenizer.load(
        Path(match_rec.artifact_dir) / "tokenizer.json",
        max_length=base_cfg.max_length,
        expected_sha256=match_rec.tokenizer_checksum_sha256,
    )

    splits, _ = _prepare_matching_records(bundle, taxonomy)
    pair_scores: dict[tuple[str, str], tuple[float, float]] = {}

    # 1. Exact upstream checkpoint scores for val & test (matches online serving identically)
    pair_scores.update(
        _score_pairs_with_matching_model(upstream_model, upstream_tok, splits["val"], taxonomy, device)
    )
    pair_scores.update(
        _score_pairs_with_matching_model(upstream_model, upstream_tok, splits["test"], taxonomy, device)
    )

    # 2. Candidate-disjoint K-fold Out-of-Fold predictions for train split
    train_records = splits["train"]
    train_cands = sorted({r["candidate_id"] for r in train_records})
    rng = np.random.default_rng(seed)
    shuffled_cands = list(train_cands)
    rng.shuffle(shuffled_cands)
    k_folds = max(2, min(int(oof_folds), len(shuffled_cands)))
    cand_to_fold = {cid: idx % k_folds for idx, cid in enumerate(shuffled_cands)}

    for fold_idx in range(k_folds):
        fold_val = [r for r in train_records if cand_to_fold[r["candidate_id"]] == fold_idx]
        fold_tr_all = [r for r in train_records if cand_to_fold[r["candidate_id"]] != fold_idx]
        if not fold_val or not fold_tr_all:
            continue

        # Hold out 15% of fold_tr_all candidates strictly for fold calibration (no fold_val leakage!)
        fold_tr_cands = sorted({r["candidate_id"] for r in fold_tr_all})
        cal_cut = max(1, int(0.15 * len(fold_tr_cands)))
        cal_cands = set(fold_tr_cands[:cal_cut])
        fold_tr = [r for r in fold_tr_all if r["candidate_id"] not in cal_cands] or fold_tr_all
        fold_cal = [r for r in fold_tr_all if r["candidate_id"] in cal_cands] or fold_tr_all

        fold_texts = sorted({r["cand_text"] for r in fold_tr} | {r["job_text"] for r in fold_tr})
        fold_tok = TalentTokenizer.train_from_texts(
            fold_texts,
            vocab_size=min(base_cfg.vocab_size, 1024),
            max_length=base_cfg.max_length,
            corpus_split="train_only",
            seed=seed + fold_idx,
        )
        fold_cfg = MatchingModelConfig(
            **{
                **base_cfg.to_dict(),
                "vocab_size": fold_tok.vocab_size,
                "d_model": min(base_cfg.d_model, 64),
                "dim_feedforward": min(base_cfg.dim_feedforward, 128),
                "num_layers": 1,
                "embedding_dim": min(base_cfg.embedding_dim, 64),
            }
        )
        set_deterministic_seed(seed + 100 + fold_idx)
        fold_model = DualEncoderMatchingModel(fold_cfg).to(device)
        fold_crit = InfoNCELoss(
            hard_negative_weight=fold_cfg.hard_negative_weight,
            hard_negative_top_k=fold_cfg.hard_negative_top_k,
        )
        fold_opt = torch.optim.AdamW(fold_model.parameters(), lr=2.5e-3, weight_decay=1e-2)
        fold_ds = MatchingPairDataset(fold_tr, fold_tok, taxonomy, fold_cfg.max_length)
        fold_loader = DataLoader(fold_ds, batch_size=32, shuffle=True)

        for _ in range(max(1, int(oof_epochs))):
            fold_model.train()
            for batch in fold_loader:
                fold_opt.zero_grad(set_to_none=True)
                out = fold_model(
                    batch["cand_input_ids"].to(device),
                    batch["cand_attention_mask"].to(device),
                    batch["cand_struct"].to(device),
                    batch["job_input_ids"].to(device),
                    batch["job_attention_mask"].to(device),
                    batch["job_struct"].to(device),
                )
                loss = fold_crit(
                    out["candidate_embedding"],
                    out["job_embedding"],
                    batch["label"].to(device),
                    fold_model.temperature,
                    pair_similarity=out["similarity_score"],
                )["loss"]
                loss.backward()
                torch.nn.utils.clip_grad_norm_(fold_model.parameters(), 1.0)
                fold_opt.step()

        # Fit fold Platt calibration strictly on fold_cal (never fold_val)
        cal_ds = MatchingPairDataset(fold_cal, fold_tok, taxonomy, fold_cfg.max_length)
        cal_loader = DataLoader(cal_ds, batch_size=64, shuffle=False)
        cal_sims, cal_labels = [], []
        fold_model.eval()
        with torch.inference_mode():
            for batch in cal_loader:
                out = fold_model(
                    batch["cand_input_ids"].to(device),
                    batch["cand_attention_mask"].to(device),
                    batch["cand_struct"].to(device),
                    batch["job_input_ids"].to(device),
                    batch["job_attention_mask"].to(device),
                    batch["job_struct"].to(device),
                )
                cal_sims.append(out["similarity_score"].cpu())
                cal_labels.append(batch["label"])
        fold_model.calibration.fit_validation(
            torch.cat(cal_sims).to(device), torch.cat(cal_labels).to(device)
        )

        # Predict strictly out-of-fold on fold_val
        pair_scores.update(
            _score_pairs_with_matching_model(fold_model, fold_tok, fold_val, taxonomy, device)
        )

    return pair_scores, match_rec.version


def _build_ranking_groups(
    bundle: DatasetBundle,
    taxonomy: TalentTaxonomy,
    *,
    pair_matching_scores: dict[tuple[str, str], tuple[float, float]] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    cands = {row["candidate_id"]: row for row in bundle.candidates.to_dict(orient="records")}
    jobs = {row["job_id"]: row for row in bundle.jobs.to_dict(orient="records")}

    grouped: dict[str, dict[str, list[dict[str, Any]]]] = {"train": {}, "val": {}, "test": {}}
    for row in bundle.pairs.to_dict(orient="records"):
        cid = row["candidate_id"]
        jid = row["job_id"]
        c = cands[cid]
        j = jobs[jid]
        c_skills = json.loads(c["skills"])
        j_req = json.loads(j["required_skills"])
        j_pref = json.loads(j["preferred_skills"])

        if pair_matching_scores is not None and (cid, jid) in pair_matching_scores:
            sim_val, conf_val = pair_matching_scores[(cid, jid)]
        else:
            # Legacy proxy fallback (used only when explicitly requested without Model A)
            c_vec = np.array(taxonomy.encode_skills_multihot(c_skills), dtype=np.float32)
            j_vec = np.array(taxonomy.encode_skills_multihot(j_req + j_pref), dtype=np.float32)
            sim_val = float(np.dot(c_vec, j_vec) / (np.linalg.norm(c_vec) * np.linalg.norm(j_vec) + 1e-8))
            conf_val = 0.5 * (sim_val + 1.0)

        feats = extract_canonical_ranking_features(
            candidate_skills=c_skills,
            candidate_years=float(c["years_experience"]),
            candidate_education=c["education_level"],
            candidate_role_category=c["current_role_category"],
            job_required_skills=j_req,
            job_preferred_skills=j_pref,
            job_min_years=float(j["min_experience_years"]),
            job_education=j["education_requirement"],
            job_role_category=j["role_category"],
            semantic_similarity=sim_val,
            calibrated_confidence=conf_val,
            taxonomy=taxonomy,
        )
        grouped[row["split"]].setdefault(jid, []).append(
            {
                "candidate_id": cid,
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


def _filter_evaluable_groups(
    groups: list[dict[str, Any]],
    *,
    min_candidates: int = 2,
    positive_threshold: float = 2.0,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    evaluable: list[dict[str, Any]] = []
    excluded_small = 0
    excluded_no_pos = 0
    for g in groups:
        if len(g["grades"]) < min_candidates:
            excluded_small += 1
        elif not bool(np.any(g["grades"] >= positive_threshold)):
            excluded_no_pos += 1
        else:
            evaluable.append(g)
    return evaluable, {
        "total_groups": len(groups),
        "evaluable_groups": len(evaluable),
        "excluded_too_small": excluded_small,
        "excluded_no_positive": excluded_no_pos,
    }


def _collate_ranking_groups(
    groups: list[dict[str, Any]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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
    t0 = time.perf_counter()
    seed = int(cfg.get("seed", 42))
    set_deterministic_seed(seed)
    device = resolve_device(cfg["training"].get("device", "auto"))
    taxonomy = get_taxonomy()
    bundle, split_manifest = _ensure_dataset_with_split(cfg)

    registry_dir = cfg.get("registry_dir", "./models_store")
    use_model_a_oof = bool(cfg["model"].get("use_model_a_oof", False))
    upstream_matching_version: str | None = cfg["model"].get("upstream_matching_version")
    pair_matching_scores: dict[tuple[str, str], tuple[float, float]] | None = None
    resolved_matching_ver: str | None = None

    if use_model_a_oof:
        pair_matching_scores, resolved_matching_ver = _compute_model_a_oof_and_eval_scores(
            bundle,
            taxonomy,
            registry_dir=registry_dir,
            upstream_matching_version=upstream_matching_version,
            oof_folds=int(cfg["model"].get("oof_folds", 3)),
            oof_epochs=int(cfg["model"].get("oof_epochs", 4)),
            seed=seed,
            device=device,
        )

    contract_meta = get_ranking_feature_contract_metadata(
        upstream_matching_version=resolved_matching_ver
    )
    groups = _build_ranking_groups(bundle, taxonomy, pair_matching_scores=pair_matching_scores)
    for sp_groups in groups.values():
        if sp_groups:
            validate_ranking_feature_matrix(
                np.vstack([g["features"] for g in sp_groups]),
                expected_contract_version=contract_meta["contract_version"],
                expected_schema_sha256=contract_meta["schema_sha256"],
            )

    val_eval_groups, val_group_audit = _filter_evaluable_groups(groups["val"])
    test_eval_groups, test_group_audit = _filter_evaluable_groups(groups["test"])
    # Fall back to all groups only if every group in a very sparse split lacked >=2 candidates
    effective_val_groups = val_eval_groups or groups["val"]
    effective_test_groups = test_eval_groups or groups["test"]

    # 1. Fit & evaluate classical scikit-learn GBDT baseline strictly on train split
    x_tr = np.vstack([g["features"] for g in groups["train"]])
    y_tr = np.concatenate([g["grades"] for g in groups["train"]])
    baseline = ClassicalRankingBaseline(random_state=seed).fit(x_tr, y_tr)
    baseline_test_groups = [
        (g["grades"].tolist(), baseline.predict(g["features"]).tolist())
        for g in effective_test_groups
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

    def _eval_groups(split_groups: list[dict[str, Any]]) -> dict[str, float]:
        model.eval()
        eval_pairs = []
        with torch.inference_mode():
            for g in split_groups:
                sc = model(torch.from_numpy(g["features"]).to(device)).cpu().numpy()
                eval_pairs.append((g["grades"].tolist(), sc.tolist()))
        return evaluate_ranking_groups(eval_pairs)

    best_ndcg = -1.0
    best_epoch = 0
    best_state: dict[str, Any] | None = None
    no_improve = 0
    history: list[dict[str, Any]] = []
    version = str(cfg.get("version", "v2"))
    training_run_id = f"ranking-{version}-{uuid.uuid4().hex[:8]}"

    tracker = MLflowTracker(
        experiment_name=cfg.get("mlflow", {}).get("experiment_name", "talent-ranking"),
        enabled=bool(cfg.get("mlflow", {}).get("enabled", True)),
    )
    with tracker.start_run(
        run_name=f"ranking-{r_mode}-{version}",
        tags={
            "data_origin": bundle.metadata.data_origin,
            "split_strategy": split_manifest.split_strategy,
        },
    ):
        tracker.log_params(
            {
                **r_cfg.to_dict(),
                **cfg["training"],
                "dataset_version": bundle.metadata.version,
                "split_strategy": split_manifest.split_strategy,
                "seed": seed,
            }
        )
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
            val_m_dict = _eval_groups(effective_val_groups)
            history.append(
                {
                    "epoch": epoch + 1,
                    "train_loss": round(epoch_loss / max(1, n_steps), 4),
                    **{f"val_{k}": v for k, v in val_m_dict.items()},
                }
            )
            tracker.log_metrics(
                {"train_loss": epoch_loss / max(1, n_steps), **{f"val_{k}": v for k, v in val_m_dict.items()}},
                step=epoch + 1,
            )

            if val_m_dict["ndcg_at_5"] > best_ndcg:
                best_ndcg = val_m_dict["ndcg_at_5"]
                best_epoch = epoch + 1
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    break

        if best_state is not None:
            model.load_state_dict(best_state)

        val_final = _eval_groups(effective_val_groups)
        test_final = _eval_groups(effective_test_groups)
        duration = time.perf_counter() - t0
        metrics = {
            "split_strategy": split_manifest.split_strategy,
            "split_fingerprint_sha256": split_manifest.split_fingerprint_sha256,
            "data_origin": bundle.metadata.data_origin,
            "ranking_mode": r_mode,
            "feature_contract_version": contract_meta["contract_version"],
            "feature_contract_sha256": contract_meta["schema_sha256"],
            "upstream_matching_version": resolved_matching_ver,
            "use_model_a_oof": use_model_a_oof,
            "val": val_final,
            "test": test_final,
            "classical_gbdt_baseline_test": baseline_metrics,
            "val_group_audit": val_group_audit,
            "test_group_audit": test_group_audit,
            "epochs_ran": len(history),
            "best_epoch": best_epoch,
            "deployment_limitation": (
                "Synthetic benchmark model only; production promotion blocked by F-03 synthetic data gate."
                if use_model_a_oof
                else "F-08 UNRESOLVED in proxy mode: Model B trained on skill cosine proxy rather than Model A OOF outputs."
            ),
        }
        tracker.log_metrics({f"test_{k}": v for k, v in test_final.items()})
        tracker.log_metrics({f"baseline_test_{k}": v for k, v in baseline_metrics.items()})

        with tempfile.TemporaryDirectory() as tmpdir:
            art_dir = Path(tmpdir)
            split_manifest.save(art_dir / "split_manifest.json")
            (art_dir / "feature_contract.json").write_text(
                json.dumps(contract_meta, indent=2), encoding="utf-8"
            )
            torch.save(
                {
                    "model_name": "ranking",
                    "version": version,
                    "training_run_id": training_run_id,
                    "model_config": r_cfg.to_dict(),
                    "model_state_dict": model.state_dict(),
                    "split_strategy": split_manifest.split_strategy,
                    "split_manifest_sha256": split_manifest.split_fingerprint_sha256,
                    "feature_contract_version": contract_meta["contract_version"],
                    "feature_contract_sha256": contract_meta["schema_sha256"],
                    "upstream_matching_version": resolved_matching_ver,
                },
                art_dir / "model.pt",
            )
            (art_dir / "training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
            (art_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
            t_manifest = _build_training_manifest(
                model_name="ranking",
                version=version,
                training_run_id=training_run_id,
                bundle=bundle,
                split_manifest=split_manifest,
                model_config=r_cfg.to_dict(),
                optimizer_config={"optimizer": "AdamW", "lr": lr, "weight_decay": 1e-2},
                seed=seed,
                duration_seconds=duration,
                best_checkpoint_info={"best_epoch": best_epoch, "best_val_ndcg_at_5": best_ndcg},
                mlflow_run_id=tracker.run_id,
                preprocessing_notes=[
                    f"Feature contract: {contract_meta['contract_version']} (sha256={contract_meta['schema_sha256'][:16]}).",
                    (
                        f"F-08 aligned: K-fold candidate-disjoint OOF Model A on train; exact matching:{resolved_matching_ver} on val/test/serving."
                        if use_model_a_oof
                        else "Legacy proxy mode: features[0..1] use skill cosine proxy."
                    ),
                ],
            )
            (art_dir / "training_manifest.json").write_text(json.dumps(t_manifest, indent=2), encoding="utf-8")
            tracker.log_artifacts(art_dir)

            registry = ModelRegistry(registry_dir)
            gov = _default_governance_metadata(
                bundle=bundle,
                split_manifest=split_manifest,
                feature_contract_compatible=use_model_a_oof,
                notes=[
                    "Feature contract parity verified (F-08); remains experimental under F-03 synthetic gate."
                    if use_model_a_oof
                    else "Blocked from production by F-03 (synthetic) and F-08 (training-serving feature skew)."
                ],
            )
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
                stage=cfg.get("stage", "experimental"),
                mlflow_run_id=tracker.run_id,
                allow_overwrite_non_prod=bool(cfg.get("allow_overwrite_non_prod", False)),
                training_run_id=training_run_id,
                split_strategy=split_manifest.split_strategy,
                split_manifest_sha256=split_manifest.split_fingerprint_sha256,
                leakage_checks_passed=True,
                governance=gov,
            )
            if cfg.get("promote_to_production", False):
                record = registry.promote_to_production("ranking", version)
            return record


# ---------------------------------------------------------------------------
# MODEL C: Skill Gap Prediction Trainer
# ---------------------------------------------------------------------------
def train_skill_gap_model(cfg: dict[str, Any]) -> RegisteredModelRecord:
    t0 = time.perf_counter()
    seed = int(cfg.get("seed", 42))
    set_deterministic_seed(seed)
    device = resolve_device(cfg["training"].get("device", "auto"))
    taxonomy = get_taxonomy()
    bundle, split_manifest = _ensure_dataset_with_split(cfg)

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
        sp["exp"].append(
            [
                min(1.0, float(c["years_experience"]) / 20.0),
                min(1.0, float(j["min_experience_years"]) / 20.0),
            ]
        )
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

    version = str(cfg.get("version", "v2"))
    training_run_id = f"skill-gap-{version}-{uuid.uuid4().hex[:8]}"
    tracker = MLflowTracker(
        experiment_name=cfg.get("mlflow", {}).get("experiment_name", "talent-skill-gap"),
        enabled=bool(cfg.get("mlflow", {}).get("enabled", True)),
    )
    best_f1 = -1.0
    best_epoch = 0
    best_state = None
    history: list[dict[str, Any]] = []

    with tracker.start_run(
        run_name=f"skill-gap-{version}",
        tags={
            "data_origin": bundle.metadata.data_origin,
            "split_strategy": split_manifest.split_strategy,
        },
    ):
        tracker.log_params(
            {
                **sg_cfg.to_dict(),
                **cfg["training"],
                "dataset_version": bundle.metadata.version,
                "split_strategy": split_manifest.split_strategy,
                "seed": seed,
            }
        )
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
                loss_gap = F.binary_cross_entropy_with_logits(
                    out["gap_logits"], tr_t["gap_y"][batch_idx].to(device)
                )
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
                    val_t["c_sk"].to(device),
                    val_t["j_req"].to(device),
                    val_t["j_pref"].to(device),
                    val_t["exp"].to(device),
                )
                val_m = evaluate_multilabel_predictions(
                    val_t["gap_y"].numpy(), val_out["gap_probs"].cpu().numpy()
                )
            history.append(
                {
                    "epoch": epoch + 1,
                    "train_loss": round(total_loss / max(1, steps), 4),
                    **{f"val_{k}": v for k, v in val_m.items() if isinstance(v, (int, float))},
                }
            )
            tracker.log_metrics(
                {
                    "train_loss": total_loss / max(1, steps),
                    **{f"val_{k}": v for k, v in val_m.items() if isinstance(v, (int, float))},
                },
                step=epoch + 1,
            )
            if float(val_m["micro_f1"]) > best_f1:
                best_f1 = float(val_m["micro_f1"])
                best_epoch = epoch + 1
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if best_state is not None:
            model.load_state_dict(best_state)
        model.eval()
        with torch.inference_mode():
            te_out = model(
                te_t["c_sk"].to(device),
                te_t["j_req"].to(device),
                te_t["j_pref"].to(device),
                te_t["exp"].to(device),
            )
            te_m = evaluate_multilabel_predictions(
                te_t["gap_y"].numpy(),
                te_out["gap_probs"].cpu().numpy(),
                class_names=taxonomy.skill_vocab,
            )
            imp_mae = float(torch.mean(torch.abs(te_out["importance_scores"].cpu() - te_t["imp_y"])).item())
            tr_mae = float(torch.mean(torch.abs(te_out["transfer_scores"].cpu() - te_t["tr_y"])).item())

        per_skill_metrics = te_m.pop("per_class_metrics", {})
        duration = time.perf_counter() - t0
        metrics = {
            "split_strategy": split_manifest.split_strategy,
            "split_fingerprint_sha256": split_manifest.split_fingerprint_sha256,
            "data_origin": bundle.metadata.data_origin,
            "test": {**te_m, "importance_mae": round(imp_mae, 4), "transfer_mae": round(tr_mae, 4)},
            "per_skill_metrics_count": len(per_skill_metrics),
            "epochs_ran": len(history),
            "best_epoch": best_epoch,
            "target_semantics_note": (
                "Synthetic gap_target = (is_req | is_pref) & ~has_skill is a deterministic boolean "
                "function of inputs; transfer_target derives from static taxonomy graph edges."
            ),
        }
        tracker.log_metrics({f"test_{k}": v for k, v in te_m.items() if isinstance(v, (int, float))})

        with tempfile.TemporaryDirectory() as tmpdir:
            art_dir = Path(tmpdir)
            split_manifest.save(art_dir / "split_manifest.json")
            torch.save(
                {
                    "model_name": "skill_gap",
                    "version": version,
                    "training_run_id": training_run_id,
                    "model_config": sg_cfg.to_dict(),
                    "model_state_dict": model.state_dict(),
                    "skill_vocab": taxonomy.skill_vocab,
                    "split_strategy": split_manifest.split_strategy,
                    "split_manifest_sha256": split_manifest.split_fingerprint_sha256,
                },
                art_dir / "model.pt",
            )
            (art_dir / "training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
            (art_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
            (art_dir / "per_skill_metrics.json").write_text(
                json.dumps(per_skill_metrics, indent=2), encoding="utf-8"
            )
            t_manifest = _build_training_manifest(
                model_name="skill_gap",
                version=version,
                training_run_id=training_run_id,
                bundle=bundle,
                split_manifest=split_manifest,
                model_config=sg_cfg.to_dict(),
                optimizer_config={"optimizer": "AdamW", "lr": lr, "weight_decay": 1e-2},
                seed=seed,
                duration_seconds=duration,
                best_checkpoint_info={"best_epoch": best_epoch, "best_val_micro_f1": best_f1},
                mlflow_run_id=tracker.run_id,
                preprocessing_notes=[
                    "Taxonomy skill multi-hot encoding is static external knowledge (no val/test fitting).",
                    "At inference, set membership and transferability are constrained to explicit taxonomy edges.",
                ],
            )
            (art_dir / "training_manifest.json").write_text(json.dumps(t_manifest, indent=2), encoding="utf-8")
            tracker.log_artifacts(art_dir)

            registry = ModelRegistry(cfg.get("registry_dir", "./models_store"))
            gov = _default_governance_metadata(
                bundle=bundle,
                split_manifest=split_manifest,
                feature_contract_compatible=True,
                notes=["Synthetic-only benchmark; gap targets are deterministic functions of input multi-hot vectors."],
            )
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
                stage=cfg.get("stage", "experimental"),
                mlflow_run_id=tracker.run_id,
                allow_overwrite_non_prod=bool(cfg.get("allow_overwrite_non_prod", False)),
                training_run_id=training_run_id,
                split_strategy=split_manifest.split_strategy,
                split_manifest_sha256=split_manifest.split_fingerprint_sha256,
                leakage_checks_passed=True,
                governance=gov,
            )
            if cfg.get("promote_to_production", False):
                record = registry.promote_to_production("skill_gap", version)
            return record


# ---------------------------------------------------------------------------
# MODEL D: Multi-Label Career Path Recommender Trainer
# ---------------------------------------------------------------------------
def train_career_path_model(cfg: dict[str, Any]) -> RegisteredModelRecord:
    t0 = time.perf_counter()
    seed = int(cfg.get("seed", 42))
    set_deterministic_seed(seed)
    device = resolve_device(cfg["training"].get("device", "auto"))
    taxonomy = get_taxonomy()
    bundle, split_manifest = _ensure_dataset_with_split(cfg)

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
        sp["num"].append(
            [min(1.0, float(row["years_experience"]) / 20.0), min(1.0, len(hist) / 6.0)]
        )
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

    version = str(cfg.get("version", "v2"))
    training_run_id = f"career-path-{version}-{uuid.uuid4().hex[:8]}"
    tracker = MLflowTracker(
        experiment_name=cfg.get("mlflow", {}).get("experiment_name", "talent-career-path"),
        enabled=bool(cfg.get("mlflow", {}).get("enabled", True)),
    )
    best_map = -1.0
    best_epoch = 0
    best_state = None
    history: list[dict[str, Any]] = []

    with tracker.start_run(
        run_name=f"career-path-{version}",
        tags={
            "data_origin": bundle.metadata.data_origin,
            "split_strategy": split_manifest.split_strategy,
        },
    ):
        tracker.log_params(
            {
                **cp_cfg.to_dict(),
                **cfg["training"],
                "dataset_version": bundle.metadata.version,
                "split_strategy": split_manifest.split_strategy,
                "seed": seed,
            }
        )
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
                loss = F.binary_cross_entropy_with_logits(
                    out["logits"], tr_t["targets"][batch_idx].to(device)
                )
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
            history.append(
                {
                    "epoch": epoch + 1,
                    "train_loss": round(total_loss / max(1, steps), 4),
                    **{f"val_{k}": v for k, v in val_m.items() if isinstance(v, (int, float))},
                }
            )
            tracker.log_metrics(
                {
                    "train_loss": total_loss / max(1, steps),
                    **{f"val_{k}": v for k, v in val_m.items() if isinstance(v, (int, float))},
                },
                step=epoch + 1,
            )
            if float(val_m["mean_ap"]) > best_map:
                best_map = float(val_m["mean_ap"])
                best_epoch = epoch + 1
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
                te_t["targets"].numpy(),
                te_out["recommendation_scores"].cpu().numpy(),
                class_names=taxonomy.occupation_vocab,
                top_k_coverage_k=5,
            )

        per_role_metrics = te_m.pop("per_class_metrics", {})
        duration = time.perf_counter() - t0
        metrics = {
            "split_strategy": split_manifest.split_strategy,
            "split_fingerprint_sha256": split_manifest.split_fingerprint_sha256,
            "data_origin": bundle.metadata.data_origin,
            "test": te_m,
            "per_role_ap": {k: v["ap"] for k, v in per_role_metrics.items()},
            "epochs_ran": len(history),
            "best_epoch": best_epoch,
            "score_semantics": "career_path_recommendation_score_not_hiring_probability",
        }
        tracker.log_metrics({f"test_{k}": v for k, v in te_m.items() if isinstance(v, (int, float))})

        with tempfile.TemporaryDirectory() as tmpdir:
            art_dir = Path(tmpdir)
            split_manifest.save(art_dir / "split_manifest.json")
            torch.save(
                {
                    "model_name": "career_path",
                    "version": version,
                    "training_run_id": training_run_id,
                    "model_config": cp_cfg.to_dict(),
                    "model_state_dict": model.state_dict(),
                    "skill_vocab": taxonomy.skill_vocab,
                    "occupation_vocab": taxonomy.occupation_vocab,
                    "split_strategy": split_manifest.split_strategy,
                    "split_manifest_sha256": split_manifest.split_fingerprint_sha256,
                },
                art_dir / "model.pt",
            )
            (art_dir / "training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
            (art_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
            (art_dir / "per_role_metrics.json").write_text(
                json.dumps(per_role_metrics, indent=2), encoding="utf-8"
            )
            t_manifest = _build_training_manifest(
                model_name="career_path",
                version=version,
                training_run_id=training_run_id,
                bundle=bundle,
                split_manifest=split_manifest,
                model_config=cp_cfg.to_dict(),
                optimizer_config={"optimizer": "AdamW", "lr": lr, "weight_decay": 1e-2},
                seed=seed,
                duration_seconds=duration,
                best_checkpoint_info={"best_epoch": best_epoch, "best_val_mean_ap": best_map},
                mlflow_run_id=tracker.run_id,
                preprocessing_notes=[
                    "Candidate-disjoint career_transitions split aligned with split_manifest.json.",
                    "Synthetic target_roles derive deterministically from taxonomy next_roles + >=55% skill overlap.",
                ],
            )
            (art_dir / "training_manifest.json").write_text(json.dumps(t_manifest, indent=2), encoding="utf-8")
            tracker.log_artifacts(art_dir)

            registry = ModelRegistry(cfg.get("registry_dir", "./models_store"))
            gov = _default_governance_metadata(
                bundle=bundle,
                split_manifest=split_manifest,
                feature_contract_compatible=True,
                notes=["Synthetic career transitions only; recommendations are NOT hiring probabilities."],
            )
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
                stage=cfg.get("stage", "experimental"),
                mlflow_run_id=tracker.run_id,
                allow_overwrite_non_prod=bool(cfg.get("allow_overwrite_non_prod", False)),
                training_run_id=training_run_id,
                split_strategy=split_manifest.split_strategy,
                split_manifest_sha256=split_manifest.split_fingerprint_sha256,
                leakage_checks_passed=True,
                governance=gov,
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
