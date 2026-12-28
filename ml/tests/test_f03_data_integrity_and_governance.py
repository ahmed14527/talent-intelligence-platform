"""Comprehensive F-03 Regression Suite:
- Strict dataset splitting (candidate_disjoint, job_disjoint, strict_cold_start, temporal)
- Automated fail-closed leakage gates
- Train-only TalentTokenizer fitting, UNK handling, provenance & checksum integrity
- Train-only feature scaling provenance & leakage blocking
- Fail-closed ModelRegistry production promotion governance & manifest/index synchronization
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml.datasets.pipeline import clean_and_deduplicate
from ml.datasets.splits import (
    DataLeakageError,
    apply_split_strategy,
    assert_no_candidate_overlap,
    assert_no_duplicate_samples,
    assert_no_job_overlap,
    assert_no_pair_overlap,
    assert_split_integrity,
    assert_valid_ranking_groups,
)
from ml.datasets.synthetic import SyntheticTalentAdapter
from ml.inference.engine import InferenceEngine
from ml.preprocessing.scalers import TrainOnlyFeatureScaler
from ml.preprocessing.tokenizer import UNK_TOKEN_ID, TalentTokenizer
from ml.registry.evidence import build_evidence
from ml.registry.store import ModelRegistry, RegistryError
from ml.training.export import export_model_bundle
from ml.training.train import train_matching_model


# ---------------------------------------------------------------------------
# 1. Dataset Splitting & Automated Leakage Gates
# ---------------------------------------------------------------------------
def test_candidate_disjoint_job_disjoint_and_strict_cold_start_splits() -> None:
    raw = clean_and_deduplicate(
        SyntheticTalentAdapter(num_candidates=80, num_jobs=30, candidates_per_job=12, seed=21).load()
    )

    # A. Candidate-Disjoint: 0 candidate overlap across pairs & transitions, reproducible
    b_cand1, m_cand1 = apply_split_strategy(raw, split_strategy="candidate_disjoint", seed=21)
    b_cand2, m_cand2 = apply_split_strategy(raw, split_strategy="candidate_disjoint", seed=21)
    assert m_cand1.split_fingerprint_sha256 == m_cand2.split_fingerprint_sha256
    assert m_cand1.overlap_report["candidate_train_val"] == 0
    assert m_cand1.overlap_report["candidate_train_test"] == 0
    assert m_cand1.overlap_report["candidate_val_test"] == 0
    assert m_cand1.overlap_report["pair_train_test"] == 0
    assert m_cand1.temporal_validation_status == "NOT_AVAILABLE_SYNTHETIC_NO_TIMESTAMPS"
    assert_split_integrity(b_cand1, "candidate_disjoint")

    # B. Job-Disjoint: 0 job overlap across pairs
    b_job, m_job = apply_split_strategy(raw, split_strategy="job_disjoint", seed=21)
    assert m_job.overlap_report["job_train_val"] == 0
    assert m_job.overlap_report["job_train_test"] == 0
    assert m_job.overlap_report["job_val_test"] == 0
    assert_split_integrity(b_job, "job_disjoint")

    # C. Strict Cold-Start: 0 candidate overlap AND 0 job overlap AND 0 pair overlap
    b_cold, m_cold = apply_split_strategy(
        raw, split_strategy="strict_cold_start", seed=21, ratios=(0.65, 0.175, 0.175)
    )
    assert m_cold.overlap_report["candidate_train_val"] == 0
    assert m_cold.overlap_report["candidate_train_test"] == 0
    assert m_cold.overlap_report["candidate_val_test"] == 0
    assert m_cold.overlap_report["job_train_val"] == 0
    assert m_cold.overlap_report["job_train_test"] == 0
    assert m_cold.overlap_report["job_val_test"] == 0
    assert m_cold.discarded_cross_block_pairs > 0
    assert_split_integrity(b_cold, "strict_cold_start")


def test_leakage_gates_fail_closed_on_all_violations() -> None:
    raw = clean_and_deduplicate(
        SyntheticTalentAdapter(num_candidates=50, num_jobs=18, candidates_per_job=8, seed=13).load()
    )
    b_cand, _ = apply_split_strategy(raw, split_strategy="candidate_disjoint", seed=13)

    # 1. Candidate overlap triggers DataLeakageError
    leaked_c = b_cand.pairs.copy()
    first_cid = leaked_c.loc[leaked_c["split"] == "train", "candidate_id"].iloc[0]
    first_idx = leaked_c.index[leaked_c["candidate_id"] == first_cid].tolist()
    leaked_c.loc[first_idx[-1], "split"] = "test"
    with pytest.raises(DataLeakageError, match="Candidate ID leakage"):
        assert_no_candidate_overlap(leaked_c)

    # 2. Job overlap triggers DataLeakageError
    b_job, _ = apply_split_strategy(raw, split_strategy="job_disjoint", seed=13)
    leaked_j = b_job.pairs.copy()
    first_jid = leaked_j.loc[leaked_j["split"] == "train", "job_id"].iloc[0]
    j_idxs = leaked_j.index[leaked_j["job_id"] == first_jid].tolist()
    leaked_j.loc[j_idxs[-1], "split"] = "test"
    with pytest.raises(DataLeakageError, match="Job ID leakage"):
        assert_no_job_overlap(leaked_j)

    # 3. Duplicate pair triggers DataLeakageError
    dup_pairs = pd.concat([b_cand.pairs, b_cand.pairs.iloc[[0]]], ignore_index=True)
    with pytest.raises(DataLeakageError, match="Duplicate records"):
        assert_no_duplicate_samples(b_cand.candidates, b_cand.jobs, dup_pairs, b_cand.career_transitions)

    # 4. Pair overlap across splits triggers DataLeakageError
    cross_pair = b_cand.pairs.iloc[[0]].copy()
    cross_pair["split"] = "test" if cross_pair["split"].iloc[0] != "test" else "train"
    pair_ov = pd.concat([b_cand.pairs, cross_pair], ignore_index=True)
    with pytest.raises(DataLeakageError, match="Pair overlap"):
        assert_no_pair_overlap(pair_ov)

    # 5. Temporal split without timestamps fails closed (no fabricated timestamps)
    with pytest.raises(DataLeakageError, match="Temporal split unavailable"):
        apply_split_strategy(raw, split_strategy="temporal", seed=13)

    # 6. Temporal split WITH real timestamps enforces chronological monotonicity
    ts_bundle = clean_and_deduplicate(raw)
    ts_bundle.pairs = ts_bundle.pairs.copy()
    ts_bundle.pairs["created_at"] = pd.date_range("2025-01-01", periods=len(ts_bundle.pairs), freq="h")
    b_temp, m_temp = apply_split_strategy(ts_bundle, split_strategy="temporal", seed=13)
    assert m_temp.temporal_validation_status == "VERIFIED_CHRONOLOGICAL:created_at"
    assert_split_integrity(b_temp, "temporal")

    # 7. Ranking query audit reports evaluable & excluded groups transparently
    audit = assert_valid_ranking_groups(b_cand.pairs)
    assert audit["test"]["total_job_groups"] > 0
    assert "evaluable_job_groups" in audit["test"]


# ---------------------------------------------------------------------------
# 2. Train-Only Tokenizer & Preprocessing Leakage Tests
# ---------------------------------------------------------------------------
def test_tokenizer_train_only_isolation_unk_handling_and_checksum(tmp_path: Path) -> None:
    train_texts = [
        "senior python pytorch backend engineer building microservices",
        "machine learning researcher specializing in nlp transformers",
    ]
    val_only_token = "xylophoniumquantumvalonly"
    test_only_token = "zyzzxplughunseentestonly"

    # Reject fitting on non-train splits
    with pytest.raises(ValueError, match="Tokenizer leakage blocked"):
        TalentTokenizer.train_from_texts(train_texts, corpus_split="all")
    with pytest.raises(ValueError, match="Tokenizer leakage blocked"):
        TalentTokenizer.train_from_texts(train_texts, corpus_split="test")

    tok = TalentTokenizer.train_from_texts(
        train_texts,
        vocab_size=256,
        min_frequency=1,
        max_length=32,
        corpus_split="train_only",
        training_dataset_version="unit-ds-v1",
        training_split_fingerprint="fp-123",
        seed=42,
    )
    vocab = tok.get_vocab()
    assert val_only_token not in vocab
    assert test_only_token not in vocab

    # Unseen characters / words outside train alphabet must map to [UNK] (ID 1)
    unk_res = tok.encode_with_unk_stats(["§§§ ☃☃☃"])
    assert unk_res["unk_tokens"] >= 1
    assert UNK_TOKEN_ID in unk_res["input_ids"][0]

    # Save & reload reproduces exact token IDs and provenance
    tok_path = tmp_path / "tokenizer.json"
    sha = tok.save(tok_path)
    reloaded = TalentTokenizer.load(tok_path, max_length=32, expected_sha256=sha)
    assert reloaded.provenance is not None
    assert reloaded.provenance.fitting_corpus_split == "train_only"
    assert reloaded.provenance.artifact_checksum_sha256 == sha

    ids1, mask1 = tok.encode_batch(train_texts)
    ids2, mask2 = reloaded.encode_batch(train_texts)
    assert ids1 == ids2
    assert mask1 == mask2

    # Tampering with tokenizer.json fails checksum check on load
    tok_path.write_text(tok_path.read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(ValueError, match="checksum mismatch"):
        TalentTokenizer.load(tok_path, max_length=32, expected_sha256=sha)


def test_train_only_scaler_blocks_non_train_fit_and_roundtrips(tmp_path: Path) -> None:
    x_tr = np.array([[1.0, 10.0], [3.0, 20.0], [5.0, 30.0]], dtype=np.float32)
    x_te = np.array([[2.0, 15.0], [4.0, 25.0]], dtype=np.float32)

    scaler = TrainOnlyFeatureScaler(feature_names=["years", "skills"])
    with pytest.raises(ValueError, match="Preprocessing leakage blocked"):
        scaler.fit(x_te, split_name="test")

    scaler.fit(x_tr, split_name="train", training_split_fingerprint="fp-train", dataset_version="ds-1")
    out1 = scaler.transform(x_te)

    path = tmp_path / "scaler.json"
    prov = scaler.save(path)
    assert prov.fitted_on_split == "train_only"
    loaded = TrainOnlyFeatureScaler.load(path, expected_checksum=prov.artifact_checksum_sha256)
    out2 = loaded.transform(x_te)
    np.testing.assert_allclose(out1, out2)


# ---------------------------------------------------------------------------
# 3. Fail-Closed Model Registry Governance & Inference Tokenizer Integrity
# ---------------------------------------------------------------------------
def _make_dummy_artifact(src_dir: Path, payload: bytes = b"dummy-weights") -> None:
    src_dir.mkdir(parents=True, exist_ok=True)
    (src_dir / "model.pt").write_bytes(payload)


def _evidence(src_dir: Path, dataset_version: str) -> dict:
    """Write the three reviewed documents next to the checkpoint and describe them."""
    checksum = hashlib.sha256((src_dir / "model.pt").read_bytes()).hexdigest()
    documents = {
        "evaluation_report": {"artifact_checksum_sha256": checksum},
        "fairness_report": {"artifact_checksum_sha256": checksum},
        "dataset_card": {"dataset_version": dataset_version},
    }
    (src_dir / "evidence").mkdir(exist_ok=True)
    for kind, body in documents.items():
        (src_dir / "evidence" / f"{kind}.json").write_text(json.dumps(body), encoding="utf-8")
    return build_evidence(src_dir, {k: f"evidence/{k}.json" for k in documents})


def _valid_real_governance() -> dict:
    return {
        "real_data_verified": True,
        "leakage_verified": True,
        "evaluation_verified": True,
        "feature_contract_compatible": True,
        "fairness_reviewed": True,
        "documentation_complete": True,
    }


def test_registry_fail_closed_production_governance_all_cases(tmp_path: Path) -> None:
    reg = ModelRegistry(tmp_path / "models_store")
    src = tmp_path / "src_art"
    _make_dummy_artifact(src)

    # 1. Synthetic-only model CANNOT be registered directly as production OR promoted
    with pytest.raises(RegistryError, match="synthetic-only"):
        reg.register_model(
            model_name="matching",
            version="v_syn_direct",
            source_artifact_dir=src,
            checkpoint_filename="model.pt",
            dataset_version="syn-1",
            data_origin="synthetic",
            git_revision="abc123",
            seed=42,
            config={},
            metrics={"test": {"roc_auc": 0.9}},
            stage="production",
            split_strategy="candidate_disjoint",
            split_manifest_sha256="a" * 64,
            leakage_checks_passed=True,
            governance=_valid_real_governance(),
            approver_id="admin-1",
        )

    syn_rec = reg.register_model(
        model_name="matching",
        version="v_syn",
        source_artifact_dir=src,
        checkpoint_filename="model.pt",
        dataset_version="syn-1",
        data_origin="synthetic",
        git_revision="abc123",
        seed=42,
        config={},
        metrics={"test": {"roc_auc": 0.9}},
        stage="experimental",
        split_strategy="candidate_disjoint",
        split_manifest_sha256="a" * 64,
        leakage_checks_passed=True,
        governance={"real_data_verified": False},
    )
    with pytest.raises(RegistryError, match="synthetic-only"):
        reg.promote_to_production("matching", "v_syn", approver_id="admin-1")

    # CLI export --promote enforces exact same gate
    with pytest.raises(RegistryError, match="synthetic-only"):
        export_model_bundle(
            model_name="matching",
            model_version="v_syn",
            registry_dir=str(reg.root_dir),
            output_dir=str(tmp_path / "exports"),
            promote=True,
        )

    # 2. Unknown / missing data_origin fails closed
    reg.register_model(
        model_name="matching",
        version="v_unknown",
        source_artifact_dir=src,
        checkpoint_filename="model.pt",
        dataset_version="u-1",
        data_origin="unverified_scrape",
        git_revision="abc123",
        seed=42,
        config={},
        metrics={"test": {"roc_auc": 0.8}},
        stage="staging",
        split_strategy="candidate_disjoint",
        split_manifest_sha256="a" * 64,
        leakage_checks_passed=True,
        governance=_valid_real_governance(),
    )
    with pytest.raises(RegistryError, match="untrusted or unknown data_origin"):
        reg.promote_to_production("matching", "v_unknown", approver_id="admin-1")

    # 3. Missing provenance / leaked split fails closed
    reg.register_model(
        model_name="matching",
        version="v_leaked",
        source_artifact_dir=src,
        checkpoint_filename="model.pt",
        dataset_version="real-1",
        data_origin="consented_real_world",
        git_revision="abc123",
        seed=42,
        config={},
        metrics={"test": {"roc_auc": 0.85}},
        stage="staging",
        split_strategy="candidate_disjoint",
        split_manifest_sha256="a" * 64,
        leakage_checks_passed=False,
        governance={**_valid_real_governance(), "leakage_verified": False},
    )
    with pytest.raises(RegistryError, match="leakage"):
        reg.promote_to_production("matching", "v_leaked", approver_id="admin-1")

    # 4. Missing approver_id fails closed
    reg.register_model(
        model_name="matching",
        version="v_valid",
        source_artifact_dir=src,
        checkpoint_filename="model.pt",
        dataset_version="real-2",
        data_origin="consented_real_world",
        git_revision="abc123",
        seed=42,
        config={},
        metrics={"test": {"roc_auc": 0.88}},
        stage="staging",
        split_strategy="candidate_disjoint",
        split_manifest_sha256="b" * 64,
        leakage_checks_passed=True,
        governance={**_valid_real_governance(), "evidence": _evidence(src, "real-2")},
    )
    with pytest.raises(RegistryError, match="approver_id"):
        reg.promote_to_production("matching", "v_valid")

    # 5. Mismatched manifest.json vs registry_index.json blocks promotion
    manifest_p = Path(reg.get_version("matching", "v_valid").artifact_dir) / "manifest.json"  # type: ignore[union-attr]
    orig_manifest = manifest_p.read_text(encoding="utf-8")
    tampered_m = json.loads(orig_manifest)
    tampered_m["stage"] = "experimental"
    manifest_p.write_text(json.dumps(tampered_m, indent=2), encoding="utf-8")
    with pytest.raises(RegistryError, match="inconsistency"):
        reg.promote_to_production("matching", "v_valid", approver_id="admin-1")
    manifest_p.write_text(orig_manifest, encoding="utf-8")

    # 6. Legitimate promotion succeeds AND keeps manifest.json & registry_index.json synchronized
    promoted = reg.promote_to_production("matching", "v_valid", approver_id="platform-admin-1")
    assert promoted.stage == "production"
    on_disk_manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    assert on_disk_manifest["stage"] == "production"

    # 7. Historical/production immutability: overwriting v_valid raises RegistryError
    with pytest.raises(RegistryError, match="Refusing to overwrite production"):
        reg.register_model(
            model_name="matching",
            version="v_valid",
            source_artifact_dir=src,
            checkpoint_filename="model.pt",
            dataset_version="real-2",
            data_origin="consented_real_world",
            git_revision="abc123",
            seed=42,
            config={},
            metrics={"test": {"roc_auc": 0.88}},
            stage="staging",
            allow_overwrite_non_prod=True,
        )

    # 8. Corrupted checkpoint fails integrity verification
    ckpt_p = Path(syn_rec.artifact_dir) / "model.pt"
    ckpt_p.write_bytes(b"corrupted")
    with pytest.raises(RegistryError, match="Checksum mismatch"):
        reg.verify_artifact_integrity(syn_rec)


def test_training_writes_train_only_tokenizer_and_inference_verifies_checksum(tmp_path: Path) -> None:
    reg_dir = tmp_path / "models_store"
    data_dir = tmp_path / "data"
    cfg = {
        "model_type": "matching",
        "version": "v2",
        "stage": "experimental",
        "promote_to_production": False,
        "seed": 31,
        "registry_dir": str(reg_dir),
        "data": {
            "processed_dir": str(data_dir),
            "split_strategy": "candidate_disjoint",
            "seed": 31,
            "num_candidates": 60,
            "num_jobs": 20,
            "candidates_per_job": 8,
        },
        "model": {
            "vocab_size": 256,
            "max_length": 48,
            "d_model": 32,
            "nhead": 4,
            "num_layers": 1,
            "dim_feedforward": 64,
            "embedding_dim": 32,
        },
        "training": {"device": "cpu", "amp": False, "epochs": 2, "batch_size": 16, "learning_rate": 2e-3},
        "mlflow": {"enabled": False},
    }
    rec = train_matching_model(cfg)
    art_dir = Path(rec.artifact_dir)

    # Verify split manifest, tokenizer provenance, and training manifest all persisted & consistent
    split_m = json.loads((art_dir / "split_manifest.json").read_text(encoding="utf-8"))
    tok_prov = json.loads((art_dir / "tokenizer_provenance.json").read_text(encoding="utf-8"))
    train_m = json.loads((art_dir / "training_manifest.json").read_text(encoding="utf-8"))
    assert split_m["overlap_report"]["candidate_train_test"] == 0
    assert split_m["overlap_report"]["candidate_train_val"] == 0
    assert tok_prov["fitting_corpus_split"] == "train_only"
    assert tok_prov["artifact_checksum_sha256"] == rec.tokenizer_checksum_sha256
    assert train_m["split_manifest_sha256"] == rec.split_manifest_sha256

    # InferenceEngine loads matching:v2 cleanly with checksum verification
    eng = InferenceEngine(registry_dir=reg_dir, device="cpu", max_batch_size=4)
    st = eng.load_all_available()
    assert st["matching"] == "loaded:v2"
    eng.shutdown()

    # Tampering with tokenizer.json blocks InferenceEngine loading
    shutil.copy(art_dir / "tokenizer.json", tmp_path / "tok_backup.json")
    (art_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    eng2 = InferenceEngine(registry_dir=reg_dir, device="cpu", max_batch_size=4)
    st2 = eng2.load_all_available()
    assert st2["matching"].startswith("unavailable:")
    eng2.shutdown()
