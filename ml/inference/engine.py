"""Dedicated PyTorch Inference Engine for Talent Intelligence Platform.

Features:
- Loads checksum-verified artifacts from ModelRegistry (supports explicit version selection)
- Model warm-up on load
- torch.inference_mode() + optional CUDA AMP
- Bounded TTL + LRU embedding cache
- Dynamic chunked micro-batching (configurable max_batch_size)
- Inference timeout guard and safe CPU/GPU memory management
- Prompt-injection-safe deterministic explanations grounded in model signals and ESCO/O*NET taxonomy
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ml.datasets.taxonomy import TalentTaxonomy, get_taxonomy
from ml.features.ranking_contract import (
    RANKING_FEATURE_CONTRACT_VERSION,
    extract_canonical_ranking_features,
    validate_ranking_feature_matrix,
)
from ml.models.career_path import CareerPathConfig, CareerPathRecommenderNet
from ml.models.matching import DualEncoderMatchingModel, MatchingModelConfig
from ml.models.ranking import RANKING_FEATURE_NAMES, CandidateRankerNet, RankingModelConfig
from ml.models.skill_gap import SkillGapConfig, SkillGapPredictorNet
from ml.preprocessing.skill_extractor import normalize_skill_list
from ml.preprocessing.text import format_candidate_text, format_job_text
from ml.preprocessing.tokenizer import TalentTokenizer
from ml.registry.store import ModelRegistry, RegisteredModelRecord
from ml.training.utils import (
    DEGREE_TO_IDX,
    build_candidate_struct_vector,
    build_job_struct_vector,
    resolve_device,
)


@dataclass
class CandidatePayload:
    candidate_id: str
    current_role: str
    skills: list[str]
    years_experience: float = 0.0
    education_level: str = "bachelors"
    summary: str = ""
    certifications: list[str] = field(default_factory=list)
    job_history: list[str] = field(default_factory=list)
    current_role_category: str = ""


@dataclass
class JobPayload:
    job_id: str
    title: str
    required_skills: list[str]
    preferred_skills: list[str] = field(default_factory=list)
    min_experience_years: float = 0.0
    education_requirement: str = "bachelors"
    description: str = ""
    responsibilities: str = ""
    role_category: str = ""


class BoundedTTLCache:
    """Thread-safe LRU + TTL cache for normalized candidate/job embeddings."""

    def __init__(self, max_items: int = 2048, ttl_seconds: int = 3600) -> None:
        self.max_items = max_items
        self.ttl_seconds = ttl_seconds
        self._lock = threading.Lock()
        self._store: OrderedDict[str, tuple[float, np.ndarray]] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> np.ndarray | None:
        now = time.monotonic()
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                self.misses += 1
                return None
            expires_at, value = entry
            if now > expires_at:
                del self._store[key]
                self.misses += 1
                return None
            self._store.move_to_end(key)
            self.hits += 1
            return value

    def put(self, key: str, value: np.ndarray) -> None:
        expires_at = time.monotonic() + self.ttl_seconds
        with self._lock:
            self._store[key] = (expires_at, value)
            self._store.move_to_end(key)
            while len(self._store) > self.max_items:
                self._store.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._store.clear()

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "size": len(self._store),
                "max_items": self.max_items,
                "hits": self.hits,
                "misses": self.misses,
            }


@dataclass
class _LoadedArtifact:
    record: RegisteredModelRecord
    model: torch.nn.Module
    tokenizer: TalentTokenizer | None = None
    extra: dict[str, Any] = field(default_factory=dict)


class InferenceEngine:
    """Production model serving engine managing all 4 PyTorch talent models."""

    def __init__(
        self,
        *,
        registry_dir: Path | str = "./models_store",
        device: str = "auto",
        max_batch_size: int = 32,
        timeout_seconds: float = 15.0,
        cache_max_items: int = 2048,
        cache_ttl_seconds: int = 3600,
        taxonomy: TalentTaxonomy | None = None,
    ) -> None:
        self.registry = ModelRegistry(registry_dir)
        self.device = resolve_device(device)
        self.use_amp = self.device.type == "cuda"
        self.max_batch_size = max(1, max_batch_size)
        self.timeout_seconds = timeout_seconds
        self.taxonomy = taxonomy or get_taxonomy()
        self.embedding_cache = BoundedTTLCache(max_items=cache_max_items, ttl_seconds=cache_ttl_seconds)

        self._lock = threading.RLock()
        self._loaded: dict[tuple[str, str], _LoadedArtifact] = {}
        self._load_errors: dict[str, str] = {}
        self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="tip-infer")
        self._thread_local = threading.local()

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False)
        self.embedding_cache.clear()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def load_all_available(self) -> dict[str, str]:
        """Attempt to load & warm up the active version of every registered model gracefully."""
        statuses: dict[str, str] = {}
        for name in ("matching", "ranking", "skill_gap", "career_path"):
            try:
                art = self._get_or_load(name, None)
                statuses[name] = f"loaded:{art.record.version}"
            except Exception as exc:
                self._load_errors[name] = str(exc)
                statuses[name] = f"unavailable:{exc}"
        return statuses

    def _get_or_load(self, model_name: str, version: str | None = None) -> _LoadedArtifact:
        record = self.registry.get_version(model_name, version)
        if record is None:
            raise RuntimeError(
                f"No registered model found for '{model_name}' (version={version or 'active'}). "
                "Train and register the model first using `python -m ml.training.train`."
            )
        key = (record.model_name, record.version)
        with self._lock:
            if key in self._loaded:
                return self._loaded[key]

            ckpt_path = self.registry.verify_artifact_integrity(record)
            payload = torch.load(ckpt_path, map_location=self.device, weights_only=False)
            cfg_dict = payload["model_config"]

            tokenizer: TalentTokenizer | None = None
            if model_name == "matching":
                m_cfg = MatchingModelConfig(**cfg_dict)
                model: torch.nn.Module = DualEncoderMatchingModel(m_cfg)
                tok_path = Path(record.artifact_dir) / "tokenizer.json"
                tokenizer = TalentTokenizer.load(
                    tok_path,
                    max_length=m_cfg.max_length,
                    expected_sha256=record.tokenizer_checksum_sha256,
                )
            elif model_name == "ranking":
                cfg_dict = {
                    **cfg_dict,
                    "hidden_dims": tuple(cfg_dict["hidden_dims"]),
                    "feature_names": tuple(cfg_dict.get("feature_names", RANKING_FEATURE_NAMES)),
                }
                model = CandidateRankerNet(RankingModelConfig(**cfg_dict))
            elif model_name == "skill_gap":
                model = SkillGapPredictorNet(SkillGapConfig(**cfg_dict))
            elif model_name == "career_path":
                model = CareerPathRecommenderNet(CareerPathConfig(**cfg_dict))
            else:
                raise RuntimeError(f"Unsupported model_name: {model_name}")

            model.load_state_dict(payload["model_state_dict"])
            model.to(self.device)
            model.eval()

            artifact = _LoadedArtifact(
                record=record,
                model=model,
                tokenizer=tokenizer,
                extra={
                    "reference_scores": payload.get("reference_scores", []),
                    "feature_contract_version": payload.get("feature_contract_version"),
                    "feature_contract_sha256": payload.get("feature_contract_sha256"),
                    "upstream_matching_version": payload.get("upstream_matching_version"),
                },
            )
            self._warmup(artifact)
            self._loaded[key] = artifact
            self._load_errors.pop(model_name, None)
            return artifact

    def _warmup(self, artifact: _LoadedArtifact) -> None:
        """Run a lightweight dummy forward pass to warm up PyTorch kernels."""
        with torch.inference_mode():
            name = artifact.record.model_name
            if name == "matching":
                m = artifact.model
                assert isinstance(m, DualEncoderMatchingModel)
                ids = torch.ones((1, 8), dtype=torch.long, device=self.device)
                mask = torch.ones((1, 8), dtype=torch.long, device=self.device)
                c_st = torch.zeros((1, m.config.candidate_struct_dim), dtype=torch.float32, device=self.device)
                j_st = torch.zeros((1, m.config.job_struct_dim), dtype=torch.float32, device=self.device)
                m(ids, mask, c_st, ids, mask, j_st)
            elif name == "ranking":
                m = artifact.model
                assert isinstance(m, CandidateRankerNet)
                m(torch.zeros((1, m.config.num_features), dtype=torch.float32, device=self.device))
            elif name == "skill_gap":
                m = artifact.model
                assert isinstance(m, SkillGapPredictorNet)
                ns = m.config.num_skills
                z = torch.zeros((1, ns), dtype=torch.float32, device=self.device)
                m(z, z, z, torch.zeros((1, 2), dtype=torch.float32, device=self.device))
            elif name == "career_path":
                m = artifact.model
                assert isinstance(m, CareerPathRecommenderNet)
                m(
                    torch.zeros((1, m.config.num_skills), dtype=torch.float32, device=self.device),
                    torch.zeros((1,), dtype=torch.long, device=self.device),
                    torch.zeros((1,), dtype=torch.long, device=self.device),
                    torch.zeros((1, 2), dtype=torch.float32, device=self.device),
                )

    def _run_with_timeout(self, fn: Any, *args: Any, **kwargs: Any) -> dict[str, Any]:
        # Guard against re-entrant submission onto the same bounded executor (STG-BUG-01):
        # if already running inside a worker thread of this engine, execute inline instead
        # of blocking the worker waiting on a nested future from an exhausted pool.
        if getattr(self._thread_local, "in_executor", False):
            res_inline: dict[str, Any] = fn(*args, **kwargs)
            return res_inline

        def _wrapped() -> dict[str, Any]:
            self._thread_local.in_executor = True
            try:
                out: dict[str, Any] = fn(*args, **kwargs)
                return out
            finally:
                self._thread_local.in_executor = False

        future = self._executor.submit(_wrapped)
        try:
            res: dict[str, Any] = future.result(timeout=self.timeout_seconds)
            return res
        except FuturesTimeoutError as exc:
            future.cancel()
            raise TimeoutError(f"Inference exceeded timeout of {self.timeout_seconds}s") from exc

    def _infer_role_category(self, title_or_role: str, skills: list[str]) -> str:
        key = title_or_role.strip().lower().replace(" ", "_")
        if key in self.taxonomy.occupations:
            return key
        norm_skills = {self.taxonomy.normalize_skill(s)[0] for s in skills}
        best_cat = self.taxonomy.occupation_vocab[0]
        best_score = -1.0
        for cat, occ in self.taxonomy.occupations.items():
            overlap = len(norm_skills & set(occ.core_skills)) / max(1, len(occ.core_skills))
            if occ.title.lower() in title_or_role.lower():
                overlap += 0.35
            if overlap > best_score:
                best_score = overlap
                best_cat = cat
        return best_cat

    def _cache_key(self, prefix: str, version: str, payload_obj: dict[str, Any]) -> str:
        digest = hashlib.sha256(json.dumps(payload_obj, sort_keys=True).encode("utf-8")).hexdigest()[:24]
        return f"{prefix}:{version}:{digest}"

    def _encode_candidates(
        self, candidates: list[CandidatePayload], artifact: _LoadedArtifact
    ) -> np.ndarray:
        model = artifact.model
        assert isinstance(model, DualEncoderMatchingModel)
        assert artifact.tokenizer is not None
        ver = artifact.record.version

        embeddings: list[np.ndarray | None] = [None] * len(candidates)
        missing_indices: list[int] = []
        missing_texts: list[str] = []
        missing_structs: list[list[float]] = []
        missing_keys: list[str] = []

        for idx, cand in enumerate(candidates):
            norm_skills = normalize_skill_list(cand.skills, self.taxonomy)
            key = self._cache_key(
                "cand",
                ver,
                {
                    "role": cand.current_role,
                    "skills": sorted(set(norm_skills)),
                    "years": round(cand.years_experience, 1),
                    "edu": cand.education_level,
                    "summary": cand.summary[:1000],
                    "certs": sorted(cand.certifications),
                },
            )
            cached = self.embedding_cache.get(key)
            if cached is not None:
                embeddings[idx] = cached
            else:
                missing_indices.append(idx)
                missing_keys.append(key)
                missing_texts.append(
                    format_candidate_text(
                        current_role=cand.current_role,
                        skills=norm_skills,
                        years_experience=cand.years_experience,
                        education=cand.education_level,
                        summary=cand.summary,
                        certifications=cand.certifications,
                        job_history=cand.job_history,
                    )
                )
                missing_structs.append(
                    build_candidate_struct_vector(
                        norm_skills,
                        cand.years_experience,
                        cand.education_level,
                        len(cand.certifications),
                        self.taxonomy,
                    )
                )

        if missing_indices:
            with torch.inference_mode(), torch.amp.autocast(device_type=self.device.type, enabled=self.use_amp):
                for start in range(0, len(missing_indices), self.max_batch_size):
                    end = start + self.max_batch_size
                    ids, mask = artifact.tokenizer.encode_batch(
                        missing_texts[start:end], max_length=model.config.max_length
                    )
                    emb_t, _ = model.encode_candidate(
                        torch.tensor(ids, dtype=torch.long, device=self.device),
                        torch.tensor(mask, dtype=torch.long, device=self.device),
                        torch.tensor(missing_structs[start:end], dtype=torch.float32, device=self.device),
                    )
                    emb_np = emb_t.float().cpu().numpy()
                    for local_i, global_idx in enumerate(missing_indices[start:end]):
                        vec = emb_np[local_i]
                        embeddings[global_idx] = vec
                        self.embedding_cache.put(missing_keys[start + local_i], vec)

        return np.vstack([e for e in embeddings if e is not None])

    def _encode_job(self, job: JobPayload, artifact: _LoadedArtifact) -> np.ndarray:
        model = artifact.model
        assert isinstance(model, DualEncoderMatchingModel)
        assert artifact.tokenizer is not None
        ver = artifact.record.version

        req_norm = normalize_skill_list(job.required_skills, self.taxonomy)
        req_norm_set = set(req_norm)
        pref_norm = [s for s in normalize_skill_list(job.preferred_skills, self.taxonomy) if s not in req_norm_set]
        key = self._cache_key(
            "job",
            ver,
            {
                "title": job.title,
                "req": sorted(set(req_norm)),
                "pref": sorted(set(pref_norm)),
                "min_exp": round(job.min_experience_years, 1),
                "edu": job.education_requirement,
                "desc": job.description[:1000],
            },
        )
        cached = self.embedding_cache.get(key)
        if cached is not None:
            return cached

        txt = format_job_text(
            title=job.title,
            required_skills=req_norm,
            preferred_skills=pref_norm,
            min_experience_years=job.min_experience_years,
            education_requirement=job.education_requirement,
            description=job.description,
            responsibilities=job.responsibilities,
        )
        struct = build_job_struct_vector(
            req_norm, pref_norm, job.min_experience_years, job.education_requirement, self.taxonomy
        )
        ids, mask = artifact.tokenizer.encode_batch([txt], max_length=model.config.max_length)
        with torch.inference_mode(), torch.amp.autocast(device_type=self.device.type, enabled=self.use_amp):
            emb_t, _ = model.encode_job(
                torch.tensor(ids, dtype=torch.long, device=self.device),
                torch.tensor(mask, dtype=torch.long, device=self.device),
                torch.tensor([struct], dtype=torch.float32, device=self.device),
            )
            vec: np.ndarray = emb_t.float().cpu().numpy()[0]
        self.embedding_cache.put(key, vec)
        return vec

    def _build_explanation(
        self,
        candidate: CandidatePayload,
        job: JobPayload,
        similarity: float,
        calibrated_conf: float,
    ) -> dict[str, Any]:
        c_set = set(normalize_skill_list(candidate.skills, self.taxonomy))
        req_set = set(normalize_skill_list(job.required_skills, self.taxonomy))
        pref_set = set(normalize_skill_list(job.preferred_skills, self.taxonomy)) - req_set

        matched_req = sorted(c_set & req_set)
        missing_req = sorted(req_set - c_set)
        matched_pref = sorted(c_set & pref_set)
        transferable: list[dict[str, Any]] = []
        for ms in missing_req:
            srcs = self.taxonomy.find_transferable_sources(c_set, ms)
            if srcs:
                transferable.append(
                    {
                        "missing_skill": ms,
                        "transferable_from": srcs[0][0],
                        "taxonomy_weight": round(float(srcs[0][1]), 2),
                    }
                )

        exp_delta = round(candidate.years_experience - job.min_experience_years, 1)
        summary_lines = [
            f"Matched {len(matched_req)}/{max(1, len(req_set))} required skills and {len(matched_pref)}/{len(pref_set)} preferred skills.",
            f"Experience delta vs minimum requirement: {exp_delta:+.1f} years.",
        ]
        if transferable:
            summary_lines.append(
                f"Detected {len(transferable)} taxonomy-backed transferable skill bridge(s)."
            )
        if missing_req:
            summary_lines.append(f"Primary missing required skills: {', '.join(missing_req[:5])}.")

        return {
            "summary": " ".join(summary_lines),
            "matched_required_skills": matched_req,
            "missing_required_skills": missing_req,
            "matched_preferred_skills": matched_pref,
            "transferable_skills": transferable,
            "experience_delta_years": exp_delta,
            "raw_cosine_similarity": round(float(similarity), 4),
            "calibrated_confidence": round(float(calibrated_conf), 4),
            "score_disclosure": (
                "calibrated_confidence is Platt-calibrated against the validation semantic-match split; "
                "it is not a guarantee or probability of hiring outcome."
            ),
        }

    def score_match(
        self,
        candidate: CandidatePayload,
        job: JobPayload,
        model_version: str | None = None,
    ) -> dict[str, Any]:
        results = self.batch_match([candidate], job, model_version=model_version)
        first: dict[str, Any] = results["results"][0]
        return first

    def _batch_match_sync(
        self,
        candidates: list[CandidatePayload],
        job: JobPayload,
        model_version: str | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        artifact = self._get_or_load("matching", model_version)
        model = artifact.model
        assert isinstance(model, DualEncoderMatchingModel)

        cand_embs = self._encode_candidates(candidates, artifact)
        job_emb = self._encode_job(job, artifact)
        sims = np.matmul(cand_embs, job_emb).astype(np.float32)

        # Stage 2: Cross-Attention Reranking when active on loaded model (F-12)
        cross_reranked = False
        if model.cross_attention is not None and artifact.tokenizer is not None:
            top_k = min(len(candidates), self.max_batch_size)
            top_indices = np.argsort(-sims)[:top_k].tolist()
            j_txt = format_job_text(
                title=job.title,
                required_skills=job.required_skills,
                preferred_skills=job.preferred_skills,
                min_experience_years=job.min_experience_years,
                education_requirement=job.education_requirement,
                description=job.description,
                responsibilities=job.responsibilities,
            )
            c_txts = [
                format_candidate_text(
                    current_role=candidates[i].current_role,
                    skills=candidates[i].skills,
                    years_experience=candidates[i].years_experience,
                    education=candidates[i].education_level,
                    summary=candidates[i].summary,
                    certifications=candidates[i].certifications,
                    job_history=candidates[i].job_history,
                )
                for i in top_indices
            ]
            max_len = model.config.max_length
            c_ids, c_mask = artifact.tokenizer.encode_batch(c_txts, max_length=max_len)
            j_ids, j_mask = artifact.tokenizer.encode_batch([j_txt] * len(top_indices), max_length=max_len)
            with torch.inference_mode():
                c_ids_t = torch.tensor(c_ids, dtype=torch.long, device=self.device)
                c_mask_t = torch.tensor(c_mask, dtype=torch.long, device=self.device)
                j_ids_t = torch.tensor(j_ids, dtype=torch.long, device=self.device)
                j_mask_t = torch.tensor(j_mask, dtype=torch.long, device=self.device)
                with torch.amp.autocast(device_type=self.device.type, enabled=self.use_amp):
                    _, c_tokens = model.text_encoder(c_ids_t, c_mask_t)
                    _, j_tokens = model.text_encoder(j_ids_t, j_mask_t)
                    cross_scores = model.cross_attention(c_tokens, c_mask_t, j_tokens, j_mask_t).cpu().numpy()
            for local_pos, cand_idx in enumerate(top_indices):
                sims[cand_idx] = float(0.7 * sims[cand_idx] + 0.3 * float(cross_scores[local_pos]))
            cross_reranked = True

        with torch.inference_mode():
            sim_t = torch.tensor(sims, dtype=torch.float32, device=self.device)
            cal_probs = model.calibration(sim_t).cpu().numpy()

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        per_item_ms = elapsed_ms / max(1, len(candidates))
        items: list[dict[str, Any]] = []
        for idx, cand in enumerate(candidates):
            sim_val = float(sims[idx])
            conf_val = float(np.clip(cal_probs[idx], 0.0, 1.0))
            items.append(
                {
                    "candidate_id": cand.candidate_id,
                    "job_id": job.job_id,
                    "model_version": artifact.record.version,
                    "data_origin": artifact.record.data_origin,
                    "similarity_score": round(sim_val, 4),
                    "calibrated_confidence": round(conf_val, 4),
                    "raw_similarity_score": sim_val,
                    "raw_calibrated_confidence": conf_val,
                    "cross_attention_reranked": cross_reranked,
                    "calibration_target": "binary_semantic_match_validation_split",
                    "explanation": self._build_explanation(cand, job, sim_val, conf_val),
                    "latency_ms": round(per_item_ms, 3),
                }
            )
        return {
            "model_version": artifact.record.version,
            "device": str(self.device),
            "cross_attention_reranked": cross_reranked,
            "total_latency_ms": round(elapsed_ms, 3),
            "results": items,
        }

    def batch_match(
        self,
        candidates: list[CandidatePayload],
        job: JobPayload,
        model_version: str | None = None,
    ) -> dict[str, Any]:
        if not candidates:
            return {"model_version": model_version or "none", "device": str(self.device), "results": []}

        return self._run_with_timeout(self._batch_match_sync, candidates, job, model_version)

    def rank_candidates(
        self,
        candidates: list[CandidatePayload],
        job: JobPayload,
        *,
        matching_version: str | None = None,
        ranking_version: str | None = None,
    ) -> dict[str, Any]:
        if not candidates:
            return {"model_version": ranking_version or "none", "ranked_candidates": []}

        def _execute() -> dict[str, Any]:
            t0 = time.perf_counter()
            rank_art = self._get_or_load("ranking", ranking_version)
            rank_model = rank_art.model
            assert isinstance(rank_model, CandidateRankerNet)

            effective_match_ver = matching_version or rank_art.extra.get("upstream_matching_version")
            # Call _batch_match_sync directly on this worker thread to prevent re-entrant executor deadlock (STG-BUG-01)
            match_out = self._batch_match_sync(candidates, job, model_version=effective_match_ver)
            match_by_cid = {r["candidate_id"]: r for r in match_out["results"]}

            job_cat = job.role_category or self._infer_role_category(
                job.title, job.required_skills + job.preferred_skills
            )

            feats_list: list[list[float]] = []
            for cand in candidates:
                m_res = match_by_cid[cand.candidate_id]
                cand_cat = cand.current_role_category or self._infer_role_category(
                    cand.current_role, cand.skills
                )
                feats_list.append(
                    extract_canonical_ranking_features(
                        candidate_skills=cand.skills,
                        candidate_years=cand.years_experience,
                        candidate_education=cand.education_level,
                        candidate_role_category=cand_cat,
                        job_required_skills=job.required_skills,
                        job_preferred_skills=job.preferred_skills,
                        job_min_years=job.min_experience_years,
                        job_education=job.education_requirement,
                        job_role_category=job_cat,
                        semantic_similarity=float(m_res.get("raw_similarity_score", m_res["similarity_score"])),
                        calibrated_confidence=float(
                            m_res.get("raw_calibrated_confidence", m_res["calibrated_confidence"])
                        ),
                        taxonomy=self.taxonomy,
                    )
                )

            feat_np = np.asarray(feats_list, dtype=np.float32)
            validate_ranking_feature_matrix(
                feat_np,
                expected_contract_version=rank_art.extra.get("feature_contract_version"),
                expected_schema_sha256=rank_art.extra.get("feature_contract_sha256"),
            )
            feat_t = torch.from_numpy(feat_np).to(self.device)
            with torch.inference_mode():
                scores = rank_model(feat_t).cpu().numpy()
            contribs = rank_model.feature_contributions(feat_t).cpu().numpy()

            order = np.argsort(-scores)
            ranked: list[dict[str, Any]] = []
            for pos, idx in enumerate(order, start=1):
                cand = candidates[int(idx)]
                m_res = match_by_cid[cand.candidate_id]
                contrib_map = {
                    fname: round(float(contribs[int(idx), f_i]), 4)
                    for f_i, fname in enumerate(rank_model.config.feature_names)
                }
                ranked.append(
                    {
                        "rank_position": pos,
                        "candidate_id": cand.candidate_id,
                        "ranking_score": round(float(scores[int(idx)]), 4),
                        "similarity_score": m_res["similarity_score"],
                        "calibrated_confidence": m_res["calibrated_confidence"],
                        "feature_contributions": contrib_map,
                        "explanation": m_res["explanation"],
                    }
                )

            return {
                "job_id": job.job_id,
                "model_version": rank_art.record.version,
                "matching_model_version": match_out["model_version"],
                "feature_contract_version": rank_art.extra.get("feature_contract_version")
                or RANKING_FEATURE_CONTRACT_VERSION,
                "ranking_mode": rank_model.config.ranking_mode,
                "device": str(self.device),
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                "ranked_candidates": ranked,
            }

        return self._run_with_timeout(_execute)

    def analyze_skill_gaps(
        self,
        candidate: CandidatePayload,
        job: JobPayload,
        model_version: str | None = None,
    ) -> dict[str, Any]:
        def _execute() -> dict[str, Any]:
            t0 = time.perf_counter()
            art = self._get_or_load("skill_gap", model_version)
            model = art.model
            assert isinstance(model, SkillGapPredictorNet)

            c_norm = normalize_skill_list(candidate.skills, self.taxonomy)
            req_norm = normalize_skill_list(job.required_skills, self.taxonomy)
            req_set = set(req_norm)
            pref_norm = [s for s in normalize_skill_list(job.preferred_skills, self.taxonomy) if s not in req_set]
            c_set = set(c_norm)
            pref_set = set(pref_norm)

            c_vec = torch.tensor([self.taxonomy.encode_skills_multihot(c_norm)], dtype=torch.float32, device=self.device)
            r_vec = torch.tensor([self.taxonomy.encode_skills_multihot(req_norm)], dtype=torch.float32, device=self.device)
            p_vec = torch.tensor([self.taxonomy.encode_skills_multihot(pref_norm)], dtype=torch.float32, device=self.device)
            exp_t = torch.tensor(
                [[min(1.0, candidate.years_experience / 20.0), min(1.0, job.min_experience_years / 20.0)]],
                dtype=torch.float32,
                device=self.device,
            )

            with torch.inference_mode():
                out = model(c_vec, r_vec, p_vec, exp_t)
                gap_probs = out["gap_probs"][0].cpu().numpy()
                imp_scores = out["importance_scores"][0].cpu().numpy()
                tr_scores = out["transfer_scores"][0].cpu().numpy()

            missing_required: list[dict[str, Any]] = []
            missing_preferred: list[dict[str, Any]] = []
            matched_skills: list[dict[str, Any]] = []

            for skill in sorted(req_set | pref_set):
                is_req = skill in req_set
                skill_entry = self.taxonomy.skills.get(skill)
                tax_id = skill_entry.id if skill_entry else None
                idx = self.taxonomy.skill_to_idx.get(skill)
                model_imp = float(imp_scores[idx]) if idx is not None else (0.95 if is_req else 0.55)
                model_gap_p = float(gap_probs[idx]) if idx is not None else 0.9
                model_tr = float(tr_scores[idx]) if idx is not None else 0.0

                if skill in c_set:
                    matched_skills.append(
                        {
                            "skill": skill,
                            "taxonomy_id": tax_id,
                            "requirement_type": "required" if is_req else "preferred",
                            "importance_score": round(model_imp, 4),
                        }
                    )
                else:
                    # Ground transferable skills STRICTLY in taxonomy graph edges
                    sources = self.taxonomy.find_transferable_sources(c_set, skill)
                    transfer_links = [
                        {
                            "candidate_skill": src,
                            "taxonomy_transfer_weight": round(float(w), 3),
                        }
                        for src, w in sources
                    ]
                    item = {
                        "skill": skill,
                        "taxonomy_id": tax_id,
                        "requirement_type": "required" if is_req else "preferred",
                        "gap_probability": round(model_gap_p, 4),
                        "importance_score": round(model_imp, 4),
                        "predicted_transfer_readiness": round(model_tr if transfer_links else 0.0, 4),
                        "transferable_sources": transfer_links,
                    }
                    if is_req:
                        missing_required.append(item)
                    else:
                        missing_preferred.append(item)

            missing_required.sort(key=lambda x: x["importance_score"], reverse=True)
            missing_preferred.sort(key=lambda x: x["importance_score"], reverse=True)
            coverage = len(c_set & req_set) / max(1, len(req_set))

            return {
                "candidate_id": candidate.candidate_id,
                "job_id": job.job_id,
                "model_version": art.record.version,
                "required_skill_coverage": round(float(coverage), 4),
                "matched_skills": matched_skills,
                "missing_required_skills": missing_required,
                "missing_preferred_skills": missing_preferred,
                "taxonomy_source": self.taxonomy.metadata.get("name", "ESCO/O*NET aligned"),
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            }

        return self._run_with_timeout(_execute)

    def recommend_career_paths(
        self,
        candidate: CandidatePayload,
        *,
        top_k: int = 5,
        model_version: str | None = None,
    ) -> dict[str, Any]:
        def _execute() -> dict[str, Any]:
            t0 = time.perf_counter()
            art = self._get_or_load("career_path", model_version)
            model = art.model
            assert isinstance(model, CareerPathRecommenderNet)

            c_norm = normalize_skill_list(candidate.skills, self.taxonomy)
            c_set = set(c_norm)
            current_cat = candidate.current_role_category or self._infer_role_category(
                candidate.current_role, c_norm
            )
            role_idx = self.taxonomy.occupation_to_idx.get(
                current_cat, len(self.taxonomy.occupation_vocab)
            )
            edu_idx = DEGREE_TO_IDX.get(candidate.education_level.lower(), 2)

            sk_t = torch.tensor([self.taxonomy.encode_skills_multihot(c_norm)], dtype=torch.float32, device=self.device)
            r_t = torch.tensor([role_idx], dtype=torch.long, device=self.device)
            e_t = torch.tensor([edu_idx], dtype=torch.long, device=self.device)
            num_t = torch.tensor(
                [[min(1.0, candidate.years_experience / 20.0), min(1.0, len(candidate.job_history) / 6.0)]],
                dtype=torch.float32,
                device=self.device,
            )

            with torch.inference_mode():
                out = model(sk_t, r_t, e_t, num_t)
                scores = out["recommendation_scores"][0].cpu().numpy()

            order = np.argsort(-scores)
            recs: list[dict[str, Any]] = []
            for idx in order:
                cat = self.taxonomy.occupation_vocab[int(idx)]
                if cat == current_cat and len(recs) < top_k:
                    continue
                occ = self.taxonomy.occupations[cat]
                req_transitions = sorted(set(occ.core_skills) - c_set)
                matched_core = sorted(set(occ.core_skills) & c_set)
                recs.append(
                    {
                        "role_category": cat,
                        "role_title": occ.title,
                        "onet_code": occ.id,
                        "recommendation_score": round(float(scores[int(idx)]), 4),
                        "is_hiring_probability": False,
                        "current_skill_alignment": round(
                            len(matched_core) / max(1, len(occ.core_skills)), 4
                        ),
                        "required_skill_transitions": req_transitions,
                        "matched_core_skills": matched_core,
                    }
                )
                if len(recs) >= top_k:
                    break

            return {
                "candidate_id": candidate.candidate_id,
                "current_role_category": current_cat,
                "model_version": art.record.version,
                "recommendations": recs,
                "disclaimer": (
                    "Recommendation scores quantify skill and trajectory affinity based on occupational taxonomy "
                    "transitions. They do NOT represent the probability of being hired or future employment outcomes."
                ),
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            }

        return self._run_with_timeout(_execute)

    def health(self) -> dict[str, Any]:
        gpu_mem = int(torch.cuda.memory_allocated()) if torch.cuda.is_available() else 0
        loaded_summary = {
            f"{m}:{v}": {
                "stage": art.record.stage,
                "data_origin": art.record.data_origin,
                "dataset_version": art.record.dataset_version,
            }
            for (m, v), art in self._loaded.items()
        }
        return {
            "status": "healthy" if self._loaded else "degraded",
            "ready": any(m == "matching" for (m, _) in self._loaded),
            "device": str(self.device),
            "cuda_available": torch.cuda.is_available(),
            "gpu_memory_allocated_bytes": gpu_mem,
            "loaded_models": loaded_summary,
            "load_errors": self._load_errors,
            "embedding_cache": self.embedding_cache.stats(),
        }
