"""Subword WordPiece tokenizer wrapper powered by Hugging Face `tokenizers`.

Trains a deterministic domain-specific subword tokenizer strictly on the TRAINING split,
persists versioned provenance metadata and SHA-256 checksums, and reloads with integrity
verification so online inference always matches its checkpoint's exact vocabulary.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

SPECIAL_TOKENS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]"]
PAD_TOKEN_ID = 0
UNK_TOKEN_ID = 1
CLS_TOKEN_ID = 2
SEP_TOKEN_ID = 3
TOKENIZER_FORMAT_VERSION = "2.0"


@dataclass(frozen=True)
class TokenizerProvenance:
    """Immutable provenance metadata recording exactly what corpus trained a tokenizer."""

    tokenizer_version: str
    vocab_size: int
    max_length: int
    min_frequency: int
    special_tokens: list[str]
    fitting_corpus_split: str
    fitting_document_count: int
    training_dataset_version: str
    training_dataset_fingerprint: str
    training_split_fingerprint: str
    seed: int | None
    config_hash: str
    artifact_checksum_sha256: str
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_tokenizer_sha256(path: Path | str) -> str:
    hasher = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


class TalentTokenizer:
    """Portable subword tokenizer for Candidate & Job Transformer encoders."""

    def __init__(
        self,
        tokenizer: Tokenizer,
        max_length: int = 128,
        *,
        provenance: TokenizerProvenance | None = None,
    ) -> None:
        self._tok = tokenizer
        self.max_length = max_length
        self.provenance = provenance
        self._tok.enable_truncation(max_length=max_length)
        self._tok.enable_padding(pad_id=PAD_TOKEN_ID, pad_token="[PAD]")

    @classmethod
    def train_from_texts(
        cls,
        texts: Iterable[str],
        *,
        vocab_size: int = 2048,
        min_frequency: int = 1,
        max_length: int = 128,
        corpus_split: str = "train_only",
        training_dataset_version: str = "unspecified",
        training_dataset_fingerprint: str = "",
        training_split_fingerprint: str = "",
        seed: int | None = None,
        config_hash: str = "",
    ) -> TalentTokenizer:
        """Fit a WordPiece tokenizer strictly on training texts (blocks val/test leakage)."""
        if corpus_split != "train_only":
            raise ValueError(
                f"Tokenizer leakage blocked: fitting is only permitted with corpus_split='train_only', "
                f"got '{corpus_split}'."
            )

        text_list = [str(t) for t in texts]
        if not text_list:
            raise ValueError("Cannot fit TalentTokenizer on an empty training corpus.")

        tokenizer = Tokenizer(models.WordPiece(unk_token="[UNK]"))
        tokenizer.normalizer = normalizers.Sequence(
            [normalizers.NFD(), normalizers.Lowercase(), normalizers.StripAccents()]
        )
        tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
        tokenizer.decoder = decoders.WordPiece(prefix="##")

        trainer = trainers.WordPieceTrainer(
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=SPECIAL_TOKENS,
        )
        tokenizer.train_from_iterator(text_list, trainer=trainer)

        # Ensure deterministic special token IDs
        vocab = tokenizer.get_vocab()
        for expected_id, tok_str in enumerate(SPECIAL_TOKENS):
            if vocab.get(tok_str) != expected_id:
                raise RuntimeError(
                    f"Special token '{tok_str}' mapped to {vocab.get(tok_str)} instead of {expected_id}."
                )

        # Compute deterministic config hash over tokenizer hyperparameters
        if not config_hash:
            cfg_blob = json.dumps(
                {
                    "tokenizer_version": TOKENIZER_FORMAT_VERSION,
                    "vocab_size": vocab_size,
                    "min_frequency": min_frequency,
                    "max_length": max_length,
                    "special_tokens": SPECIAL_TOKENS,
                },
                sort_keys=True,
            ).encode("utf-8")
            config_hash = hashlib.sha256(cfg_blob).hexdigest()[:16]

        provenance = TokenizerProvenance(
            tokenizer_version=TOKENIZER_FORMAT_VERSION,
            vocab_size=tokenizer.get_vocab_size(),
            max_length=max_length,
            min_frequency=min_frequency,
            special_tokens=list(SPECIAL_TOKENS),
            fitting_corpus_split="train_only",
            fitting_document_count=len(text_list),
            training_dataset_version=training_dataset_version,
            training_dataset_fingerprint=training_dataset_fingerprint,
            training_split_fingerprint=training_split_fingerprint,
            seed=seed,
            config_hash=config_hash,
            artifact_checksum_sha256="",
            created_at=datetime.now(UTC).isoformat(),
        )
        return cls(tokenizer, max_length=max_length, provenance=provenance)

    @property
    def vocab_size(self) -> int:
        return self._tok.get_vocab_size()

    def get_vocab(self) -> dict[str, int]:
        return dict(self._tok.get_vocab())

    def encode_batch(
        self, texts: list[str], max_length: int | None = None
    ) -> tuple[list[list[int]], list[list[int]]]:
        """Return (input_ids, attention_mask) padded to batch max (capped at max_length)."""
        if max_length is not None and max_length != self.max_length:
            self._tok.enable_truncation(max_length=max_length)
        encodings = self._tok.encode_batch(texts)
        input_ids = [enc.ids for enc in encodings]
        attention_mask = [enc.attention_mask for enc in encodings]
        if max_length is not None and max_length != self.max_length:
            self._tok.enable_truncation(max_length=self.max_length)
        return input_ids, attention_mask

    def encode_with_unk_stats(self, texts: list[str], max_length: int | None = None) -> dict[str, Any]:
        """Encode texts and report total non-pad tokens and [UNK] token rate."""
        input_ids, attention_mask = self.encode_batch(texts, max_length=max_length)
        total_tokens = 0
        unk_tokens = 0
        for ids, mask in zip(input_ids, attention_mask, strict=False):
            for tid, m in zip(ids, mask, strict=False):
                if m == 1:
                    total_tokens += 1
                    if tid == UNK_TOKEN_ID:
                        unk_tokens += 1
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "total_tokens": total_tokens,
            "unk_tokens": unk_tokens,
            "unk_rate": round(unk_tokens / max(1, total_tokens), 6),
        }

    def save(self, path: Path | str) -> str:
        """Save `tokenizer.json` and companion `tokenizer_provenance.json`; returns SHA-256."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        self._tok.save(str(p))
        checksum = compute_tokenizer_sha256(p)

        if self.provenance is not None:
            updated = TokenizerProvenance(
                **{**self.provenance.to_dict(), "artifact_checksum_sha256": checksum}
            )
            self.provenance = updated
            prov_path = p.parent / "tokenizer_provenance.json"
            prov_path.write_text(json.dumps(updated.to_dict(), indent=2), encoding="utf-8")
        return checksum

    @classmethod
    def load(
        cls,
        path: Path | str,
        max_length: int = 128,
        *,
        expected_sha256: str | None = None,
    ) -> TalentTokenizer:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Tokenizer artifact missing: {p}")
        actual_sha = compute_tokenizer_sha256(p)
        if expected_sha256 and actual_sha != expected_sha256:
            raise ValueError(
                f"Tokenizer checksum mismatch for {p}: expected {expected_sha256}, got {actual_sha}"
            )
        tok = Tokenizer.from_file(str(p))
        prov_path = p.parent / "tokenizer_provenance.json"
        provenance: TokenizerProvenance | None = None
        if prov_path.exists():
            prov_data = json.loads(prov_path.read_text(encoding="utf-8"))
            recorded_sha = prov_data.get("artifact_checksum_sha256")
            if recorded_sha and recorded_sha != actual_sha:
                raise ValueError(
                    f"Tokenizer provenance checksum mismatch: provenance={recorded_sha}, actual={actual_sha}"
                )
            provenance = TokenizerProvenance(**prov_data)
        return cls(tok, max_length=max_length, provenance=provenance)
