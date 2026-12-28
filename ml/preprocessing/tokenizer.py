"""Subword WordPiece tokenizer wrapper powered by Hugging Face `tokenizers`.

Trains a fast domain-specific subword tokenizer on the talent corpus and saves/loads
as a single portable `tokenizer.json` file with zero external network downloads.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

SPECIAL_TOKENS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]"]
PAD_TOKEN_ID = 0
UNK_TOKEN_ID = 1
CLS_TOKEN_ID = 2
SEP_TOKEN_ID = 3


class TalentTokenizer:
    """Portable subword tokenizer for Candidate & Job Transformer encoders."""

    def __init__(self, tokenizer: Tokenizer, max_length: int = 128) -> None:
        self._tok = tokenizer
        self.max_length = max_length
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
    ) -> TalentTokenizer:
        tokenizer = Tokenizer(models.WordPiece(unk_token="[UNK]"))
        tokenizer.normalizer = normalizers.Sequence([normalizers.NFD(), normalizers.Lowercase(), normalizers.StripAccents()])
        tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
        tokenizer.decoder = decoders.WordPiece(prefix="##")

        trainer = trainers.WordPieceTrainer(
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=SPECIAL_TOKENS,
        )
        tokenizer.train_from_iterator(texts, trainer=trainer)
        return cls(tokenizer, max_length=max_length)

    @property
    def vocab_size(self) -> int:
        return self._tok.get_vocab_size()

    def encode_batch(self, texts: list[str], max_length: int | None = None) -> tuple[list[list[int]], list[list[int]]]:
        """Return (input_ids, attention_mask) padded to batch max (capped at max_length)."""
        if max_length is not None and max_length != self.max_length:
            self._tok.enable_truncation(max_length=max_length)
        encodings = self._tok.encode_batch(texts)
        input_ids = [enc.ids for enc in encodings]
        attention_mask = [enc.attention_mask for enc in encodings]
        if max_length is not None and max_length != self.max_length:
            self._tok.enable_truncation(max_length=self.max_length)
        return input_ids, attention_mask

    def save(self, path: Path | str) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        self._tok.save(str(p))

    @classmethod
    def load(cls, path: Path | str, max_length: int = 128) -> TalentTokenizer:
        tok = Tokenizer.from_file(str(path))
        return cls(tok, max_length=max_length)
