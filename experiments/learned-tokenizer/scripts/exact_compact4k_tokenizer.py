#!/usr/bin/env python3
"""Exact training-matched HuggingFace PreTrainedTokenizer for Compact-4k models.

Why this exists:
  During BlueVela pretraining, `RetokenizedMegatronDataset` encoded text by mapping each
  `granite-4.0-tiktoken` (cl100k) token ID through a deterministic LUT into `compact4k_vocab.json`
  (greedy left-to-right longest-prefix with raw-byte fallback).
  Using a standalone Unigram tokenizer at eval time disagrees on ~24% of tokens (notably
  space+digit tokens like ' 2', ' 4', ' 1995' that cl100k never forms and the model never saw!),
  inflating eval BPB by +0.55 and WikiText PPL by ~5x.

  This `ExactLUTCompact4kTokenizer` runs `granite-4.0-tiktoken` -> exact LUT, guaranteeing
  100.000% bit-for-bit identical tokenization between training and evaluation (`eval_shared_bpb.py`
  and `lm-evaluation-harness`).
"""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
from typing import Optional

from transformers import AutoTokenizer, PreTrainedTokenizer

from lm_engine.data.retokenized_megatron import _build_retokenize_lut

DEFAULT_SOURCE_TOKENIZER = "/proj/dmfexp/datasets-shared/granite-4-cmix-FULL/tokenizers/granite-4.0-tiktoken"
DEFAULT_COMPACT_VOCAB_JSON = Path(__file__).resolve().parents[3] / "tokenizers/compact4k/compact4k_vocab.json"


def resolve_source_tokenizer(source_tokenizer: str | None = None) -> str:
    if source_tokenizer and Path(source_tokenizer).exists():
        return source_tokenizer
    env_src = os.environ.get("LT_SOURCE_TOKENIZER")
    if env_src and Path(env_src).exists():
        return env_src
    if Path(DEFAULT_SOURCE_TOKENIZER).exists():
        return DEFAULT_SOURCE_TOKENIZER
    # Fallback for local dev testing where BlueVela /proj is absent: use vendored granite tokenizer in repo
    repo_root = Path(__file__).resolve().parents[3]
    local_granite = repo_root / "experiments/boltzmann-moe/results/fwe/fineweb_G6_6S6E_isoact_d768/unsharded_step7629"
    if (local_granite / "tokenizer.json").exists():
        return str(local_granite)
    raise FileNotFoundError(
        f"Could not find granite-4.0-tiktoken source tokenizer at {DEFAULT_SOURCE_TOKENIZER}; "
        "set LT_SOURCE_TOKENIZER env var."
    )


class ExactLUTCompact4kTokenizer(PreTrainedTokenizer):
    """HuggingFace PreTrainedTokenizer reproducing RetokenizedMegatronDataset(compact4k) 100%."""

    model_input_names = ["input_ids", "attention_mask"]

    def __init__(
        self,
        source_tokenizer_name: str | None = None,
        compact_vocab_json: str | Path | None = None,
        **kwargs,
    ) -> None:
        self._source_tokenizer_name = resolve_source_tokenizer(source_tokenizer_name)
        self._compact_vocab_json = Path(compact_vocab_json or DEFAULT_COMPACT_VOCAB_JSON)
        meta = json.loads(self._compact_vocab_json.read_text())
        self._eod_id = int(meta["eod_token_id"])
        self._vocab_size = int(meta["vocab_size"])
        self._cid_to_bytes: dict[int, bytes] = {
            int(k): base64.b64decode(v) for k, v in meta["id_to_bytes_b64"].items()
        }

        self._id_to_tok: dict[int, str] = {cid: f"<c4k_{cid:04d}>" for cid in range(self._eod_id)}
        self._id_to_tok[self._eod_id] = "<|endoftext|>"
        self._tok_to_id: dict[str, int] = {t: i for i, t in self._id_to_tok.items()}

        self._src_tok = AutoTokenizer.from_pretrained(self._source_tokenizer_name)
        self._lut, lut_eod, _ = _build_retokenize_lut(
            source_tokenizer_name=self._source_tokenizer_name,
            target_mode="compact4k",
            compact_vocab_json=str(self._compact_vocab_json),
        )
        assert lut_eod == self._eod_id

        kwargs.setdefault("bos_token", "<|endoftext|>")
        kwargs.setdefault("eos_token", "<|endoftext|>")
        kwargs.setdefault("pad_token", "<|endoftext|>")
        kwargs.setdefault("unk_token", "<|endoftext|>")
        kwargs.setdefault("model_max_length", 1_000_000)
        super().__init__(**kwargs)

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    def get_vocab(self) -> dict[str, int]:
        return dict(self._tok_to_id)

    def _tokenize(self, text: str) -> list[str]:
        if not text:
            return []
        src_ids = self._src_tok.encode(text, add_special_tokens=False)
        lut = self._lut
        lut_len = len(lut)
        id_to_tok = self._id_to_tok
        out: list[str] = []
        for tid in src_ids:
            if 0 <= tid < lut_len:
                for cid in lut[tid]:
                    out.append(id_to_tok[cid])
        return out

    def _convert_token_to_id(self, token: str) -> int:
        return self._tok_to_id.get(token, self._eod_id)

    def _convert_id_to_token(self, index: int) -> str:
        return self._id_to_tok.get(int(index), "<|endoftext|>")

    def convert_tokens_to_string(self, tokens: list[str]) -> str:
        chunks: list[bytes] = []
        for t in tokens:
            cid = self._tok_to_id.get(t, self._eod_id)
            if cid == self._eod_id:
                chunks.append(b"<|endoftext|>")
            else:
                chunks.append(self._cid_to_bytes[cid])
        return b"".join(chunks).decode("utf-8", errors="replace")

    def save_vocabulary(self, save_directory: str, filename_prefix: Optional[str] = None) -> tuple[str]:
        out = Path(save_directory) / (f"{filename_prefix}-compact4k_vocab.json" if filename_prefix else "compact4k_vocab.json")
        out.write_text(self._compact_vocab_json.read_text())
        return (str(out),)


def is_compact4k_checkpoint(ckpt_path: str | Path) -> bool:
    p = Path(ckpt_path) / "config.json"
    if not p.exists():
        return False
    try:
        cfg = json.loads(p.read_text())
    except Exception:
        return False
    return cfg.get("model_type") in ("learned_tokenizer", "unforgetful") and int(cfg.get("vocab_size", 0)) == 4096


def load_eval_tokenizer(ckpt_path: str | Path, source_tokenizer: str | None = None, **kwargs):
    """Load exact training-matched tokenizer for compact4k checkpoints, else standard AutoTokenizer."""
    if is_compact4k_checkpoint(ckpt_path):
        tok = ExactLUTCompact4kTokenizer(source_tokenizer_name=source_tokenizer)
        if "padding_side" in kwargs:
            tok.padding_side = kwargs["padding_side"]
        return tok
    return AutoTokenizer.from_pretrained(ckpt_path, **kwargs)
