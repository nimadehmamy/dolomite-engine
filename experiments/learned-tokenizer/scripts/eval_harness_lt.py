#!/usr/bin/env python3
"""Learned-Tokenizer wrapper around experiments/eval_scripts/eval_harness.py.

Automatically intercepts `AutoTokenizer.from_pretrained(ckpt)` for `learned_tokenizer`
Compact-4k (`vocab_size=4096`) checkpoints and substitutes `ExactLUTCompact4kTokenizer`
(`granite-4.0-tiktoken` -> exact training LUT), eliminating the ~24% Unigram tokenization
mismatch (especially space+digit tokens in math/numbers) while leaving `cl100k`, `gpt2`,
and `utf8_bytes` tokenizers untouched.

All CLI arguments are forwarded verbatim to `experiments/eval_scripts/eval_harness.py`.
"""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

LT_DIR = Path(__file__).resolve().parent
EVAL_DIR = LT_DIR.parents[1] / "eval_scripts"
sys.path.insert(0, str(LT_DIR))

from transformers import AutoTokenizer as _AutoTokenizer  # noqa: E402
from exact_compact4k_tokenizer import (  # noqa: E402
    ExactLUTCompact4kTokenizer,
    is_compact4k_checkpoint,
)

_orig_tok_from_pretrained = _AutoTokenizer.from_pretrained.__func__


@classmethod  # type: ignore[misc]
def _patched_tok_from_pretrained(cls, pretrained_model_name_or_path, *args, **kwargs):
    if is_compact4k_checkpoint(pretrained_model_name_or_path):
        print(
            f"[eval_harness_lt] Using ExactLUTCompact4kTokenizer (granite->LUT) for {pretrained_model_name_or_path}",
            flush=True,
        )
        tok = ExactLUTCompact4kTokenizer()
        if "padding_side" in kwargs and kwargs["padding_side"] is not None:
            tok.padding_side = kwargs["padding_side"]
        return tok
    return _orig_tok_from_pretrained(cls, pretrained_model_name_or_path, *args, **kwargs)


_AutoTokenizer.from_pretrained = _patched_tok_from_pretrained  # type: ignore[method-assign]

# Delegate directly to canonical experiments/eval_scripts/eval_harness.py
runpy.run_path(str(EVAL_DIR / "eval_harness.py"), run_name="__main__")
