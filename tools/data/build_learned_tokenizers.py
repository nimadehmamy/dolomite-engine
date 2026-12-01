#!/usr/bin/env python3
"""Build offline HuggingFace-compatible tokenizers for Learned-Tokenizer LMs:
  1. tokenizers/utf8_bytes/  (vocab_size=256, raw UTF-8 bytes, bos=eos=pad=0)
  2. tokenizers/compact4k/   (vocab_size=4096, 256 raw bytes + 3839 frequent BPE pieces + <|endoftext|>=4095)

Both directories load cleanly via `AutoTokenizer.from_pretrained(...)` with zero internet
access on SLURM compute nodes, and `compact4k/` also saves `compact4k_vocab.json` for fast
lossless encoding from raw UTF-8 text or GPT-2 / cl100k BPE token streams.

Usage:
    python tools/data/build_learned_tokenizers.py --out-dir tokenizers \
        --freq-source /path/to/gpt2_train.bin
"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast
from transformers.models.gpt2.tokenization_gpt2 import bytes_to_unicode


def _bytes_to_bl_str(raw_b: bytes, byte_to_u: dict[int, str]) -> str:
    return "".join(byte_to_u[b] for b in raw_b)


def build_utf8_bytes_tokenizer(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    # Exact 1-to-1 ByteLevel BPE (0 merges): every UTF-8 byte b in 0..255 maps to ID b!
    # ID 0 (NUL byte) acts as BOS/EOS/PAD (never appears in UTF-8 text).
    byte_to_u = bytes_to_unicode()
    vocab = {byte_to_u[b]: b for b in range(256)}
    tok = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    tok.decoder = decoders.ByteLevel()

    nul_tok = byte_to_u[0]
    hf_tok = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        bos_token=nul_tok,
        eos_token=nul_tok,
        pad_token=nul_tok,
        unk_token=nul_tok,
        model_max_length=1_000_000,
    )
    hf_tok.save_pretrained(out_dir)
    print(f"Saved exact ByteLevel UTF-8 HF tokenizer to {out_dir} (vocab_size={len(hf_tok)}, eos={hf_tok.eos_token_id})")


def build_compact4k_tokenizer(
    out_dir: Path,
    freq_source: Path | None,
    vocab_size: int = 4096,
    reuse_existing_vocab: bool = True,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    vocab_json_path = out_dir / "compact4k_vocab.json"

    if reuse_existing_vocab and vocab_json_path.exists():
        piece_meta = json.loads(vocab_json_path.read_text())
        vocab_size = int(piece_meta["vocab_size"])
        eod_id = int(piece_meta["eod_token_id"])
        cid_to_bytes = {int(k): base64.b64decode(v) for k, v in piece_meta["id_to_bytes_b64"].items()}
        source_desc = f"existing:{vocab_json_path.name} ({piece_meta.get('freq_source', 'unknown')})"
    else:
        import tiktoken

        enc = tiktoken.get_encoding("gpt2")

        # Reserve 0..255 for raw single bytes (100% lossless fallback) and (vocab_size - 1) for <|endoftext|>
        eod_id = vocab_size - 1
        n_frequent = vocab_size - 256 - 1

        if freq_source is not None and freq_source.exists():
            arr = np.memmap(freq_source, dtype=np.uint16, mode="r")
            sample = np.asarray(arr[: min(len(arr), 30_000_000)], dtype=np.int64)
            counts = np.bincount(sample, minlength=enc.n_vocab)
            ranked = np.argsort(-counts).tolist()
            source_desc = str(freq_source)
        else:
            # Fallback: GPT-2 merge rank order closely tracks corpus frequency
            ranked = list(range(enc.n_vocab))
            source_desc = "gpt2_merge_order"

        byte_to_cid: dict[bytes, int] = {bytes([b]): b for b in range(256)}
        cid_to_bytes = {b: bytes([b]) for b in range(256)}

        next_cid = 256
        for tid in ranked:
            if next_cid >= eod_id:
                break
            if tid == enc.eot_token:
                continue
            raw_b = enc.decode_single_token_bytes(int(tid))
            if len(raw_b) <= 1 or raw_b in byte_to_cid:
                continue
            byte_to_cid[raw_b] = next_cid
            cid_to_bytes[next_cid] = raw_b
            next_cid += 1

        assert next_cid == eod_id, f"Expected {eod_id} entries, got {next_cid}"
        piece_meta = {
            "vocab_size": vocab_size,
            "eod_token_id": eod_id,
            "n_frequent_pieces": n_frequent,
            "freq_source": source_desc,
            "id_to_bytes_b64": {str(cid): base64.b64encode(raw_b).decode("ascii") for cid, raw_b in cid_to_bytes.items()},
        }
        vocab_json_path.write_text(json.dumps(piece_meta))

    # Build native Rust PreTrainedTokenizerFast (Unigram min-piece segmentation + GPT-2 ByteLevel regex)
    # Zero trust_remote_code needed; exact 100% lossless round-trip and exact ID match to RetokenizedMegatronDataset LUT!
    byte_to_u = bytes_to_unicode()
    uni_vocab: list[tuple[str, float]] = []
    for cid in range(eod_id + 1):
        if cid == eod_id:
            uni_vocab.append(("<|endoftext|>", -100.0))
        else:
            raw_b = cid_to_bytes[cid]
            tok_str = _bytes_to_bl_str(raw_b, byte_to_u)
            score = -1.0 - (1e-6 * cid) if len(raw_b) > 1 else -1.5 - (1e-6 * cid)
            uni_vocab.append((tok_str, score))

    tok = Tokenizer(models.Unigram(uni_vocab, unk_id=eod_id, byte_fallback=False))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    tok.decoder = decoders.ByteLevel()

    hf_tok = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        bos_token="<|endoftext|>",
        eos_token="<|endoftext|>",
        pad_token="<|endoftext|>",
        unk_token="<|endoftext|>",
        model_max_length=1_000_000,
    )
    hf_tok.save_pretrained(out_dir)
    print(
        f"Saved exact ByteLevel Compact-4k HF tokenizer to {out_dir} "
        f"(vocab_size={len(hf_tok)}, eos={hf_tok.eos_token_id}, source={source_desc})"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build offline HF tokenizers for utf8_bytes and compact4k.")
    parser.add_argument("--out-dir", type=Path, default=Path("tokenizers"))
    parser.add_argument(
        "--freq-source",
        type=Path,
        default=None,
        help="Optional uint16 GPT-2 memmap (e.g. FineWeb-Edu gpt2_train.bin) to rank top frequent BPE pieces.",
    )
    parser.add_argument("--vocab-size", type=int, default=4096)
    args = parser.parse_args()

    build_utf8_bytes_tokenizer(args.out_dir / "utf8_bytes")
    build_compact4k_tokenizer(args.out_dir / "compact4k", args.freq_source, vocab_size=args.vocab_size)


if __name__ == "__main__":
    main()
