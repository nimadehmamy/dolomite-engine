#!/usr/bin/env python3
"""Prepare identical-document FineWeb-Edu splits for Learned-Tokenizer scaling on H100 clusters.

Streams HuggingFaceFW/fineweb-edu (sample-10BT or sample-100BT) and simultaneously encodes the
EXACT SAME documents into Megatron (.bin/.idx) and/or flat memmap (.bin) files for:
  - gpt2       (50,257 BPE)
  - cl100k     (100,277 BPE, optional)
  - compact4k  (4,096 frequent-BPE + exact piece/byte fallback, 100% lossless)
  - bytes      (256 raw UTF-8 uint8 bytes)

Also writes `meta.json` with exact `train_bytes`, `val_bytes`, `train_tokens`, `val_tokens`,
and `bytes_per_token` for every tokenizer so W&B logs exact apple-to-apple Bits-Per-Byte (BPB).

Usage (on cluster login / CPU node):
    # Prepare 10B-token FineWeb-Edu (~45 GB raw text) in Megatron format:
    python tools/data/prepare_fineweb_learned_tok.py \
        --out-dir /proj/datasets/fineweb_edu_lt_10BT \
        --compact4k-vocab tokenizers/compact4k/compact4k_vocab.json \
        --subset sample-10BT \
        --max-train-gb 45.0 \
        --val-mb 32.0 \
        --tokenizers gpt2 compact4k bytes \
        --format megatron
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import tiktoken
import torch
from datasets import load_dataset

from lm_engine.data.megatron.indexed_dataset import DType, MMapIndexedDatasetBuilder, get_bin_path, get_idx_path


class Compact4kEncoder:
    """Fast lossless Compact-4k encoder built from compact4k_vocab.json + GPT-2 LUT."""

    def __init__(self, vocab_json_path: Path) -> None:
        meta = json.loads(vocab_json_path.read_text())
        self.vocab_size = int(meta["vocab_size"])
        self.eod_id = int(meta["eod_token_id"])
        self.cid_to_bytes: dict[int, bytes] = {
            int(k): base64.b64decode(v) for k, v in meta["id_to_bytes_b64"].items()
        }
        self.byte_to_cid: dict[bytes, int] = {v: k for k, v in self.cid_to_bytes.items()}
        self.max_piece_len = max(len(k) for k in self.byte_to_cid)
        self.gpt2 = tiktoken.get_encoding("gpt2")

        # Precompute exact lossless LUT: GPT-2 token ID -> list[int] compact-4k piece IDs
        self.lut: list[list[int]] = []
        for tid in range(self.gpt2.n_vocab):
            if tid == self.gpt2.eot_token:
                self.lut.append([self.eod_id])
                continue
            raw_b = self.gpt2.decode_single_token_bytes(tid)
            cid = self.byte_to_cid.get(raw_b)
            if cid is not None:
                self.lut.append([cid])
                continue
            pieces: list[int] = []
            i, n = 0, len(raw_b)
            while i < n:
                matched = False
                for L in range(min(self.max_piece_len, n - i), 1, -1):
                    sub = raw_b[i : i + L]
                    sub_cid = self.byte_to_cid.get(sub)
                    if sub_cid is not None:
                        pieces.append(sub_cid)
                        i += L
                        matched = True
                        break
                if not matched:
                    pieces.append(raw_b[i])
                    i += 1
            assert b"".join(self.cid_to_bytes[c] for c in pieces) == raw_b
            self.lut.append(pieces)

    def encode_from_gpt2_ids(self, gpt2_ids: list[int]) -> list[int]:
        out: list[int] = []
        lut = self.lut
        for tid in gpt2_ids:
            out.extend(lut[tid])
        return out


class SplitWriter:
    def __init__(self, prefix: Path, vocab_size: int, fmt: str) -> None:
        self.fmt = fmt
        self.total_tokens = 0
        self.megatron_builder = None
        self.flat_file = None
        self.flat_dtype = np.uint8 if vocab_size <= 256 else (np.uint16 if vocab_size <= 65535 else np.int32)

        if fmt in ("megatron", "both"):
            self.prefix = prefix
            self.megatron_builder = MMapIndexedDatasetBuilder(
                get_bin_path(str(prefix)), dtype=DType.optimal_dtype(vocab_size)
            )
        if fmt in ("flat", "both"):
            self.flat_file = open(f"{prefix}.flat.bin", "wb")

    def add_doc(self, ids: list[int]) -> None:
        if not ids:
            return
        self.total_tokens += len(ids)
        if self.megatron_builder is not None:
            self.megatron_builder.add_item(torch.tensor(ids, dtype=torch.int32))
            self.megatron_builder.end_document()
        if self.flat_file is not None:
            np.asarray(ids, dtype=self.flat_dtype).tofile(self.flat_file)

    def finalize(self) -> None:
        if self.megatron_builder is not None:
            self.megatron_builder.finalize(get_idx_path(str(self.prefix)))
        if self.flat_file is not None:
            self.flat_file.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare matched FineWeb-Edu Megatron/flat splits.")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--compact4k-vocab", type=Path, default=Path("tokenizers/compact4k/compact4k_vocab.json"))
    parser.add_argument("--dataset", type=str, default="HuggingFaceFW/fineweb-edu")
    parser.add_argument("--subset", type=str, default="sample-10BT")
    parser.add_argument("--max-train-gb", type=float, default=45.0, help="Target raw UTF-8 GB for train split.")
    parser.add_argument("--val-mb", type=float, default=32.0, help="Target raw UTF-8 MB for disjoint val split.")
    parser.add_argument(
        "--tokenizers",
        nargs="+",
        default=["gpt2", "compact4k", "bytes"],
        choices=["gpt2", "cl100k", "compact4k", "bytes"],
    )
    parser.add_argument("--format", type=str, default="megatron", choices=["megatron", "flat", "both"])
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    toks = set(args.tokenizers)

    gpt2_enc = tiktoken.get_encoding("gpt2") if ("gpt2" in toks or "compact4k" in toks) else None
    cl100k_enc = tiktoken.get_encoding("cl100k_base") if "cl100k" in toks else None
    c4k_enc = Compact4kEncoder(args.compact4k_vocab) if "compact4k" in toks else None

    vocab_sizes = {
        "gpt2": 50257,
        "cl100k": 100277,
        "compact4k": c4k_enc.vocab_size if c4k_enc else 4096,
        "bytes": 256,
    }

    val_writers = {t: SplitWriter(args.out_dir / f"fineweb_edu_{t}_val", vocab_sizes[t], args.format) for t in toks}
    train_writers = {t: SplitWriter(args.out_dir / f"fineweb_edu_{t}_train", vocab_sizes[t], args.format) for t in toks}

    target_val_bytes = int(args.val_mb * 1e6)
    target_train_bytes = int(args.max_train_gb * 1e9)
    val_bytes = 0
    train_bytes = 0
    n_val_docs = 0
    n_train_docs = 0

    print(
        f"Streaming {args.dataset} ({args.subset}) -> {args.out_dir} | "
        f"val={args.val_mb:.1f} MB, train={args.max_train_gb:.2f} GB | tokenizers={sorted(toks)}"
    )
    ds = load_dataset(args.dataset, name=args.subset, split="train", streaming=True)
    t0 = time.time()
    last_log = t0

    for row in ds:
        text = row.get("text", "")
        if not text:
            continue
        raw_utf8 = text.encode("utf-8")
        doc_bytes = len(raw_utf8) + 1  # +1 for EOD separator

        is_val = val_bytes < target_val_bytes
        writers = val_writers if is_val else train_writers

        gpt2_ids = None
        if gpt2_enc is not None:
            gpt2_ids = gpt2_enc.encode_ordinary(text)

        if "gpt2" in toks:
            writers["gpt2"].add_doc(gpt2_ids + [gpt2_enc.eot_token])
        if "compact4k" in toks:
            writers["compact4k"].add_doc(c4k_enc.encode_from_gpt2_ids(gpt2_ids) + [c4k_enc.eod_id])
        if "cl100k" in toks:
            writers["cl100k"].add_doc(cl100k_enc.encode_ordinary(text) + [cl100k_enc.eot_token])
        if "bytes" in toks:
            # 0x00 NUL byte acts as EOD separator (never occurs in UTF-8 text)
            writers["bytes"].add_doc(list(raw_utf8) + [0])

        if is_val:
            val_bytes += doc_bytes
            n_val_docs += 1
        else:
            train_bytes += doc_bytes
            n_train_docs += 1
            if train_bytes >= target_train_bytes:
                break

        now = time.time()
        if now - last_log >= 15.0:
            rate = (val_bytes + train_bytes) / max(1e-6, now - t0) / 1e6
            print(
                f"  [{now - t0:6.1f}s] val={val_bytes/1e6:6.2f}MB ({n_val_docs} docs) | "
                f"train={train_bytes/1e9:6.3f}/{args.max_train_gb:.2f}GB ({n_train_docs} docs) | {rate:.2f} MB/s"
            )
            last_log = now

    for w in list(val_writers.values()) + list(train_writers.values()):
        w.finalize()

    meta = {
        "dataset": args.dataset,
        "subset": args.subset,
        "format": args.format,
        "train_bytes": train_bytes,
        "val_bytes": val_bytes,
        "n_train_docs": n_train_docs,
        "n_val_docs": n_val_docs,
        "tokenizers": {},
    }
    for t in sorted(toks):
        tr_tok = train_writers[t].total_tokens
        va_tok = val_writers[t].total_tokens
        meta["tokenizers"][t] = {
            "vocab_size": vocab_sizes[t],
            "train_tokens": tr_tok,
            "val_tokens": va_tok,
            "train_bytes_per_token": train_bytes / max(1, tr_tok),
            "val_bytes_per_token": val_bytes / max(1, va_tok),
        }

    meta_path = args.out_dir / "meta.json"
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"\nDONE in {time.time() - t0:.1f}s! Wrote {meta_path}:")
    print(json.dumps(meta, indent=2))
    sys.stdout.flush()
    sys.stderr.flush()
    # Avoid PyArrow/fsspec background-thread GIL teardown crash after datasets streaming finishes
    os._exit(0)


if __name__ == "__main__":
    main()
