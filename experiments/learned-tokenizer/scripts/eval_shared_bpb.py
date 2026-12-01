#!/usr/bin/env python3
"""Compute exact, tokenizer-agnostic held-out Bits-Per-Byte (BPB) across unsharded checkpoints.

Evaluates ANY unsharded HF checkpoint (`gpt_base` cl100k/gpt2, `learned_tokenizer` compact4k/bytes)
on the EXACT same held-out raw UTF-8 documents (from the 99.5..100% test slice of BlueVela's
4-shard cmix blend, or a local UTF-8 text file via `--text-file`).

Reports:
  - overall exact BPB = total_nats / (ln(2) * total_utf8_bytes)
  - per-domain BPB (web vs math) when evaluating on the 4-shard cmix blend
  - effective tokens/byte and forward bytes/sec throughput
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

import lm_engine.hf_models  # noqa: F401  (registers learned_tokenizer & gpt_base)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exact_compact4k_tokenizer import load_eval_tokenizer  # noqa: E402


DEFAULT_CMIX_ROOT = "/proj/dmfexp/datasets-shared/granite-4-cmix-FULL"
DEFAULT_SHARDS = [
    ("web", 0.35, f"{DEFAULT_CMIX_ROOT}/web-nemotron-cc-hq-p2_0"),
    ("web", 0.35, f"{DEFAULT_CMIX_ROOT}/web-nemotron-cc-hq-p2_1"),
    ("math", 0.15, f"{DEFAULT_CMIX_ROOT}/megamath-web-pro_0"),
    ("math", 0.15, f"{DEFAULT_CMIX_ROOT}/finemath-3plus-rewritten_0"),
]


def load_heldout_docs(
    text_file: Path | None,
    source_tokenizer: str,
    target_bytes: int,
) -> list[tuple[str, str]]:
    """Return list of (domain, raw_utf8_text) totaling ~target_bytes."""
    if text_file is not None:
        raw = text_file.read_text(encoding="utf-8", errors="ignore")
        chunk_chars = 8192
        docs = [("text", raw[i : i + chunk_chars]) for i in range(0, len(raw), chunk_chars)]
        out, acc = [], 0
        for dom, txt in docs:
            if not txt.strip():
                continue
            out.append((dom, txt))
            acc += len(txt.encode("utf-8"))
            if acc >= target_bytes:
                break
        return out

    from lm_engine.data.megatron.indexed_dataset import MMapIndexedDataset

    src_tok = AutoTokenizer.from_pretrained(source_tokenizer)
    out: list[tuple[str, str]] = []
    for dom, weight, prefix in DEFAULT_SHARDS:
        ds = MMapIndexedDataset(prefix)
        n_docs = len(ds)
        # Strict held-out test split (last 0.5%: 99.5% .. 100%)
        lo = int(round(0.995 * n_docs))
        shard_budget = int(round(target_bytes * weight))
        acc = 0
        idx = lo
        while idx < n_docs and acc < shard_budget:
            ids = ds[idx].tolist()
            idx += 1
            txt = src_tok.decode(ids, skip_special_tokens=True)
            if len(txt) < 64:
                continue
            out.append((dom, txt))
            acc += len(txt.encode("utf-8"))
    return out


@torch.inference_mode()
def evaluate_bpb(
    ckpt_dir: Path,
    docs: list[tuple[str, str]],
    max_seq_len: int | None = None,
    device: str = "cuda:0",
    source_tokenizer: str | None = None,
) -> dict:
    tok = load_eval_tokenizer(ckpt_dir, source_tokenizer=source_tokenizer)
    # Sanity check: ensure tokenizer round-trips real text (never silent UNK!)
    probe = "Hello world! 2 + 2 = 4."
    assert tok.decode(tok.encode(probe, add_special_tokens=False)) == probe, (
        f"Tokenizer at {ckpt_dir} failed lossless round-trip on {probe!r}!"
    )

    model = AutoModelForCausalLM.from_pretrained(ckpt_dir, torch_dtype=torch.bfloat16)
    model = model.to(device).eval()

    cfg = model.config
    total_stride = int(getattr(cfg, "total_stride", 1))
    model_max = int(cfg.max_position_embeddings) * total_stride
    seq_len = min(model_max, max_seq_len) if max_seq_len else model_max

    domain_nats: dict[str, float] = {}
    domain_bytes: dict[str, int] = {}
    domain_tokens: dict[str, int] = {}

    t0 = time.perf_counter()
    for dom, txt in docs:
        ids = tok.encode(txt, add_special_tokens=False)
        if len(ids) < 2:
            continue
        # Evaluate in contiguous non-overlapping chunks of length <= seq_len + 1
        doc_nats = 0.0
        doc_scored_tokens = 0
        doc_scored_bytes = 0
        pos = 0
        while pos < len(ids) - 1:
            end = min(len(ids), pos + seq_len + 1)
            chunk = ids[pos:end]
            if len(chunk) < 2:
                break
            inp = torch.tensor(chunk[:-1], dtype=torch.long, device=device).unsqueeze(0)
            tgt = torch.tensor(chunk[1:], dtype=torch.long, device=device)
            logits = model(input_ids=inp).logits[0].float()
            nll = F.cross_entropy(logits, tgt, reduction="sum").item()
            doc_nats += nll
            doc_scored_tokens += len(tgt)
            # Exact UTF-8 bytes of the scored target tokens
            doc_scored_bytes += len(tok.decode(chunk[1:]).encode("utf-8"))
            pos = end - 1

        domain_nats[dom] = domain_nats.get(dom, 0.0) + doc_nats
        domain_bytes[dom] = domain_bytes.get(dom, 0) + doc_scored_bytes
        domain_tokens[dom] = domain_tokens.get(dom, 0) + doc_scored_tokens

    elapsed = max(1e-6, time.perf_counter() - t0)
    tot_nats = sum(domain_nats.values())
    tot_bytes = sum(domain_bytes.values())
    tot_tokens = sum(domain_tokens.values())
    overall_bpb = tot_nats / (math.log(2.0) * max(1, tot_bytes))

    per_domain = {
        dom: {
            "bpb": domain_nats[dom] / (math.log(2.0) * max(1, domain_bytes[dom])),
            "bytes": domain_bytes[dom],
            "tokens": domain_tokens[dom],
            "bytes_per_token": domain_bytes[dom] / max(1, domain_tokens[dom]),
        }
        for dom in sorted(domain_nats)
    }

    return {
        "checkpoint": str(ckpt_dir),
        "model_type": getattr(cfg, "model_type", "unknown"),
        "vocab_size": int(cfg.vocab_size),
        "total_stride": total_stride,
        "seq_len": seq_len,
        "overall_bpb": overall_bpb,
        "total_bytes": tot_bytes,
        "total_tokens": tot_tokens,
        "bytes_per_token": tot_bytes / max(1, tot_tokens),
        "eval_seconds": elapsed,
        "throughput_kb_per_sec": (tot_bytes / 1024.0) / elapsed,
        "per_domain": per_domain,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Exact tokenizer-agnostic held-out BPB evaluator.")
    parser.add_argument("checkpoint", type=Path, help="Path to unsharded HF checkpoint dir")
    parser.add_argument("--text-file", type=Path, default=None, help="Optional raw UTF-8 text file (else cmix test split)")
    parser.add_argument("--source-tokenizer", default=f"{DEFAULT_CMIX_ROOT}/tokenizers/granite-4.0-tiktoken")
    parser.add_argument("--target-bytes", type=int, default=2_000_000, help="Total raw UTF-8 bytes to score (~2 MB)")
    parser.add_argument("--max-seq-len", type=int, default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    docs = load_heldout_docs(args.text_file, args.source_tokenizer, args.target_bytes)
    res = evaluate_bpb(
        args.checkpoint,
        docs,
        max_seq_len=args.max_seq_len,
        device=args.device,
        source_tokenizer=args.source_tokenizer,
    )

    out_path = args.output or (args.checkpoint / "shared_bpb.json")
    out_path.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))
    print(f"Saved shared BPB report to {out_path}")


if __name__ == "__main__":
    main()
