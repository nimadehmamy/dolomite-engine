# **************************************************
# Zero-Disk On-The-Fly Retokenized Megatron Dataset
# **************************************************

from __future__ import annotations

import base64
import json
import logging
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer

from ..arguments import TrainingArgs
from ..utils import Accelerator, ProcessGroupManager, log_rank_0
from .dataloader import ResumableDataLoader
from .megatron.indexed_dataset import MMapIndexedDataset
from .megatron.sampler import MegatronBatchSampler


def _gpt2_unicode_to_bytes() -> dict[str, int]:
    """Exact inverse of GPT-2 / Tiktoken ByteLevel BPE unicode mapping."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def _extract_token_raw_bytes(src_tok) -> tuple[list[bytes], set[int]]:
    """Build exact token_id -> raw UTF-8 bytes table for any ByteLevel BPE / Tiktoken HF tokenizer."""
    vocab_size = max(len(src_tok), getattr(src_tok, "vocab_size", 0))
    special_ids = set(getattr(src_tok, "all_special_ids", []) or [])
    if src_tok.eos_token_id is not None:
        special_ids.add(int(src_tok.eos_token_id))
    if src_tok.bos_token_id is not None:
        special_ids.add(int(src_tok.bos_token_id))
    if src_tok.pad_token_id is not None:
        special_ids.add(int(src_tok.pad_token_id))

    u2b = _gpt2_unicode_to_bytes()
    id_to_tok = {v: k for k, v in src_tok.get_vocab().items()}

    # Detect whether vocab uses GPT-2 ByteLevel encoding (e.g. contains 'Ġ' for space)
    is_byte_level = "Ġ" in u2b and any("Ġ" in tok_s for tok_s in list(id_to_tok.values())[:2000])

    raw_table: list[bytes] = [b""] * vocab_size
    for tid in range(vocab_size):
        if tid in special_ids:
            raw_table[tid] = b""
            continue
        tok_s = id_to_tok.get(tid)
        if tok_s is None:
            raw_table[tid] = b""
            continue
        if is_byte_level and all(ch in u2b for ch in tok_s):
            raw_table[tid] = bytes(u2b[ch] for ch in tok_s)
        elif len(tok_s) == 6 and tok_s.startswith("<0x") and tok_s.endswith(">"):
            try:
                raw_table[tid] = bytes([int(tok_s[3:5], 16)])
            except ValueError:
                raw_table[tid] = tok_s.encode("utf-8", errors="ignore")
        else:
            raw_table[tid] = tok_s.encode("utf-8", errors="ignore")
    return raw_table, special_ids


def _build_retokenize_lut(
    source_tokenizer_name: str,
    target_mode: str,
    compact_vocab_json: str | None = None,
    target_tokenizer_name: str | None = None,
) -> tuple[list[list[int]], int, float]:
    """Build fast O(1) LUT mapping source BPE token ID -> target token ID list.

    Returns (lut, target_eod_id, estimated_expansion_ratio).
    """
    src_tok = AutoTokenizer.from_pretrained(source_tokenizer_name)
    raw_table, special_ids = _extract_token_raw_bytes(src_tok)

    if target_mode == "bytes":
        eod_id = 0
        lut: list[list[int]] = []
        for tid, raw_b in enumerate(raw_table):
            if tid in special_ids:
                lut.append([eod_id])
            else:
                lut.append(list(raw_b))
        return lut, eod_id, 5.2

    if target_mode == "compact4k":
        assert compact_vocab_json is not None, "compact_vocab_json required for target_mode='compact4k'"
        meta = json.loads(Path(compact_vocab_json).read_text())
        eod_id = int(meta["eod_token_id"])
        cid_to_bytes = {int(k): base64.b64decode(v) for k, v in meta["id_to_bytes_b64"].items()}
        byte_to_cid = {v: k for k, v in cid_to_bytes.items()}
        max_len = max(len(k) for k in byte_to_cid)

        lut = []
        for tid, raw_b in enumerate(raw_table):
            if tid in special_ids:
                lut.append([eod_id])
                continue
            if not raw_b:
                lut.append([])
                continue
            direct = byte_to_cid.get(raw_b)
            if direct is not None:
                lut.append([direct])
                continue
            pieces: list[int] = []
            i, n = 0, len(raw_b)
            while i < n:
                matched = False
                for L in range(min(max_len, n - i), 1, -1):
                    sub_cid = byte_to_cid.get(raw_b[i : i + L])
                    if sub_cid is not None:
                        pieces.append(sub_cid)
                        i += L
                        matched = True
                        break
                if not matched:
                    pieces.append(raw_b[i])
                    i += 1
            lut.append(pieces)
        return lut, eod_id, 1.8

    if target_mode == "hf_tokenizer":
        assert target_tokenizer_name is not None, "target_tokenizer_name required for target_mode='hf_tokenizer'"
        tgt_tok = AutoTokenizer.from_pretrained(target_tokenizer_name)
        eod_id = int(tgt_tok.eos_token_id)
        # Note: exact per-token re-encoding via raw bytes UTF-8 decode is approximate at token boundaries,
        # so for target_mode='hf_tokenizer' we decode the full source chunk text and re-encode cleanly in __getitem__.
        return [], eod_id, 1.25

    raise ValueError(f"Unsupported target_mode: {target_mode} (choose 'bytes', 'compact4k', or 'hf_tokenizer')")


class RetokenizedMegatronDataset(Dataset):
    """Zero-disk-overhead dataset reading existing Megatron .bin/.idx shard(s) and retokenizing
    on-the-fly in DataLoader worker RAM to raw UTF-8 bytes, Compact-4k pieces, or another HF tokenizer.

    Accepts either a single `data_prefix` string OR a Megatron-style weighted list
    `[w0, prefix0, w1, prefix1, ...]` (e.g. 0.35 nemotron_0 + 0.35 nemotron_1 + 0.15 megamath + 0.15 finemath).
    Uses deterministic disjoint document splits (e.g. 99% train, 0.5% val, 0.5% test) per shard
    so 0 extra bytes of disk storage are required.
    """

    def __init__(
        self,
        data_prefix: str | list,
        source_tokenizer_name: str,
        target_mode: str,
        sequence_length: int,
        num_samples: int,
        split_range: tuple[float, float] = (0.0, 0.99),
        compact_vocab_json: str | None = None,
        target_tokenizer_name: str | None = None,
        seed: int = 42,
        sequential: bool = False,
    ) -> None:
        super().__init__()
        self.source_tokenizer_name = source_tokenizer_name
        self.target_mode = target_mode
        self.sequence_length = int(sequence_length)
        self.num_samples = int(num_samples)
        self.compact_vocab_json = compact_vocab_json
        self.target_tokenizer_name = target_tokenizer_name
        self.seed = int(seed)
        self.sequential = bool(sequential)
        self._chunk = self.sequence_length + 1

        # Parse single prefix or Megatron-style [w0, p0, w1, p1, ...] weighted blend
        if isinstance(data_prefix, str):
            weights = [1.0]
            prefixes = [data_prefix]
        elif isinstance(data_prefix, list) and len(data_prefix) == 1:
            weights = [1.0]
            prefixes = [str(data_prefix[0])]
        elif isinstance(data_prefix, list) and len(data_prefix) >= 2 and len(data_prefix) % 2 == 0:
            weights = [float(data_prefix[i]) for i in range(0, len(data_prefix), 2)]
            prefixes = [str(data_prefix[i + 1]) for i in range(0, len(data_prefix), 2)]
        else:
            raise ValueError(f"Invalid data_prefix format: {data_prefix}")

        w_sum = sum(weights)
        self._shard_cdf = np.cumsum([w / w_sum for w in weights], dtype=np.float64)
        self._shard_cdf[-1] = 1.0
        self._prefixes = prefixes

        # Open existing read-only Megatron indexed dataset(s)
        self._datasets = [MMapIndexedDataset(p) for p in prefixes]
        self._doc_ranges: list[tuple[int, int]] = []
        for ds in self._datasets:
            n_docs = len(ds)
            lo = int(round(split_range[0] * n_docs))
            hi = min(n_docs, max(lo + 1, int(round(split_range[1] * n_docs))))
            self._doc_ranges.append((lo, max(1, hi - lo)))
        self._n_split_docs = sum(n for _, n in self._doc_ranges)
        # Keep legacy single-shard attribute for convenience
        self._ds = self._datasets[0]

        # Lazy per-worker init for LUT / HF tokenizers (keeps fork memory tiny & safe)
        self._lut: list[list[int]] | None = None
        self._eod_id: int = 0
        self._src_tok = None
        self._tgt_tok = None

    def _ensure_init(self) -> None:
        if self._lut is not None or self._tgt_tok is not None:
            return
        if self.target_mode in ("bytes", "compact4k"):
            self._lut, self._eod_id, _ = _build_retokenize_lut(
                source_tokenizer_name=self.source_tokenizer_name,
                target_mode=self.target_mode,
                compact_vocab_json=self.compact_vocab_json,
            )
        else:
            self._src_tok = AutoTokenizer.from_pretrained(self.source_tokenizer_name)
            self._tgt_tok = AutoTokenizer.from_pretrained(self.target_tokenizer_name)
            self._eod_id = int(self._tgt_tok.eos_token_id)

    def __len__(self) -> int:
        return self.num_samples

    def _encode_doc(self, doc_ids: np.ndarray) -> list[int]:
        if self.target_mode in ("bytes", "compact4k"):
            lut = self._lut
            lut_len = len(lut)
            out: list[int] = []
            for tid in doc_ids.tolist():
                if 0 <= tid < lut_len:
                    out.extend(lut[tid])
            if not out or out[-1] != self._eod_id:
                out.append(self._eod_id)
            return out
        # target_mode == "hf_tokenizer": decode full document text and re-encode cleanly
        text = self._src_tok.decode(doc_ids.tolist(), skip_special_tokens=True)
        out = self._tgt_tok.encode(text, add_special_tokens=False)
        out.append(self._eod_id)
        return out

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        self._ensure_init()
        if self.sequential:
            # Golden-ratio quasi-random draw respects shard weights [0.35, 0.35, 0.15, 0.15]
            # deterministically even on small eval_steps slices (instead of unweighted idx % K).
            u_seq = (idx * 0.6180339887498949) % 1.0
            shard_idx = int(np.searchsorted(self._shard_cdf, u_seq, side="right"))
            shard_idx = min(shard_idx, len(self._datasets) - 1)
            doc_lo, n_docs = self._doc_ranges[shard_idx]
            doc_offset = idx % n_docs
            start_seed = idx
        else:
            z = (int(idx) + self.seed * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
            z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
            z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
            z = z ^ (z >> 31)
            u = ((z & 0xFFFFFFFF) / 4294967296.0)
            shard_idx = int(np.searchsorted(self._shard_cdf, u, side="right"))
            shard_idx = min(shard_idx, len(self._datasets) - 1)
            doc_lo, n_docs = self._doc_ranges[shard_idx]
            doc_offset = int((z >> 16) % n_docs)
            start_seed = int(z >> 32)

        ds = self._datasets[shard_idx]
        buf: list[int] = []
        cur = doc_offset
        needed = self._chunk
        # Pull consecutive documents from the chosen shard until we have sequence_length + 1 tokens
        while len(buf) < needed:
            doc = ds[doc_lo + cur]
            buf.extend(self._encode_doc(doc))
            cur = (cur + 1) % n_docs

        # Optional deterministic offset into the first document so long docs aren't biased toward starts
        excess = len(buf) - needed
        if not self.sequential and excess > 0:
            off = start_seed % (excess + 1)
            buf = buf[off : off + needed]
        else:
            buf = buf[:needed]

        return {"text": torch.tensor(buf, dtype=torch.long)}


def get_retokenized_megatron_dataloaders(
    args: TrainingArgs, consumed_samples: int
) -> tuple[ResumableDataLoader, list[ResumableDataLoader], list[ResumableDataLoader]]:
    assert len(args.datasets) == 1
    class_args = args.datasets[0].class_args

    micro_batch_size = args.training_parameters.micro_batch_size
    gradient_accumulation_steps = args.training_parameters.gradient_accumulation_steps
    num_pipeline_stages = args.distributed_args.num_pipeline_stages
    dp_world_size = ProcessGroupManager.get_data_parallel_world_size()
    dp_rank = ProcessGroupManager.get_data_parallel_rank()

    data_prefix = class_args["data_prefix"]
    source_tokenizer_name = class_args["source_tokenizer_name"]
    target_mode = class_args["target_mode"]
    compact_vocab_json = class_args.get("compact_vocab_json", None)
    target_tokenizer_name = class_args.get("target_tokenizer_name", args.tokenizer_args.tokenizer_name)
    sequence_length = int(class_args["sequence_length"])
    seed = int(class_args.get("seed", args.random_args.seed))
    eval_steps = int(class_args.get("eval_steps", 4))
    num_workers = int(class_args.get("num_workers", 4))

    split_str = str(class_args.get("split", "99,0.5,0.5"))
    parts = [float(x) for x in split_str.split(",")]
    assert len(parts) == 3, f"split must have 3 comma-separated floats, got {split_str}"
    s_tot = sum(parts)
    p_tr = parts[0] / s_tot
    p_va = parts[1] / s_tot

    train_samples = (
        args.training_parameters.num_training_steps * micro_batch_size * gradient_accumulation_steps * dp_world_size
    )
    eval_interval = args.training_parameters.eval_interval or args.training_parameters.num_training_steps
    val_samples = (
        (args.training_parameters.num_training_steps // max(1, eval_interval) + 2)
        * eval_steps
        * micro_batch_size
        * gradient_accumulation_steps
        * dp_world_size
    )
    test_samples = eval_steps * micro_batch_size * gradient_accumulation_steps * dp_world_size

    common = dict(
        data_prefix=data_prefix,
        source_tokenizer_name=source_tokenizer_name,
        target_mode=target_mode,
        sequence_length=sequence_length,
        compact_vocab_json=compact_vocab_json,
        target_tokenizer_name=target_tokenizer_name,
    )

    train_ds = RetokenizedMegatronDataset(
        **common, num_samples=train_samples, split_range=(0.0, p_tr), seed=seed, sequential=False
    )
    val_ds = RetokenizedMegatronDataset(
        **common, num_samples=val_samples, split_range=(p_tr, p_tr + p_va), seed=seed + 1, sequential=True
    )
    test_ds = RetokenizedMegatronDataset(
        **common, num_samples=test_samples, split_range=(p_tr + p_va, 1.0), seed=seed + 2, sequential=True
    )

    log_rank_0(
        logging.INFO,
        f"> RetokenizedMegatronDataset ({target_mode}, ZERO extra disk): prefix={data_prefix}, "
        f"train_docs={train_ds._n_split_docs:,}, val_docs={val_ds._n_split_docs:,}, seq_len={sequence_length}",
    )

    accelerator = Accelerator.get_accelerator()

    def _make_loader(ds: RetokenizedMegatronDataset, consumed: int):
        dl = ResumableDataLoader(
            ds,
            batch_sampler=MegatronBatchSampler(
                total_samples=len(ds),
                consumed_samples=consumed,
                micro_batch_size=(
                    micro_batch_size if num_pipeline_stages == 1 else micro_batch_size * gradient_accumulation_steps
                ),
                num_replicas=dp_world_size,
                rank=dp_rank,
            ),
            num_workers=0 if accelerator == Accelerator.trainium else num_workers,
            pin_memory=accelerator != Accelerator.trainium,
        )
        return iter(dl)

    return _make_loader(train_ds, consumed_samples), [_make_loader(val_ds, 0)], [_make_loader(test_ds, 0)]
