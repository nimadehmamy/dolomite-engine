# **************************************************
# Flat Memmap Pretraining Dataset (Bytes / Compact-4k / BPE)
# **************************************************

from __future__ import annotations

import logging
import os

import numpy as np
import torch
from torch.utils.data import Dataset

from ..arguments import TrainingArgs
from ..utils import Accelerator, ProcessGroupManager, log_rank_0
from .dataloader import ResumableDataLoader
from .megatron.sampler import MegatronBatchSampler


_DTYPE_MAP = {
    "uint8": np.uint8,
    "uint16": np.uint16,
    "int32": np.int32,
    "int64": np.int64,
}


class FlatMemmapDataset(Dataset):
    """Deterministic, resumable pretraining dataset over flat binary memmap shard(s).

    Compatible with uint8 (raw UTF-8 bytes), uint16 (Compact-4k / GPT-2 BPE), and int32
    (cl100k / Granite BPE) files. Produces {"text": LongTensor[sequence_length + 1]}
    matching MegatronDataset's exact batch format.
    """

    def __init__(
        self,
        paths: list[str] | str,
        sequence_length: int,
        num_samples: int,
        dtype: str = "uint16",
        seed: int = 42,
        sequential: bool = False,
    ) -> None:
        super().__init__()
        if isinstance(paths, str):
            paths = [paths]
        assert len(paths) > 0, "FlatMemmapDataset requires at least one file path"
        assert dtype in _DTYPE_MAP, f"Unsupported dtype {dtype}; choose from {list(_DTYPE_MAP)}"

        self.paths = [os.path.abspath(p) for p in paths]
        for p in self.paths:
            if not os.path.exists(p):
                raise FileNotFoundError(f"FlatMemmapDataset shard not found: {p}")

        self.np_dtype = _DTYPE_MAP[dtype]
        self.sequence_length = int(sequence_length)
        self.num_samples = int(num_samples)
        self.seed = int(seed)
        self.sequential = bool(sequential)

        self._shards = [np.memmap(p, dtype=self.np_dtype, mode="r") for p in self.paths]
        self._cum = np.cumsum([0] + [len(s) for s in self._shards], dtype=np.int64)
        self._total = int(self._cum[-1])
        self._chunk = self.sequence_length + 1
        assert self._total > self._chunk, (
            f"FlatMemmapDataset total length ({self._total}) must exceed sequence_length+1 ({self._chunk})"
        )

    def __len__(self) -> int:
        return self.num_samples

    def _read_slice(self, start: int, length: int) -> np.ndarray:
        shard_idx = int(np.searchsorted(self._cum[1:], start, side="right"))
        local = start - int(self._cum[shard_idx])
        shard = self._shards[shard_idx]
        if local + length <= len(shard):
            return np.asarray(shard[local : local + length], dtype=np.int64)

        parts = [np.asarray(shard[local:], dtype=np.int64)]
        rem = length - len(parts[0])
        cur = shard_idx + 1
        while rem > 0:
            s = self._shards[cur % len(self._shards)]
            take = min(rem, len(s))
            parts.append(np.asarray(s[:take], dtype=np.int64))
            rem -= take
            cur += 1
        return np.concatenate(parts, axis=0)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        max_start = self._total - self._chunk
        if self.sequential:
            start = (idx * self.sequence_length) % max_start
        else:
            # Stateless 64-bit SplitMix hash for deterministic, fast random indexing across workers
            z = (int(idx) + self.seed * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
            z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
            z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
            z = z ^ (z >> 31)
            start = int(z % max_start)

        arr = self._read_slice(start, self._chunk)
        return {"text": torch.from_numpy(arr)}


def get_flat_memmap_dataloaders(
    args: TrainingArgs, consumed_samples: int
) -> tuple[ResumableDataLoader, list[ResumableDataLoader], list[ResumableDataLoader]]:
    assert len(args.datasets) == 1
    class_args = args.datasets[0].class_args

    micro_batch_size = args.training_parameters.micro_batch_size
    gradient_accumulation_steps = args.training_parameters.gradient_accumulation_steps
    num_pipeline_stages = args.distributed_args.num_pipeline_stages
    dp_world_size = ProcessGroupManager.get_data_parallel_world_size()
    dp_rank = ProcessGroupManager.get_data_parallel_rank()

    sequence_length = int(class_args["sequence_length"])
    dtype = class_args.get("dtype", "uint16")
    seed = int(class_args.get("seed", args.random_args.seed))
    eval_steps = int(class_args.get("eval_steps", 2))
    num_workers = int(class_args.get("num_workers", 2))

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

    train_paths = class_args["train_data_path"]
    val_paths = class_args.get("val_data_path", None)
    test_paths = class_args.get("test_data_path", val_paths)

    train_ds = FlatMemmapDataset(
        paths=train_paths,
        sequence_length=sequence_length,
        num_samples=train_samples,
        dtype=dtype,
        seed=seed,
        sequential=False,
    )
    val_ds = (
        FlatMemmapDataset(
            paths=val_paths,
            sequence_length=sequence_length,
            num_samples=val_samples,
            dtype=dtype,
            seed=seed + 1,
            sequential=True,
        )
        if val_paths is not None
        else None
    )
    test_samples = eval_steps * micro_batch_size * gradient_accumulation_steps * dp_world_size
    test_ds = (
        FlatMemmapDataset(
            paths=test_paths,
            sequence_length=sequence_length,
            num_samples=test_samples,
            dtype=dtype,
            seed=seed + 2,
            sequential=True,
        )
        if test_paths is not None
        else None
    )

    log_rank_0(
        logging.INFO,
        f"> FlatMemmapDataset: train_tokens={train_ds._total:,} ({dtype}), seq_len={sequence_length}, "
        f"train_samples={train_samples:,}",
    )

    accelerator = Accelerator.get_accelerator()

    def _make_loader(ds: FlatMemmapDataset | None, consumed: int):
        if ds is None:
            return None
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

    train_dl = _make_loader(train_ds, consumed_samples)
    val_dls = [_make_loader(val_ds, 0)] if val_ds is not None else []
    test_dls = [_make_loader(test_ds, 0)] if test_ds is not None else []
    return train_dl, val_dls, test_dls
