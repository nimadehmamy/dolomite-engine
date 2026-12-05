#!/usr/bin/env python3
"""Generate exact parameter-matched 400M / 32B-token BlueVela YAML configs for Unforgetful.

Matches `configs/learned_tokenizer/` 400M / 32B baselines (`152.0 GB` UTF-8 on BlueVela 4-shard
`cmix` Nemotron-CC + Math blend, 8x H100/H200, FSDP-2, block GC, torch.compile, bf16, WSD cosine):
  - Track A (`bpe_cl100k`, 18L, ~405–406M params, 32.0B cl100k tokens):
      * uf_400M_bpe_cl100k_swa_lstm_W256_32B.yml  (C=512,  S=256, W=256, R=16, LSTM — 16x smaller window)
      * uf_400M_bpe_cl100k_swa_lstm_W512_32B.yml  (C=1024, S=512, W=512, R=16, LSTM — 8x smaller window, 7 chunks)
      * uf_400M_bpe_cl100k_swa_W256_32B.yml       (C=4096, S=4096, W=256, R=0, pure SWA-256 control)
  - Track B (`compact4k`, 23L, ~398.6M params, 45.65B compact4k pieces = 152.0 GB UTF-8):
      * uf_400M_compact4k_swa_lstm_W256_32B.yml   (C=512,  S=256, W=256, R=16, LSTM)
      * uf_400M_compact4k_swa_lstm_W512_32B.yml   (C=1024, S=512, W=512, R=16, LSTM)
"""

from __future__ import annotations

from pathlib import Path
import yaml

OUT_DIR = Path(__file__).resolve().parent

CMIX_SHARDS = [
    0.35, "/proj/dmfexp/datasets-shared/granite-4-cmix-FULL/web-nemotron-cc-hq-p2_0",
    0.35, "/proj/dmfexp/datasets-shared/granite-4-cmix-FULL/web-nemotron-cc-hq-p2_1",
    0.15, "/proj/dmfexp/datasets-shared/granite-4-cmix-FULL/megamath-web-pro_0",
    0.15, "/proj/dmfexp/datasets-shared/granite-4-cmix-FULL/finemath-3plus-rewritten_0",
]
GRANITE_TOK = "/proj/dmfexp/datasets-shared/granite-4-cmix-FULL/tokenizers/granite-4.0-tiktoken"


def make_config(
    *,
    name: str,
    comment: str,
    tokenizer_track: str,
    num_layers: int,
    intermediate_size: int,
    chunk_size: int,
    chunk_stride: int,
    swa_window: int | None,
    n_registers: int,
    memory_type: str,
) -> tuple[str, dict]:
    if tokenizer_track == "bpe_cl100k":
        datasets = [
            {
                "class_name": "MegatronDataset",
                "data_name": "Megatron",
                "data_sampling_ratio": 1,
                "class_args": {
                    "eval_steps": 4,
                    "data_cache_path": f"/proj/dmfexp/nima/.cache/megatron_uf_32B/{name}",
                    "data_path": CMIX_SHARDS,
                    "split": "99,0.5,0.5",
                    "sequence_length": 4096,
                },
            }
        ]
        tokenizer_args = {"tokenizer_name": GRANITE_TOK}
        vocab_size = 100352
        bos_id, eos_id, pad_id = 100257, 100257, 100256
        bytes_per_token = 4.7473
        num_steps = 61070
        warmup_steps = 2000
        decay_steps = 6107
        constant_steps = num_steps - warmup_steps - decay_steps
        mbs, ga = 4, 4  # 8 GPUs * 4 * 4 * 4096 = 524,288 tok/step -> 32.0B tok = 152.0 GB UTF-8
        milestones = [4.0, 8.0, 16.0, 24.0, 31.97]
    elif tokenizer_track == "compact4k":
        datasets = [
            {
                "class_name": "RetokenizedMegatronDataset",
                "data_name": "Retok_compact4k",
                "data_sampling_ratio": 1,
                "class_args": {
                    "data_prefix": CMIX_SHARDS,
                    "source_tokenizer_name": GRANITE_TOK,
                    "target_mode": "compact4k",
                    "split": "99,0.5,0.5",
                    "sequence_length": 4096,
                    "eval_steps": 4,
                    "num_workers": 4,
                    "compact_vocab_json": "tokenizers/compact4k/compact4k_vocab.json",
                },
            }
        ]
        tokenizer_args = {"tokenizer_name": "tokenizers/compact4k"}
        vocab_size = 4096
        bos_id, eos_id, pad_id = 4095, 4095, 4095
        bytes_per_token = 3.326
        num_steps = 58111
        warmup_steps = 2000
        decay_steps = 5811
        constant_steps = num_steps - warmup_steps - decay_steps
        mbs, ga = 4, 6  # 8 GPUs * 4 * 6 * 4096 = 786,432 pcs/step -> 45.65B pcs = 152.0 GB UTF-8 (same global batch as lt_400M_compact4k_conv_s1, lower mbs for chunked BPTT VRAM headroom)
        milestones = [5.71, 11.42, 22.84, 34.26, 45.65]
    else:
        raise ValueError(tokenizer_track)

    save_path = f"/proj/dmfexp/nima/checkpoints/unforgetful_32B/{name}"
    cfg = {
        "datasets": datasets,
        "tokenizer_args": tokenizer_args,
        "model_args": {
            "model_class": "AutoModelForCausalLM",
            "pretrained_config": {
                "model_type": "unforgetful",
                "vocab_size": vocab_size,
                "hidden_size": 1024,
                "num_layers": num_layers,
                "max_position_embeddings": 4096,
                "normalization_function": "rmsnorm",
                "layer_norm_epsilon": 1.0e-05,
                "position_embedding_type": "rope",
                "rope_dim": 64,
                "initializer_range": 0.02,
                "init_method": "normal",
                "tie_word_embeddings": True,
                "bos_token_id": bos_id,
                "eos_token_id": eos_id,
                "pad_token_id": pad_id,
                "bytes_per_token": bytes_per_token,
                "chunk_size": chunk_size,
                "chunk_stride": chunk_stride,
                "swa_window": swa_window,
                "n_registers": n_registers,
                "memory_type": memory_type,
                "gate_bias_init": 1.0,
                "dropout": 0.0,
                "sequence_mixer_blocks": [
                    {
                        "sequence_mixer_type": "softmax_attention",
                        "num_attention_heads": 16,
                        "num_key_value_heads": 16,
                        "add_bias": False,
                    }
                    for _ in range(num_layers)
                ],
                "mlp_blocks": [
                    {
                        "mlp_type": "MLP",
                        "activation_function": "swiglu",
                        "intermediate_size": intermediate_size,
                        "add_bias": False,
                    }
                    for _ in range(num_layers)
                ],
            },
        },
        "tuning_args": {"tuning_method": "pretraining"},
        "save_args": {
            "save_path": save_path,
            "save_interval": 500,
            "max_to_keep": 2,
            "token_milestones_b": milestones,
        },
        "load_args": {"load_path": save_path},
        "logging_args": {
            "log_interval": 10,
            "experiments_tracker_name": "wandb",
            "wandb_args": {
                "project": "unforgetful-400m-32B",
                "name": name,
            },
        },
        "training_parameters": {
            "num_training_steps": num_steps,
            "eval_interval": 2000,
            "eval_during_training": True,
            "micro_batch_size": mbs,
            "gradient_accumulation_steps": ga,
            "gradient_clipping": 1.0,
        },
        "optimizer_args": {
            "class_name": "TorchAdamW",
            "class_args": {
                "lr": 0.001,
                "weight_decay": 0.1,
                "betas": [0.9, 0.95],
                "eps": 1.0e-08,
            },
        },
        "lr_scheduler_args": {
            "lr_decay_style": "cosine",
            "lr_decay_factor": 0.1,
            "num_warmup_steps": warmup_steps,
            "num_constant_steps": constant_steps,
            "num_decay_steps": decay_steps,
        },
        "mixed_precision_args": {"dtype": "bf16"},
        "distributed_args": {
            "fsdp_algorithm": 2,
            "gradient_checkpointing_method": "block",
            "torch_compile": True,
            "stage": 0,
        },
    }
    return comment, cfg


SPECS = [
    dict(
        name="uf_400M_bpe_cl100k_swa_lstm_W256_32B",
        comment=(
            "# Flagship Unforgetful 400M (cl100k, ~406.1M params, 18L): Hybrid SWA-256 + 16 Outer LSTM Registers.\n"
            "# Apples-to-apples vs. lt_400M_bpe_cl100k (404.8M, full 4096 attn, Shared BPB 0.7744, Avg11 49.69, MMLU 26.05).\n"
            "# Active attention window W=256 (16x smaller than 4096); C=512, S=256 (15 chunks/seq); 152.0 GB UTF-8 (32.0B tok)."
        ),
        tokenizer_track="bpe_cl100k",
        num_layers=18,
        intermediate_size=3968,
        chunk_size=512,
        chunk_stride=256,
        swa_window=256,
        n_registers=16,
        memory_type="lstm",
    ),
    dict(
        name="uf_400M_bpe_cl100k_swa_lstm_W512_32B",
        comment=(
            "# Fast Unforgetful 400M (cl100k, ~406.1M params, 18L): Hybrid SWA-512 + 16 Outer LSTM Registers.\n"
            "# Active attention window W=512 (8x smaller than 4096); C=1024, S=512 (only 7 chunks/seq -> high H100 MFU!).\n"
            "# Apples-to-apples vs. lt_400M_bpe_cl100k (404.8M) on 152.0 GB UTF-8 (32.0B cl100k tokens)."
        ),
        tokenizer_track="bpe_cl100k",
        num_layers=18,
        intermediate_size=3968,
        chunk_size=1024,
        chunk_stride=512,
        swa_window=512,
        n_registers=16,
        memory_type="lstm",
    ),
    dict(
        name="uf_400M_bpe_cl100k_swa_W256_32B",
        comment=(
            "# Control Unforgetful 400M (cl100k, ~404.8M params, 18L): Pure Per-Layer SWA-256 (NO registers).\n"
            "# Directly isolates the marginal gain of 16 Outer LSTM Registers over SWA-256 at 400M / 32B scale."
        ),
        tokenizer_track="bpe_cl100k",
        num_layers=18,
        intermediate_size=4096,
        chunk_size=4096,
        chunk_stride=4096,
        swa_window=256,
        n_registers=0,
        memory_type="stateless",
    ),
    dict(
        name="uf_400M_compact4k_swa_lstm_W256_32B",
        comment=(
            "# Cognitive Core Unforgetful 400M (compact4k, ~398.6M params, 23L): Hybrid SWA-256 + 16 Outer LSTM Registers.\n"
            "# Apples-to-apples vs. lt_400M_compact4k_conv_s1 (393.8M, 23L, Wave-1 #1) on 152.0 GB UTF-8 (45.65B pieces)."
        ),
        tokenizer_track="compact4k",
        num_layers=23,
        intermediate_size=4096,
        chunk_size=512,
        chunk_stride=256,
        swa_window=256,
        n_registers=16,
        memory_type="lstm",
    ),
    dict(
        name="uf_400M_compact4k_swa_lstm_W512_32B",
        comment=(
            "# Fast Cognitive Core Unforgetful 400M (compact4k, ~398.6M params, 23L): Hybrid SWA-512 + 16 Outer LSTM Registers.\n"
            "# Active window W=512 (8x smaller than 4096); C=1024, S=512 (7 chunks/seq); 152.0 GB UTF-8 (45.65B pieces)."
        ),
        tokenizer_track="compact4k",
        num_layers=23,
        intermediate_size=4096,
        chunk_size=1024,
        chunk_stride=512,
        swa_window=512,
        n_registers=16,
        memory_type="lstm",
    ),
]


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for sp in SPECS:
        comment, cfg = make_config(**sp)
        out_path = OUT_DIR / f"{sp['name']}.yml"
        body = yaml.safe_dump(cfg, sort_keys=False)
        out_path.write_text(comment + "\n" + body, encoding="utf-8")
        print(f"Wrote {out_path.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
