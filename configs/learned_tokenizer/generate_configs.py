#!/usr/bin/env python3
"""Generate exact parameter-matched (~400M) H100 YAML configs for the Learned-Tokenizer 32B suite.

Target budget (8x H100/H200 default): ~152.0 GB of raw UTF-8 text (~32.0B cl100k tokens) on the
existing BlueVela 4-shard cmix Nemotron-CC + Math blend (ZERO downloads / ZERO extra disk).
Every arm uses:
  - Identical backbone sequence length: 4096 tokens/latents
  - Exact byte-matched total training data (~152.0 GB raw UTF-8) and byte-matched milestones (4/8/16/24/32B cl100k-eq)
  - FSDP-2 (stage 0), block gradient checkpointing, torch.compile=true, bf16
  - W&B logging (`learned-tokenizer-400m-32B`) + `save_interval: 500`, `max_to_keep: 2`, `load_args` auto-resume
  - Exact `bytes_per_token` so W&B & stdout log apple-to-apple `train-bpb` and `val-bpb`!
"""

from __future__ import annotations

from pathlib import Path
import yaml

OUT_DIR = Path(__file__).resolve().parent


def make_backbone_blocks(num_layers: int, hidden_size: int = 1024, intermediate_size: int = 4096, num_heads: int = 16):
    seq_blocks = [
        {
            "sequence_mixer_type": "softmax_attention",
            "num_attention_heads": num_heads,
            "num_key_value_heads": num_heads,
            "add_bias": False,
        }
        for _ in range(num_layers)
    ]
    mlp_blocks = [
        {
            "mlp_type": "MLP",
            "activation_function": "swiglu",
            "intermediate_size": intermediate_size,
            "add_bias": False,
        }
        for _ in range(num_layers)
    ]
    return seq_blocks, mlp_blocks


def build_h100_config(
    name: str,
    comment: str,
    model_cfg: dict,
    tokenizer_name: str,
    dataset_entry: dict,
    micro_batch_size: int,
    grad_accum: int,
    num_steps: int,
    warmup_steps: int,
    decay_steps: int,
    lr: float = 1.0e-3,
    wandb_project: str = "learned-tokenizer-400m-32B",
    token_milestones_b: list[float] | None = None,
    gradient_checkpointing_method: str | None = "block",
    kernels: list[str] | None = None,
    save_root: str = "/proj/dmfexp/nima/checkpoints/learned_tokenizer_32B",
    eval_interval: int = 2000,
    save_interval: int = 500,
    lr_decay_style: str = "cosine",
) -> tuple[str, dict]:
    if token_milestones_b is None:
        token_milestones_b = [4, 8, 16, 24, 32]
    cfg = {
        "datasets": [dataset_entry],
        "tokenizer_args": {
            "tokenizer_name": tokenizer_name,
        },
        "model_args": {
            "model_class": "AutoModelForCausalLM",
            "pretrained_config": model_cfg,
        },
        "tuning_args": {
            "tuning_method": "pretraining",
        },
        "save_args": {
            "save_path": f"{save_root}/{name}",
            "save_interval": save_interval,
            "max_to_keep": 2,
            "token_milestones_b": token_milestones_b,
        },
        "load_args": {
            "load_path": f"{save_root}/{name}",
        },
        "logging_args": {
            "log_interval": 10,
            "experiments_tracker_name": "wandb",
            "wandb_args": {
                "project": wandb_project,
                "name": name,
            },
        },
        "training_parameters": {
            "num_training_steps": num_steps,
            "eval_interval": eval_interval,
            "eval_during_training": True,
            "micro_batch_size": micro_batch_size,
            "gradient_accumulation_steps": grad_accum,
            "gradient_clipping": 1.0,
        },
        "optimizer_args": {
            "class_name": "TorchAdamW",
            "class_args": {
                "lr": lr,
                "weight_decay": 0.1,
                "betas": [0.9, 0.95],
                "eps": 1.0e-8,
            },
        },
        "lr_scheduler_args": {
            "lr_decay_style": lr_decay_style,
            "lr_decay_factor": 0.1,
            "num_warmup_steps": warmup_steps,
            "num_constant_steps": 0 if lr_decay_style == "constant" else max(0, num_steps - warmup_steps - decay_steps),
            "num_decay_steps": 0 if lr_decay_style == "constant" else decay_steps,
        },
        "mixed_precision_args": {
            "dtype": "bf16",
        },
        "distributed_args": {
            "fsdp_algorithm": 2,
            **({"gradient_checkpointing_method": gradient_checkpointing_method} if gradient_checkpointing_method else {}),
            "torch_compile": True,
            "stage": 0,
        },
    }
    if kernels:
        cfg["kernel_args"] = {"kernels": list(kernels)}
    return comment, cfg


def write_yaml(path: Path, comment: str, data: dict) -> None:
    header = "\n".join(f"# {line}" for line in comment.strip().splitlines()) + "\n"
    body = yaml.safe_dump(data, sort_keys=False, default_flow_style=False)
    path.write_text(header + body)
    print(f"Wrote {path.name}")


def main() -> None:
    # Full 4-shard cmix Nemotron-CC + Math blend already on BlueVela's fast dmfexp shared storage
    # (matches cmix_400M_baseline_switch.yml: ~30B+ unique tokens, ZERO downloads & ZERO extra disk!).
    cmix_root = "/proj/dmfexp/datasets-shared/granite-4-cmix-FULL"
    cmix_blend = [
        0.35, f"{cmix_root}/web-nemotron-cc-hq-p2_0",
        0.35, f"{cmix_root}/web-nemotron-cc-hq-p2_1",
        0.15, f"{cmix_root}/megamath-web-pro_0",
        0.15, f"{cmix_root}/finemath-3plus-rewritten_0",
    ]
    granite_tok = f"{cmix_root}/tokenizers/granite-4.0-tiktoken"
    # 32.0B cl100k tokens (~152.0 GB raw UTF-8 text) — exact match to cmix_400M_baseline_switch.yml!
    target_bytes = 152.0e9
    n_gpus = 8

    # Exact bytes_per_token ratios (for apple-to-apple W&B `bpb` logging across all arms)
    BPT_GPT2 = 4.6197
    BPT_CL100K = 4.7473
    BPT_C4K = 3.3260
    BPT_BYTES = 1.0000

    # Exact byte-matched milestones corresponding to [4, 8, 16, 24, 28, 32]B cl100k tokens
    # (= [19.0, 38.0, 76.0, 114.0, 133.0, 152.0] GB raw UTF-8 text; 28B sits right before the final 10% WSD cooldown!)
    def byte_matched_milestones(bpt: float, total_tokens_b: float, include_pre_decay: bool = False) -> list[float]:
        cl100k_milestones = [4.0, 8.0, 16.0, 24.0, 28.0, 32.0] if include_pre_decay else [4.0, 8.0, 16.0, 24.0, 32.0]
        ms = [round(m * BPT_CL100K / bpt, 2) for m in cl100k_milestones]
        ms[-1] = min(ms[-1], round(total_tokens_b - 0.05, 2))
        return ms

    def native_megatron_ds(name: str, seq_len: int) -> dict:
        return {
            "class_name": "MegatronDataset",
            "data_name": "Megatron",
            "data_sampling_ratio": 1,
            "class_args": {
                "eval_steps": 4,
                "data_cache_path": f"/proj/dmfexp/nima/.cache/megatron_lt_32B/{name}",
                "data_path": cmix_blend,
                "split": "99,0.5,0.5",
                "sequence_length": seq_len,
            },
        }

    def retok_ds(target_mode: str, seq_len: int, target_tok: str | None = None, c4k_json: str | None = None) -> dict:
        cargs = {
            "data_prefix": cmix_blend,
            "source_tokenizer_name": granite_tok,
            "target_mode": target_mode,
            "split": "99,0.5,0.5",
            "sequence_length": seq_len,
            "eval_steps": 4,
            "num_workers": 4,
        }
        if c4k_json is not None:
            cargs["compact_vocab_json"] = c4k_json
        if target_tok is not None:
            cargs["target_tokenizer_name"] = target_tok
        return {
            "class_name": "RetokenizedMegatronDataset",
            "data_name": f"Retok_{target_mode}",
            "data_sampling_ratio": 1,
            "class_args": cargs,
        }

    # --- 1) Baseline #0a: GPT-2 50k BPE (403.9M params, 21L) ---
    sm, mlp = make_backbone_blocks(21)
    m_gpt2 = {
        "model_type": "gpt_base",
        "vocab_size": 50304,
        "hidden_size": 1024,
        "num_layers": 21,
        "max_position_embeddings": 4096,
        "normalization_function": "rmsnorm",
        "layer_norm_epsilon": 1.0e-5,
        "position_embedding_type": "rope",
        "rope_dim": 64,
        "initializer_range": 0.02,
        "init_method": "normal",
        "tie_word_embeddings": True,
        "num_iterations": 0,
        "num_pre_layers": 0,
        "num_post_layers": 0,
        "bos_token_id": 50256,
        "eos_token_id": 50256,
        "pad_token_id": 50256,
        "bytes_per_token": BPT_GPT2,
        "sequence_mixer_blocks": sm,
        "mlp_blocks": mlp,
    }
    steps_gpt2 = int(round(target_bytes / (n_gpus * 8 * 2 * 4096 * BPT_GPT2)))
    write_yaml(
        OUT_DIR / "lt_400M_bpe_gpt2.yml",
        *build_h100_config(
            name="lt_400M_bpe_gpt2",
            comment=(
                "Baseline #0a: Standard Dense GPT-2 50k BPE (403.88M total: 51.51M emb + 352.36M 21L backbone).\n"
                "ZERO-DISK on-the-fly retokenization from BlueVela 4-shard cmix Nemotron-CC + Math blend.\n"
                f"8x GPU: mbs=8 x ga=2 x 4096 tok = 524,288 tok/step (2.42 MB/step) x {steps_gpt2} steps = 152.0 GB UTF-8 (~32.0B cl100k-eq)."
            ),
            model_cfg=m_gpt2,
            tokenizer_name="tokenizers/gpt2",
            dataset_entry=retok_ds("hf_tokenizer", seq_len=4096, target_tok="tokenizers/gpt2"),
            micro_batch_size=8,
            grad_accum=2,
            num_steps=steps_gpt2,
            warmup_steps=2000,
            decay_steps=max(2000, steps_gpt2 // 10),
            token_milestones_b=byte_matched_milestones(BPT_GPT2, steps_gpt2 * n_gpus * 8 * 2 * 4096 / 1e9),
        ),
    )

    # --- 2) Baseline #0b: cl100k / Granite 100k BPE (404.8M params, 18L) ---
    sm, mlp = make_backbone_blocks(18)
    m_cl100k = {
        "model_type": "gpt_base",
        "vocab_size": 100352,
        "hidden_size": 1024,
        "num_layers": 18,
        "max_position_embeddings": 4096,
        "normalization_function": "rmsnorm",
        "layer_norm_epsilon": 1.0e-5,
        "position_embedding_type": "rope",
        "rope_dim": 64,
        "initializer_range": 0.02,
        "init_method": "normal",
        "tie_word_embeddings": True,
        "num_iterations": 0,
        "num_pre_layers": 0,
        "num_post_layers": 0,
        "bos_token_id": 100257,
        "eos_token_id": 100257,
        "pad_token_id": 100256,
        "bytes_per_token": BPT_CL100K,
        "sequence_mixer_blocks": sm,
        "mlp_blocks": mlp,
    }
    steps_cl100k = int(round(target_bytes / (n_gpus * 4 * 4 * 4096 * BPT_CL100K)))
    write_yaml(
        OUT_DIR / "lt_400M_bpe_cl100k.yml",
        *build_h100_config(
            name="lt_400M_bpe_cl100k",
            comment=(
                "Baseline #0b (Wave 1 Anchor): Standard Dense cl100k/Granite 100k BPE (404.79M total: 102.76M emb + 302.03M 18L backbone).\n"
                "Native MegatronDataset directly on BlueVela 4-shard cmix Nemotron-CC + Math blend (ZERO extra disk).\n"
                f"8x GPU: mbs=4 x ga=4 x 4096 tok = 524,288 tok/step (2.49 MB/step) x {steps_cl100k} steps = 152.0 GB UTF-8 (32.0B cl100k tok)."
            ),
            model_cfg=m_cl100k,
            tokenizer_name=granite_tok,
            dataset_entry=native_megatron_ds("lt_400M_bpe_cl100k", seq_len=4096),
            micro_batch_size=4,
            grad_accum=4,
            num_steps=steps_cl100k,
            warmup_steps=2000,
            decay_steps=max(2000, steps_cl100k // 10),
            token_milestones_b=byte_matched_milestones(BPT_CL100K, steps_cl100k * n_gpus * 4 * 4 * 4096 / 1e9),
        ),
    )

    # --- 3) Winner #1: Compact-4k + Pure Causal Conv1D (s=1, 393.8M params, 23L) ---
    sm, mlp = make_backbone_blocks(23)
    m_c4k_conv = {
        "model_type": "learned_tokenizer",
        "vocab_size": 4096,
        "d_local": 512,
        "hidden_size": 1024,
        "num_layers": 23,
        "max_position_embeddings": 4096,
        "normalization_function": "rmsnorm",
        "layer_norm_epsilon": 1.0e-5,
        "position_embedding_type": "rope",
        "rope_dim": 64,
        "initializer_range": 0.02,
        "init_method": "normal",
        "tie_word_embeddings": True,
        "bos_token_id": 4095,
        "eos_token_id": 4095,
        "pad_token_id": 4095,
        "strides": [1],
        "block_type": "conv",
        "enc_pre_layers": 2,
        "dec_post_layers": 1,
        "res_kernel_size": 5,
        "bytes_per_token": BPT_C4K,
        "sequence_mixer_blocks": sm,
        "mlp_blocks": mlp,
    }
    steps_c4k_conv = int(round(target_bytes / (n_gpus * 8 * 3 * 4096 * BPT_C4K)))
    c4k_milestones = byte_matched_milestones(BPT_C4K, steps_c4k_conv * n_gpus * 8 * 3 * 4096 / 1e9)
    write_yaml(
        OUT_DIR / "lt_400M_compact4k_conv_s1.yml",
        *build_h100_config(
            name="lt_400M_compact4k_conv_s1",
            comment=(
                "Winner #1 (Wave 1 Best BPC + Tiny Vocab): Compact-4k Pure Causal Conv1D k=5, s=1 (393.80M total: 2.10M emb + 5.78M conv + 385.92M 23L backbone).\n"
                "ZERO-DISK on-the-fly lossless LUT retokenization from BlueVela 4-shard cmix Nemotron-CC + Math blend.\n"
                f"8x GPU: mbs=8 x ga=3 x 4096 pcs = 786,432 pcs/step (2.62 MB/step) x {steps_c4k_conv} steps = 152.0 GB UTF-8 (~32.0B cl100k-eq)."
            ),
            model_cfg=m_c4k_conv,
            tokenizer_name="tokenizers/compact4k",
            dataset_entry=retok_ds("compact4k", seq_len=4096, c4k_json="tokenizers/compact4k/compact4k_vocab.json"),
            micro_batch_size=8,
            grad_accum=3,
            num_steps=steps_c4k_conv,
            warmup_steps=2000,
            decay_steps=max(2000, steps_c4k_conv // 10),
            token_milestones_b=c4k_milestones,
        ),
    )

    # --- 3b) Optional Arm #1b: Compact-4k + LocalAttn W=4 (s=1, 398.7M params, 23L) ---
    m_c4k_w4 = dict(m_c4k_conv, block_type="attn", local_n_heads=8, local_window_size=4)
    write_yaml(
        OUT_DIR / "lt_400M_compact4k_w4_s1.yml",
        *build_h100_config(
            name="lt_400M_compact4k_w4_s1",
            comment=(
                "Winner #1b (Local-Attn Alternative): Compact-4k Block-Local Causal Attention W=4, s=1 (398.71M total: 2.10M emb + 10.69M local-attn + 385.92M 23L backbone).\n"
                "ZERO-DISK on-the-fly lossless LUT retokenization from BlueVela 4-shard cmix Nemotron-CC + Math blend.\n"
                f"8x GPU: mbs=8 x ga=3 x 4096 pcs = 786,432 pcs/step (2.62 MB/step) x {steps_c4k_conv} steps = 152.0 GB UTF-8 (~32.0B cl100k-eq)."
            ),
            model_cfg=m_c4k_w4,
            tokenizer_name="tokenizers/compact4k",
            dataset_entry=retok_ds("compact4k", seq_len=4096, c4k_json="tokenizers/compact4k/compact4k_vocab.json"),
            micro_batch_size=8,
            grad_accum=3,
            num_steps=steps_c4k_conv,
            warmup_steps=2000,
            decay_steps=max(2000, steps_c4k_conv // 10),
            token_milestones_b=c4k_milestones,
        ),
    )

    # --- 4) Winner #2: Compact-4k + Stride-2 Hybrid U-Net (395.0M params, 22L, 6.65 B/latent!) ---
    sm, mlp = make_backbone_blocks(22)
    m_c4k_s2 = {
        "model_type": "learned_tokenizer",
        "vocab_size": 4096,
        "d_local": 512,
        "hidden_size": 1024,
        "num_layers": 22,
        "max_position_embeddings": 4096,
        "normalization_function": "rmsnorm",
        "layer_norm_epsilon": 1.0e-5,
        "position_embedding_type": "rope",
        "rope_dim": 64,
        "initializer_range": 0.02,
        "init_method": "normal",
        "tie_word_embeddings": True,
        "bos_token_id": 4095,
        "eos_token_id": 4095,
        "pad_token_id": 4095,
        "strides": [2],
        "stage_kernels": [4],
        "block_type": "hybrid",
        "enc_pre_layers": 2,
        "stage_post_layers": 1,
        "dec_post_layers": 2,
        "res_kernel_size": 5,
        "local_n_heads": 8,
        "local_window_size": 16,
        "use_conv_stride": True,
        "direct_input_concat": True,
        "use_unet_skips": True,
        "bytes_per_token": BPT_C4K,
        "sequence_mixer_blocks": sm,
        "mlp_blocks": mlp,
    }
    steps_c4k_s2 = int(round(target_bytes / (n_gpus * 6 * 2 * 8192 * BPT_C4K)))
    write_yaml(
        OUT_DIR / "lt_400M_compact4k_s2_hybrid.yml",
        *build_h100_config(
            name="lt_400M_compact4k_s2_hybrid",
            comment=(
                "Winner #2 (Wave 1 Context Compression): Compact-4k Stride-2 Hybrid U-Net (394.99M total: 2.10M emb + 23.75M tok/detok + 369.14M 22L backbone).\n"
                "~6.65 bytes/latent (1.40x KV-cache compression vs cl100k)! 8192 pcs -> 4096 backbone latents (~27.3 KB/seq).\n"
                "ZERO-DISK on-the-fly lossless LUT retokenization from BlueVela 4-shard cmix Nemotron-CC + Math blend.\n"
                f"8x GPU: mbs=6 x ga=2 x 8192 pcs = 786,432 pcs/step (2.62 MB/step) x {steps_c4k_s2} steps = 152.0 GB UTF-8 (~32.0B cl100k-eq)."
            ),
            model_cfg=m_c4k_s2,
            tokenizer_name="tokenizers/compact4k",
            dataset_entry=retok_ds("compact4k", seq_len=8192, c4k_json="tokenizers/compact4k/compact4k_vocab.json"),
            micro_batch_size=6,
            grad_accum=2,
            num_steps=steps_c4k_s2,
            warmup_steps=2000,
            decay_steps=max(2000, steps_c4k_s2 // 10),
            token_milestones_b=c4k_milestones,
        ),
    )

    # Dedicated clean 8-GPU 32B copy (preserves existing 4-GPU 16B checkpoint at lt_400M_compact4k_s2_hybrid)
    write_yaml(
        OUT_DIR / "lt_400M_compact4k_s2_hybrid_8g32B.yml",
        *build_h100_config(
            name="lt_400M_compact4k_s2_hybrid_8g32B",
            comment=(
                "Winner #2 (Full 8-GPU 32B Clean Run): Compact-4k Stride-2 Hybrid U-Net (394.99M, 22L, 6.65 B/latent = 1.40x KV compression).\n"
                "Separate save_path & W&B run name so the completed 4-GPU 16B checkpoint is preserved.\n"
                f"8x GPU: mbs=6 x ga=2 x 8192 pcs = 786,432 pcs/step (2.62 MB/step) x {steps_c4k_s2} steps = 152.0 GB UTF-8 (~32.0B cl100k-eq)."
            ),
            model_cfg=m_c4k_s2,
            tokenizer_name="tokenizers/compact4k",
            dataset_entry=retok_ds("compact4k", seq_len=8192, c4k_json="tokenizers/compact4k/compact4k_vocab.json"),
            micro_batch_size=6,
            grad_accum=2,
            num_steps=steps_c4k_s2,
            warmup_steps=2000,
            decay_steps=max(2000, steps_c4k_s2 // 10),
            token_milestones_b=c4k_milestones,
        ),
    )

    # --- 4b) Pyramid #1 (Continuous 4x Inference Speedup): Compact-4k 2-Stage Pyramid s=(2,2) (395.4M, 21L, 13.3 B/latent!) ---
    # 8 GPUs * mbs=3 * ga=2 * 16384 pcs (=4096 backbone latents! 2.8x KV-cache compression vs cl100k!) = 786,432 pcs/step = 2.62 MB/step
    sm, mlp = make_backbone_blocks(21)
    m_c4k_s4_cont = {
        "model_type": "learned_tokenizer",
        "vocab_size": 4096,
        "d_local": 512,
        "hidden_size": 1024,
        "num_layers": 21,
        "max_position_embeddings": 4096,
        "normalization_function": "rmsnorm",
        "layer_norm_epsilon": 1.0e-5,
        "position_embedding_type": "rope",
        "rope_dim": 64,
        "initializer_range": 0.02,
        "init_method": "normal",
        "tie_word_embeddings": True,
        "bos_token_id": 4095,
        "eos_token_id": 4095,
        "pad_token_id": 4095,
        "strides": [2, 2],
        "stage_kernels": [4, 4],
        "block_type": "hybrid",
        "enc_pre_layers": 2,
        "stage_post_layers": 1,
        "dec_post_layers": 2,
        "res_kernel_size": 5,
        "local_n_heads": 8,
        "local_window_size": 16,
        "use_conv_stride": True,
        "direct_input_concat": True,
        "use_unet_skips": True,
        "bytes_per_token": BPT_C4K,
        "sequence_mixer_blocks": sm,
        "mlp_blocks": mlp,
    }
    steps_c4k_s4 = int(round(target_bytes / (n_gpus * 3 * 2 * 16384 * BPT_C4K)))
    write_yaml(
        OUT_DIR / "lt_400M_compact4k_s4_pyramid.yml",
        *build_h100_config(
            name="lt_400M_compact4k_s4_pyramid",
            comment=(
                "Pyramid #1 (Continuous 4x Latent Inference Speedup): Compact-4k 2-Stage Continuous Pyramid s=(2,2) (395.40M total: 2.10M emb + 40.94M pyramid + 352.36M 21L backbone).\n"
                "~13.30 bytes/latent (2.80x KV-cache & backbone compression vs cl100k BPE)! 16,384 pcs -> 4,096 latents (~54.5 KB/seq!).\n"
                f"8x GPU: mbs=3 x ga=2 x 16384 pcs = 786,432 pcs/step (2.62 MB/step) x {steps_c4k_s4} steps = 152.0 GB UTF-8 (~32B BPE tok)."
            ),
            model_cfg=m_c4k_s4_cont,
            tokenizer_name="tokenizers/compact4k",
            dataset_entry=retok_ds("compact4k", seq_len=16384, c4k_json="tokenizers/compact4k/compact4k_vocab.json"),
            micro_batch_size=3,
            grad_accum=2,
            num_steps=steps_c4k_s4,
            warmup_steps=2000,
            decay_steps=max(2000, steps_c4k_s4 // 10),
            token_milestones_b=c4k_milestones,
        ),
    )

    # Dedicated clean 8-GPU 32B copy (preserves existing 4-GPU 16B checkpoint at lt_400M_compact4k_s4_pyramid)
    write_yaml(
        OUT_DIR / "lt_400M_compact4k_s4_pyramid_8g32B.yml",
        *build_h100_config(
            name="lt_400M_compact4k_s4_pyramid_8g32B",
            comment=(
                "Pyramid #1 (Full 8-GPU 32B Clean Run): Compact-4k 2-Stage Continuous Pyramid s=(2,2) (395.40M, 21L, 13.30 B/latent = 2.80x KV compression).\n"
                "Separate save_path & W&B run name for exact 32B head-to-head vs 8-GPU FSQ-16k pyramid while preserving the 4-GPU 16B checkpoint.\n"
                f"8x GPU: mbs=3 x ga=2 x 16384 pcs = 786,432 pcs/step (2.62 MB/step) x {steps_c4k_s4} steps = 152.0 GB UTF-8 (~32.0B cl100k-eq)."
            ),
            model_cfg=m_c4k_s4_cont,
            tokenizer_name="tokenizers/compact4k",
            dataset_entry=retok_ds("compact4k", seq_len=16384, c4k_json="tokenizers/compact4k/compact4k_vocab.json"),
            micro_batch_size=3,
            grad_accum=2,
            num_steps=steps_c4k_s4,
            warmup_steps=2000,
            decay_steps=max(2000, steps_c4k_s4 // 10),
            token_milestones_b=c4k_milestones,
        ),
    )

    # --- 4c) Pyramid #2 (High-Codebook FSQ 4x Inference Speedup): Compact-4k 2-Stage FSQ-16k Pyramid s=(2,2) (405.9M, 20L) ---
    sm, mlp = make_backbone_blocks(20)
    m_c4k_s4_fsq = {
        "model_type": "learned_tokenizer",
        "vocab_size": 4096,
        "d_local": 512,
        "hidden_size": 1024,
        "num_layers": 20,
        "max_position_embeddings": 4096,
        "normalization_function": "rmsnorm",
        "layer_norm_epsilon": 1.0e-5,
        "position_embedding_type": "rope",
        "rope_dim": 64,
        "initializer_range": 0.02,
        "init_method": "normal",
        "tie_word_embeddings": True,
        "bos_token_id": 4095,
        "eos_token_id": 4095,
        "pad_token_id": 4095,
        "strides": [2, 2],
        "stage_kernels": [4, 4],
        "block_type": "hybrid",
        "enc_pre_layers": 2,
        "stage_post_layers": 1,
        "dec_post_layers": 2,
        "res_kernel_size": 5,
        "local_n_heads": 8,
        "local_window_size": 16,
        "use_conv_stride": True,
        "direct_input_concat": False,
        "use_unet_skips": True,
        "fsq_levels": [8, 8, 8, 8, 4],
        "fsq_alpha": 0.05,
        "bytes_per_token": BPT_C4K,
        "sequence_mixer_blocks": sm,
        "mlp_blocks": mlp,
    }
    write_yaml(
        OUT_DIR / "lt_400M_compact4k_s4_fsq16k_pyramid.yml",
        *build_h100_config(
            name="lt_400M_compact4k_s4_fsq16k_pyramid",
            comment=(
                "Pyramid #2 (High-Codebook FSQ 4x Inference Speedup): Compact-4k 2-Stage FSQ-16k Pyramid s=(2,2) (405.90M total: 2.10M emb + 68.22M pyramid+FSQ16k + 335.58M 20L backbone).\n"
                "16,384 discrete codes per level (levels=[8,8,8,8,4], fsq_alpha=0.05 anti-collapse) -> ~13.30 bytes/latent (2.80x KV-cache compression vs cl100k!).\n"
                f"8x GPU: mbs=3 x ga=2 x 16384 pcs = 786,432 pcs/step (2.62 MB/step) x {steps_c4k_s4} steps = 152.0 GB UTF-8 (~32B BPE tok)."
            ),
            model_cfg=m_c4k_s4_fsq,
            tokenizer_name="tokenizers/compact4k",
            dataset_entry=retok_ds("compact4k", seq_len=16384, c4k_json="tokenizers/compact4k/compact4k_vocab.json"),
            micro_batch_size=3,
            grad_accum=2,
            num_steps=steps_c4k_s4,
            warmup_steps=2000,
            decay_steps=max(2000, steps_c4k_s4 // 10),
            token_milestones_b=c4k_milestones,
        ),
    )

    # --- 5) Winner #3: Pure UTF-8 Byte 2-Stage Hybrid U-Net s=(2,2) (398.2M params, 21L, V=256) ---
    sm, mlp = make_backbone_blocks(21)
    m_byte_s4 = {
        "model_type": "learned_tokenizer",
        "vocab_size": 256,
        "d_local": 512,
        "hidden_size": 1024,
        "num_layers": 21,
        "max_position_embeddings": 4096,
        "normalization_function": "rmsnorm",
        "layer_norm_epsilon": 1.0e-5,
        "position_embedding_type": "rope",
        "rope_dim": 64,
        "initializer_range": 0.02,
        "init_method": "normal",
        "tie_word_embeddings": True,
        "bos_token_id": 0,
        "eos_token_id": 0,
        "pad_token_id": 0,
        "strides": [2, 2],
        "stage_kernels": [4, 4],
        "block_type": "hybrid",
        "enc_pre_layers": 2,
        "stage_post_layers": 1,
        "dec_post_layers": 4,
        "res_kernel_size": 5,
        "local_n_heads": 8,
        "local_window_size": 16,
        "use_conv_stride": True,
        "direct_input_concat": True,
        "use_unet_skips": True,
        "bytes_per_token": BPT_BYTES,
        "sequence_mixer_blocks": sm,
        "mlp_blocks": mlp,
    }
    steps_byte_s4 = int(round(target_bytes / (n_gpus * 4 * 4 * 16384 * BPT_BYTES)))
    write_yaml(
        OUT_DIR / "lt_400M_byte_s4_hybrid_unet.yml",
        *build_h100_config(
            name="lt_400M_byte_s4_hybrid_unet",
            comment=(
                "Winner #3 (Wave 2 Tokenizer-Free Universal UTF-8 / Multimodal): Pure Byte 2-Stage Hybrid s=(2,2) U-Net (398.22M total: 0.13M emb + 45.72M U-Net + 352.36M 21L backbone).\n"
                "16,384 raw bytes -> 4096 backbone latents (4.00 B/latent, identical 352M backbone to GPT-2 BPE!).\n"
                "ZERO-DISK on-the-fly lossless byte decoding from BlueVela 4-shard cmix Nemotron-CC + Math blend.\n"
                f"8x GPU: mbs=4 x ga=4 x 16384 bytes = 2.10 MB/step x {steps_byte_s4} steps = 152.0 GB UTF-8 (~32.0B cl100k-eq)."
            ),
            model_cfg=m_byte_s4,
            tokenizer_name="tokenizers/utf8_bytes",
            dataset_entry=retok_ds("bytes", seq_len=16384),
            micro_batch_size=4,
            grad_accum=4,
            num_steps=steps_byte_s4,
            warmup_steps=2000,
            decay_steps=max(2000, steps_byte_s4 // 10),
            token_milestones_b=byte_matched_milestones(BPT_BYTES, steps_byte_s4 * n_gpus * 4 * 4 * 16384 / 1e9),
        ),
    )

    # =========================================================================
    # WAVE 3: Heavy Local-Decoder Context Compression & Main Paper Baselines
    # Every Wave 3 arm saves a pre-decay 28B WSD milestone (before the 10% cooldown)
    # so any winning arm can be seamlessly extended to 64B/100B+ at full peak LR!
    # =========================================================================
    c4k_ms_wsd = byte_matched_milestones(BPT_C4K, steps_c4k_s2 * n_gpus * 6 * 2 * 8192 / 1e9, include_pre_decay=True)
    cl100k_ms_wsd = byte_matched_milestones(BPT_CL100K, steps_cl100k * n_gpus * 4 * 4 * 4096 / 1e9, include_pre_decay=True)

    # --- W3-1) Compact-4k s=2 Heavy Local Decoder (dec_post_layers=6, 22L backbone, 404.57M) ---
    sm, mlp = make_backbone_blocks(22)
    m_c4k_s2_hd = dict(m_c4k_s2, num_layers=22, dec_post_layers=6, sequence_mixer_blocks=sm, mlp_blocks=mlp)
    write_yaml(
        OUT_DIR / "lt_400M_compact4k_s2_heavydec_32B.yml",
        *build_h100_config(
            name="lt_400M_compact4k_s2_heavydec_32B",
            comment=(
                "Wave 3 Heavy-Decoder Context Compression: Compact-4k Stride-2 Hybrid U-Net with dec_post_layers=6 (22L backbone, 404.57M).\n"
                "Tests whether deeper local intra-chunk decoding closes the s=2 compression gap at 1.37x KV-cache compression!\n"
                f"8x GPU: mbs=6 x ga=2 x 8192 pcs = 786,432 pcs/step x {steps_c4k_s2} steps = 152.0 GB UTF-8 (32B cl100k-eq, WSD 28B pre-decay milestone)."
            ),
            model_cfg=m_c4k_s2_hd,
            tokenizer_name="tokenizers/compact4k",
            dataset_entry=retok_ds("compact4k", seq_len=8192, c4k_json="tokenizers/compact4k/compact4k_vocab.json"),
            micro_batch_size=6,
            grad_accum=2,
            num_steps=steps_c4k_s2,
            warmup_steps=2000,
            decay_steps=max(2000, steps_c4k_s2 // 10),
            token_milestones_b=c4k_ms_wsd,
        ),
    )

    # --- W3-2) Compact-4k s=(2,2) Heavy Local Decoder (dec_post_layers=6, stage_post_layers=2, 19L backbone, ~395M) ---
    sm, mlp = make_backbone_blocks(19)
    m_c4k_s4_hd = dict(
        m_c4k_s4_cont,
        num_layers=19,
        stage_post_layers=2,
        dec_post_layers=6,
        sequence_mixer_blocks=sm,
        mlp_blocks=mlp,
    )
    write_yaml(
        OUT_DIR / "lt_400M_compact4k_s4_heavydec_32B.yml",
        *build_h100_config(
            name="lt_400M_compact4k_s4_heavydec_32B",
            comment=(
                "Wave 3 Heavy-Decoder Pyramid: Compact-4k 2-Stage Pyramid s=(2,2) with dec_post_layers=6, stage_post_layers=2 (19L backbone, ~395M).\n"
                "2.73x KV-cache compression vs cl100k (~12.0 B/latent on cmix) with 3x deeper local decoder than Wave 1!\n"
                f"8x GPU: mbs=3 x ga=2 x 16384 pcs = 786,432 pcs/step x {steps_c4k_s4} steps = 152.0 GB UTF-8 (32B cl100k-eq, WSD 28B pre-decay milestone)."
            ),
            model_cfg=m_c4k_s4_hd,
            tokenizer_name="tokenizers/compact4k",
            dataset_entry=retok_ds("compact4k", seq_len=16384, c4k_json="tokenizers/compact4k/compact4k_vocab.json"),
            micro_batch_size=3,
            grad_accum=2,
            num_steps=steps_c4k_s4,
            warmup_steps=2000,
            decay_steps=max(2000, steps_c4k_s4 // 10),
            token_milestones_b=c4k_ms_wsd,
        ),
    )

    # --- W3-3) Pure UTF-8 Byte 3-Stage s=(2,2,2)=8 Heavy-Decoder Pyramid (V=256, 8.0 B/latent = 1.81x KV compression!) ---
    sm, mlp = make_backbone_blocks(20)
    m_byte_s8_hd = dict(
        m_byte_s4,
        num_layers=20,
        strides=[2, 2, 2],
        stage_kernels=[4, 4, 4],
        stage_post_layers=1,
        dec_post_layers=6,
        sequence_mixer_blocks=sm,
        mlp_blocks=mlp,
    )
    steps_byte_s8 = int(round(target_bytes / (n_gpus * 2 * 4 * 32768 * BPT_BYTES)))
    byte_s8_ms_wsd = byte_matched_milestones(BPT_BYTES, steps_byte_s8 * n_gpus * 2 * 4 * 32768 / 1e9, include_pre_decay=True)
    write_yaml(
        OUT_DIR / "lt_400M_byte_s8_heavydec_32B.yml",
        *build_h100_config(
            name="lt_400M_byte_s8_heavydec_32B",
            comment=(
                "Wave 3 Pure-Byte Compression: 3-Stage UTF-8 Byte Pyramid s=(2,2,2)=8 with dec_post_layers=6 (V=256, 20L backbone, 403.68M).\n"
                "32,768 raw bytes -> 4,096 backbone latents (8.00 B/latent = 1.81x SMALLER KV cache than cl100k with ZERO tokenizer!).\n"
                f"8x GPU: mbs=2 x ga=4 x 32768 bytes = 2.10 MB/step x {steps_byte_s8} steps = 152.0 GB UTF-8 (32B cl100k-eq, WSD 28B pre-decay milestone)."
            ),
            model_cfg=m_byte_s8_hd,
            tokenizer_name="tokenizers/utf8_bytes",
            dataset_entry=retok_ds("bytes", seq_len=32768),
            micro_batch_size=2,
            grad_accum=4,
            num_steps=steps_byte_s8,
            warmup_steps=2000,
            decay_steps=max(2000, steps_byte_s8 // 10),
            token_milestones_b=byte_s8_ms_wsd,
        ),
    )

    # --- W3-4) Main Control Baseline A: Factorized cl100k BPE (d_local=512, NO conv, s=1, 21L backbone, ~405M) ---
    sm, mlp = make_backbone_blocks(21)
    m_cl100k_fact = {
        "model_type": "learned_tokenizer",
        "vocab_size": 100352,
        "d_local": 512,
        "hidden_size": 1024,
        "num_layers": 21,
        "max_position_embeddings": 4096,
        "normalization_function": "rmsnorm",
        "layer_norm_epsilon": 1.0e-5,
        "position_embedding_type": "rope",
        "rope_dim": 64,
        "initializer_range": 0.02,
        "init_method": "normal",
        "tie_word_embeddings": True,
        "bos_token_id": 100257,
        "eos_token_id": 100257,
        "pad_token_id": 100256,
        "strides": [1],
        "block_type": "conv",
        "enc_pre_layers": 0,
        "dec_post_layers": 0,
        "bytes_per_token": BPT_CL100K,
        "sequence_mixer_blocks": sm,
        "mlp_blocks": mlp,
    }
    write_yaml(
        OUT_DIR / "lt_400M_bpe_cl100k_factorized_32B.yml",
        *build_h100_config(
            name="lt_400M_bpe_cl100k_factorized_32B",
            comment=(
                "Wave 3 Control Baseline A: Factorized cl100k 100k BPE (d_local=512, NO local conv/attn, 21L backbone, ~405M).\n"
                "Critical ablation isolating freed-backbone-layers (51M emb + 21L) vs our Compact-4k + causal conv tokenizer!\n"
                f"8x GPU: mbs=4 x ga=4 x 4096 tok = 524,288 tok/step x {steps_cl100k} steps = 152.0 GB UTF-8 (32B cl100k, WSD 28B pre-decay milestone)."
            ),
            model_cfg=m_cl100k_fact,
            tokenizer_name=granite_tok,
            dataset_entry=native_megatron_ds("lt_400M_bpe_cl100k_factorized_32B", seq_len=4096),
            micro_batch_size=4,
            grad_accum=4,
            num_steps=steps_cl100k,
            warmup_steps=2000,
            decay_steps=max(2000, steps_cl100k // 10),
            token_milestones_b=cl100k_ms_wsd,
        ),
    )

    # --- W3-5) Pure Context-Compression on cl100k BPE: s=2 Heavy-Decoder (8.82 B/latent = 2.00x KV compression!) ---
    sm, mlp = make_backbone_blocks(19)
    m_cl100k_s2_hd = {
        "model_type": "learned_tokenizer",
        "vocab_size": 100352,
        "d_local": 512,
        "hidden_size": 1024,
        "num_layers": 19,
        "max_position_embeddings": 4096,
        "normalization_function": "rmsnorm",
        "layer_norm_epsilon": 1.0e-5,
        "position_embedding_type": "rope",
        "rope_dim": 64,
        "initializer_range": 0.02,
        "init_method": "normal",
        "tie_word_embeddings": True,
        "bos_token_id": 100257,
        "eos_token_id": 100257,
        "pad_token_id": 100256,
        "strides": [2],
        "stage_kernels": [4],
        "block_type": "hybrid",
        "enc_pre_layers": 2,
        "stage_post_layers": 1,
        "dec_post_layers": 6,
        "res_kernel_size": 5,
        "local_n_heads": 8,
        "local_window_size": 16,
        "use_conv_stride": True,
        "direct_input_concat": True,
        "use_unet_skips": True,
        "bytes_per_token": BPT_CL100K,
        "sequence_mixer_blocks": sm,
        "mlp_blocks": mlp,
    }
    write_yaml(
        OUT_DIR / "lt_400M_bpe_cl100k_s2_heavydec_32B.yml",
        *build_h100_config(
            name="lt_400M_bpe_cl100k_s2_heavydec_32B",
            comment=(
                "Wave 3 Pure BPE Context Compression: cl100k 100k BPE + Stride-2 Heavy-Decoder Hybrid U-Net (dec_post_layers=6, 19L backbone, ~407M).\n"
                "8,192 cl100k tokens -> 4,096 backbone latents (8.82 B/latent = 2.00x KV-cache compression directly on standard BPE!).\n"
                f"8x GPU: mbs=2 x ga=4 x 8192 tok = 524,288 tok/step x {steps_cl100k} steps = 152.0 GB UTF-8 (32B cl100k, WSD 28B pre-decay milestone)."
            ),
            model_cfg=m_cl100k_s2_hd,
            tokenizer_name=granite_tok,
            dataset_entry=native_megatron_ds("lt_400M_bpe_cl100k_s2_heavydec_32B", seq_len=8192),
            micro_batch_size=2,
            grad_accum=4,
            num_steps=steps_cl100k,
            warmup_steps=2000,
            decay_steps=max(2000, steps_cl100k // 10),
            token_milestones_b=cl100k_ms_wsd,
        ),
    )

    # =========================================================================
    # WAVE 4: Improved Slim-Width (512->512->768) & Pure-Discrete Contrastive FSQ-16k Pyramids
    # Incorporates P6000 + 135M FineWeb-Edu dim-growth findings (512->512->768 beats 512->768->1024
    # & 512->768->768 while cutting backbone KV width 25% and freeing +14M backbone params) AND
    # 4090 anti-collapse sweep (pure-discrete fsq_alpha=0.0 + contrastive_weight=0.2, -0.062 BPB!).
    # =========================================================================

    # --- W4-1) Pure-Discrete Contrastive FSQ-16k Heavy-Decoder Slim-768 Pyramid (36L d=768, 397.65M) ---
    sm36, mlp36 = make_backbone_blocks(36, hidden_size=768, intermediate_size=3072, num_heads=12)
    m_c4k_s4_fsq_con_hd = dict(
        m_c4k_s4_fsq,
        hidden_size=768,
        num_layers=36,
        stage_dims=[512, 512, 768],
        stage_post_layers=1,
        dec_post_layers=6,
        fsq_levels=[8, 8, 8, 8, 4],
        fsq_alpha=0.0,
        fsq_contrastive_weight=0.2,
        fsq_contrastive_temp=0.5,
        fsq_contrastive_max_samples=256,
        sequence_mixer_blocks=sm36,
        mlp_blocks=mlp36,
    )
    write_yaml(
        OUT_DIR / "lt_400M_compact4k_s4_fsq16k_contrastive_heavydec_32B.yml",
        *build_h100_config(
            name="lt_400M_compact4k_s4_fsq16k_contrastive_heavydec_32B",
            comment=(
                "Wave 4 Pure-Discrete Contrastive FSQ-16k Heavy-Decoder Pyramid: Compact-4k s=(2,2), stage_dims=[512,512,768], 36L d=768 backbone (397.65M total: 2.10M emb + 55.76M U-Net/FSQ + 339.79M bb).\n"
                "100% pure discrete FSQ-16k (fsq_alpha=0.0) stabilized by Wang & Isola hyperspherical contrastive uniformity (fsq_contrastive_weight=0.2) + dec_post=6 heavy decoder.\n"
                f"8x GPU: mbs=3 x ga=2 x 16384 pcs = 786,432 pcs/step x {steps_c4k_s4} steps = 152.0 GB UTF-8 (32B cl100k-eq, WSD 28B pre-decay milestone)."
            ),
            model_cfg=m_c4k_s4_fsq_con_hd,
            tokenizer_name="tokenizers/compact4k",
            dataset_entry=retok_ds("compact4k", seq_len=16384, c4k_json="tokenizers/compact4k/compact4k_vocab.json"),
            micro_batch_size=3,
            grad_accum=2,
            num_steps=steps_c4k_s4,
            warmup_steps=2000,
            decay_steps=max(2000, steps_c4k_s4 // 10),
            token_milestones_b=c4k_ms_wsd,
        ),
    )

    # --- W4-2) Continuous Slim-768 Heavy-Decoder Pyramid (37L d=768, 401.18M — matched twin of W4-1) ---
    sm37, mlp37 = make_backbone_blocks(37, hidden_size=768, intermediate_size=3072, num_heads=12)
    m_c4k_s4_slim768_hd = dict(
        m_c4k_s4_cont,
        hidden_size=768,
        num_layers=37,
        stage_dims=[512, 512, 768],
        stage_post_layers=2,
        dec_post_layers=6,
        sequence_mixer_blocks=sm37,
        mlp_blocks=mlp37,
    )
    write_yaml(
        OUT_DIR / "lt_400M_compact4k_s4_slim768_heavydec_32B.yml",
        *build_h100_config(
            name="lt_400M_compact4k_s4_slim768_heavydec_32B",
            comment=(
                "Wave 4 Slim-768 Continuous Heavy-Decoder Pyramid: Compact-4k s=(2,2), stage_dims=[512,512,768], 37L d=768 backbone (401.18M total: 2.10M emb + 49.85M U-Net + 349.23M bb).\n"
                "Tests our 135M FineWeb-Edu winning slim dim-growth profile (512->512->768, +14M more backbone params than 512->768->1024) head-to-head against s4_heavydec and pure-discrete contrastive FSQ.\n"
                f"8x GPU: mbs=3 x ga=2 x 16384 pcs = 786,432 pcs/step x {steps_c4k_s4} steps = 152.0 GB UTF-8 (32B cl100k-eq, WSD 28B pre-decay milestone)."
            ),
            model_cfg=m_c4k_s4_slim768_hd,
            tokenizer_name="tokenizers/compact4k",
            dataset_entry=retok_ds("compact4k", seq_len=16384, c4k_json="tokenizers/compact4k/compact4k_vocab.json"),
            micro_batch_size=3,
            grad_accum=2,
            num_steps=steps_c4k_s4,
            warmup_steps=2000,
            decay_steps=max(2000, steps_c4k_s4 // 10),
            token_milestones_b=c4k_ms_wsd,
        ),
    )

    # --- W4-3) Flash-GQA Cross-Attention Pyramid s=2 (21L d=1024 + 4L s=1 W=64/conv Global Cross-Attn, 397.95M) ---
    sm21, mlp21 = make_backbone_blocks(21)
    m_c4k_s2_xattn = dict(
        m_c4k_s2,
        num_layers=21,
        stage_dims=[512, 1024],
        stage_post_layers=1,
        dec_post_layers=4,
        local_window_size=64,
        use_global_cross_attn=True,
        sequence_mixer_blocks=sm21,
        mlp_blocks=mlp21,
    )
    write_yaml(
        OUT_DIR / "lt_400M_compact4k_s2_crossattn_32B.yml",
        *build_h100_config(
            name="lt_400M_compact4k_s2_crossattn_32B",
            comment=(
                "Wave 4 Flash-GQA Cross-Attention Pyramid s=2: Compact-4k s=2, 21L d=1024 global backbone (352.36M) + 4L s=1 W=64/conv Direct Global Cross-Attn (24.53M), 397.95M total.\n"
                "Eliminates single-vector upsample bottleneck via zero-mask FlashAttention-2 GQA cross-attention over compressed T/2 global KV cache!\n"
                f"8x GPU: mbs=6 x ga=2 x 8192 pcs = 786,432 pcs/step x {steps_c4k_s2} steps = 152.0 GB UTF-8 (32B cl100k-eq, WSD 28B pre-decay milestone)."
            ),
            model_cfg=m_c4k_s2_xattn,
            tokenizer_name="tokenizers/compact4k",
            dataset_entry=retok_ds("compact4k", seq_len=8192, c4k_json="tokenizers/compact4k/compact4k_vocab.json"),
            micro_batch_size=6,
            grad_accum=2,
            num_steps=steps_c4k_s2,
            warmup_steps=2000,
            decay_steps=max(2000, steps_c4k_s2 // 10),
            token_milestones_b=c4k_ms_wsd,
        ),
    )

    # --- W4-4) Flash-GQA Cross-Attention Pyramid s=(2,2) Slim-Mid (21L d=1024 + 4L s=1 W=64/conv Global Cross-Attn, 405.83M) ---
    m_c4k_s4_xattn = dict(
        m_c4k_s4_cont,
        num_layers=21,
        stage_dims=[512, 512, 1024],
        stage_post_layers=1,
        dec_post_layers=4,
        local_window_size=64,
        use_global_cross_attn=True,
        sequence_mixer_blocks=sm21,
        mlp_blocks=mlp21,
    )
    write_yaml(
        OUT_DIR / "lt_400M_compact4k_s4_crossattn_32B.yml",
        *build_h100_config(
            name="lt_400M_compact4k_s4_crossattn_32B",
            comment=(
                "Wave 4 Flash-GQA Cross-Attention Pyramid s=(2,2): Compact-4k s=4, stage_dims=[512,512,1024], 21L d=1024 global backbone (352.36M) + 4L s=1 W=64/conv Direct Global Cross-Attn (24.53M), 405.83M total.\n"
                "Tests whether direct zero-mask Flash-GQA cross-attention into the T/4 global KV cache (2.73x KV compression) breaks the s=4 pyramid plateau!\n"
                f"8x GPU: mbs=3 x ga=2 x 16384 pcs = 786,432 pcs/step x {steps_c4k_s4} steps = 152.0 GB UTF-8 (32B cl100k-eq, WSD 28B pre-decay milestone)."
            ),
            model_cfg=m_c4k_s4_xattn,
            tokenizer_name="tokenizers/compact4k",
            dataset_entry=retok_ds("compact4k", seq_len=16384, c4k_json="tokenizers/compact4k/compact4k_vocab.json"),
            micro_batch_size=3,
            grad_accum=2,
            num_steps=steps_c4k_s4,
            warmup_steps=2000,
            decay_steps=max(2000, steps_c4k_s4 // 10),
            token_milestones_b=c4k_ms_wsd,
        ),
    )

    # --- W4-5) Flash-GQA Cross-Attention on cl100k BPE s=2 (18L d=1024 + 4L s=1 W=64/conv Cross-Attn, 2.00x KV compression, ~5 MB/s!) ---
    sm18, mlp18 = make_backbone_blocks(18)
    m_cl100k_s2_xattn = dict(
        m_cl100k_s2_hd,
        num_layers=18,
        stage_dims=[512, 1024],
        stage_post_layers=1,
        dec_post_layers=4,
        local_window_size=64,
        use_global_cross_attn=True,
        sequence_mixer_blocks=sm18,
        mlp_blocks=mlp18,
    )
    write_yaml(
        OUT_DIR / "lt_400M_bpe_cl100k_s2_crossattn_32B.yml",
        *build_h100_config(
            name="lt_400M_bpe_cl100k_s2_crossattn_32B",
            comment=(
                "Wave 4 Flash-GQA Cross-Attention on cl100k BPE s=2: 18L d=1024 global backbone + 4L s=1 W=64/conv Direct Global Cross-Attn (~397M total).\n"
                "Upgrades bpe_cl100k_s2_heavydec (49.82 Avg11 / 27.33 MMLU / 5.38% GSM-CoT @ 4.82 MB/s) with direct Flash-GQA global cross-attention at 2.00x KV compression!\n"
                f"8x GPU: mbs=2 x ga=4 x 8192 tok = 524,288 tok/step x {steps_cl100k} steps = 152.0 GB UTF-8 (32B cl100k, WSD 28B pre-decay milestone)."
            ),
            model_cfg=m_cl100k_s2_xattn,
            tokenizer_name=granite_tok,
            dataset_entry=native_megatron_ds("lt_400M_bpe_cl100k_s2_crossattn_32B", seq_len=8192),
            micro_batch_size=2,
            grad_accum=4,
            num_steps=steps_cl100k,
            warmup_steps=2000,
            decay_steps=max(2000, steps_cl100k // 10),
            token_milestones_b=cl100k_ms_wsd,
        ),
    )

    # --- W4-6) Flash-GQA Cross-Attention Pure UTF-8 Byte s=(2,2)=4 (V=256, 21L d=1024 + 4L Cross-Attn, ~404M) ---
    m_byte_s4_xattn = dict(
        m_byte_s4,
        num_layers=21,
        stage_dims=[512, 512, 1024],
        stage_post_layers=1,
        dec_post_layers=4,
        local_window_size=64,
        use_global_cross_attn=True,
        sequence_mixer_blocks=sm21,
        mlp_blocks=mlp21,
    )
    write_yaml(
        OUT_DIR / "lt_400M_byte_s4_crossattn_32B.yml",
        *build_h100_config(
            name="lt_400M_byte_s4_crossattn_32B",
            comment=(
                "Wave 4 Flash-GQA Cross-Attention Pure-Byte s=(2,2)=4: V=256 (ZERO tokenizer), stage_dims=[512,512,1024], 21L d=1024 backbone + 4L s=1 W=64/conv Cross-Attn (~404M).\n"
                "Upgrades byte_s4_hybrid_unet (50.74 Avg11 / 27.37 MMLU / 5.23% GSM-CoT) with direct Flash-GQA global cross-attention!\n"
                f"8x GPU: mbs=4 x ga=4 x 16384 bytes = 2.10 MB/step x {steps_byte_s4} steps = 152.0 GB UTF-8 (32B cl100k-eq, WSD 28B pre-decay milestone)."
            ),
            model_cfg=m_byte_s4_xattn,
            tokenizer_name="tokenizers/utf8_bytes",
            dataset_entry=retok_ds("bytes", seq_len=16384),
            micro_batch_size=4,
            grad_accum=4,
            num_steps=steps_byte_s4,
            warmup_steps=2000,
            decay_steps=max(2000, steps_byte_s4 // 10),
            token_milestones_b=byte_s8_ms_wsd,
        ),
    )

    # --- W4-7) Flash-GQA Cross-Attention Pure UTF-8 Byte s=(2,2,2)=8 (V=256, 20L d=1024 + 4L Cross-Attn, 1.81x KV compression!) ---
    sm20, mlp20 = make_backbone_blocks(20)
    m_byte_s8_xattn = dict(
        m_byte_s8_hd,
        num_layers=20,
        stage_dims=[512, 512, 512, 1024],
        stage_post_layers=1,
        dec_post_layers=4,
        local_window_size=64,
        use_global_cross_attn=True,
        sequence_mixer_blocks=sm20,
        mlp_blocks=mlp20,
    )
    write_yaml(
        OUT_DIR / "lt_400M_byte_s8_crossattn_32B.yml",
        *build_h100_config(
            name="lt_400M_byte_s8_crossattn_32B",
            comment=(
                "Wave 4 Flash-GQA Cross-Attention Pure-Byte s=(2,2,2)=8: V=256 (ZERO tokenizer), stage_dims=[512,512,512,1024], 20L d=1024 backbone + 4L s=1 W=64/conv Cross-Attn (~396M).\n"
                "32,768 raw bytes -> 4,096 backbone latents (8.00 B/latent = 1.81x SMALLER KV cache than cl100k BPE at BPE speed!) + direct Flash-GQA global cross-attention.\n"
                f"8x GPU: mbs=2 x ga=4 x 32768 bytes = 2.10 MB/step x {steps_byte_s8} steps = 152.0 GB UTF-8 (32B cl100k-eq, WSD 28B pre-decay milestone)."
            ),
            model_cfg=m_byte_s8_xattn,
            tokenizer_name="tokenizers/utf8_bytes",
            dataset_entry=retok_ds("bytes", seq_len=32768),
            micro_batch_size=2,
            grad_accum=4,
            num_steps=steps_byte_s8,
            warmup_steps=2000,
            decay_steps=max(2000, steps_byte_s8 // 10),
            token_milestones_b=byte_s8_ms_wsd,
        ),
    )

    # =========================================================================
    # WAVE 5 (CrossAttn-v2): Upsampler-Free + Multi-Depth Backbone Cross-Attention + Training-Only MTP!
    # Validated on 115M RTX 4090 FineWeb-Edu ablation: -0.2873 BPB over v1 U-Net Cross-Attn
    # (-0.1734 from dropping U-Net upsampler + -0.1070 from multi-depth taps at 0 extra FLOPs/KV + -0.0069 MTP)!
    # =========================================================================
    m_c4k_s4_xattn_v2 = dict(
        m_c4k_s4_xattn,
        num_layers=21,
        use_upsample_decoder=False,
        multi_depth_cross_attn=True,
        mtp_loss_weight=0.1,
        sequence_mixer_blocks=sm21,
        mlp_blocks=mlp21,
    )
    write_yaml(
        OUT_DIR / "lt_400M_compact4k_s4_crossattn_v2_32B.yml",
        *build_h100_config(
            name="lt_400M_compact4k_s4_crossattn_v2_32B",
            comment=(
                "Wave 5 CrossAttn-v2 (s=4): Compact-4k s=(2,2), stage_dims=[512,512,1024], 21L d=1024 backbone + 4L Upsampler-Free Multi-Depth Flash-GQA Cross-Attn (taps [4,10,15,20]) + MTP(0.1) (400.58M total, 398.48M infer).\n"
                "Drops entire U-Net upsampler (-0.173 BPB on 4090, faster!) + multi-depth backbone taps (-0.107 BPB, 0 extra FLOPs/KV!) + training-only S=4 MTP (0% inference cost).\n"
                f"8x GPU: mbs=3 x ga=2 x 16384 pcs = 786,432 pcs/step x {steps_c4k_s4} steps = 152.0 GB UTF-8 (32B cl100k-eq, WSD 28B pre-decay milestone)."
            ),
            model_cfg=m_c4k_s4_xattn_v2,
            tokenizer_name="tokenizers/compact4k",
            dataset_entry=retok_ds("compact4k", seq_len=16384, c4k_json="tokenizers/compact4k/compact4k_vocab.json"),
            micro_batch_size=3,
            grad_accum=2,
            num_steps=steps_c4k_s4,
            warmup_steps=2000,
            decay_steps=max(2000, steps_c4k_s4 // 10),
            token_milestones_b=c4k_ms_wsd,
        ),
    )

    m_c4k_s2_xattn_v2 = dict(
        m_c4k_s2_xattn,
        num_layers=21,
        use_upsample_decoder=False,
        multi_depth_cross_attn=True,
        mtp_loss_weight=0.1,
        sequence_mixer_blocks=sm21,
        mlp_blocks=mlp21,
    )
    write_yaml(
        OUT_DIR / "lt_400M_compact4k_s2_crossattn_v2_32B.yml",
        *build_h100_config(
            name="lt_400M_compact4k_s2_crossattn_v2_32B",
            comment=(
                "Wave 5 CrossAttn-v2 (s=2): Compact-4k s=2, stage_dims=[512,1024], 21L d=1024 backbone + 4L Upsampler-Free Multi-Depth Flash-GQA Cross-Attn (taps [4,10,15,20]) + MTP(0.1) (395.33M total, 394.28M infer).\n"
                "Targets beating bpe_cl100k across ALL metrics (including Shared BPB & WikiText PPL) at ~1.2x BPE speed and 1.36x smaller KV cache!\n"
                f"8x GPU: mbs=6 x ga=2 x 8192 pcs = 786,432 pcs/step x {steps_c4k_s2} steps = 152.0 GB UTF-8 (32B cl100k-eq, WSD 28B pre-decay milestone)."
            ),
            model_cfg=m_c4k_s2_xattn_v2,
            tokenizer_name="tokenizers/compact4k",
            dataset_entry=retok_ds("compact4k", seq_len=8192, c4k_json="tokenizers/compact4k/compact4k_vocab.json"),
            micro_batch_size=6,
            grad_accum=2,
            num_steps=steps_c4k_s2,
            warmup_steps=2000,
            decay_steps=max(2000, steps_c4k_s2 // 10),
            token_milestones_b=c4k_ms_wsd,
        ),
    )

    m_cl100k_s2_xattn_v2 = dict(
        m_cl100k_s2_xattn,
        num_layers=18,
        use_upsample_decoder=False,
        multi_depth_cross_attn=True,
        mtp_loss_weight=0.1,
        sequence_mixer_blocks=sm18,
        mlp_blocks=mlp18,
    )
    write_yaml(
        OUT_DIR / "lt_400M_bpe_cl100k_s2_crossattn_v2_32B.yml",
        *build_h100_config(
            name="lt_400M_bpe_cl100k_s2_crossattn_v2_32B",
            comment=(
                "Wave 5 CrossAttn-v2 (cl100k BPE s=2): 18L d=1024 backbone + 4L Upsampler-Free Multi-Depth Flash-GQA Cross-Attn (taps [4,8,13,17]) + MTP(0.1) (394.28M total, 393.23M infer).\n"
                "Drop-in 2.00x KV compression directly on standard cl100k BPE at ~1.5x BPE training speed, targeting beating s=1 bpe_cl100k on EVERY metric including WikiText PPL!\n"
                f"8x GPU: mbs=2 x ga=4 x 8192 tok = 524,288 tok/step x {steps_cl100k} steps = 152.0 GB UTF-8 (32B cl100k, WSD 28B pre-decay milestone)."
            ),
            model_cfg=m_cl100k_s2_xattn_v2,
            tokenizer_name=granite_tok,
            dataset_entry=native_megatron_ds("lt_400M_bpe_cl100k_s2_crossattn_v2_32B", seq_len=8192),
            micro_batch_size=2,
            grad_accum=4,
            num_steps=steps_cl100k,
            warmup_steps=2000,
            decay_steps=max(2000, steps_cl100k // 10),
            token_milestones_b=cl100k_ms_wsd,
        ),
    )

    # --- 6) Local 4090 Smoke-Test Config (10 steps, FlatMemmapDataset, NO W&B, fast verify) ---
    sm6, mlp6 = make_backbone_blocks(6, hidden_size=512, intermediate_size=1536, num_heads=8)
    smoke_cfg = {
        "datasets": [
            {
                "class_name": "FlatMemmapDataset",
                "data_name": "FineWebFlat",
                "data_sampling_ratio": 1,
                "class_args": {
                    "train_data_path": "/home/nima/__work/LLM/LM-experiments/projects/learned-conv-tokenizer/data/fineweb_edu/train_compact4k.bin",
                    "val_data_path": "/home/nima/__work/LLM/LM-experiments/projects/learned-conv-tokenizer/data/fineweb_edu/val_compact4k.bin",
                    "dtype": "uint16",
                    "sequence_length": 512,
                    "eval_steps": 2,
                    "num_workers": 2,
                },
            }
        ],
        "tokenizer_args": {
            "tokenizer_name": "/home/nima/__work/LLM/dolomite-engine/tokenizers/compact4k",
        },
        "model_args": {
            "model_class": "AutoModelForCausalLM",
            "pretrained_config": {
                "model_type": "learned_tokenizer",
                "vocab_size": 4096,
                "d_local": 256,
                "hidden_size": 512,
                "num_layers": 6,
                "max_position_embeddings": 512,
                "normalization_function": "rmsnorm",
                "layer_norm_epsilon": 1.0e-5,
                "position_embedding_type": "rope",
                "rope_dim": 64,
                "initializer_range": 0.02,
                "init_method": "normal",
                "tie_word_embeddings": True,
                "bos_token_id": 4095,
                "eos_token_id": 4095,
                "pad_token_id": 4095,
                "strides": [1],
                "block_type": "conv",
                "enc_pre_layers": 2,
                "dec_post_layers": 1,
                "res_kernel_size": 5,
                "bytes_per_token": BPT_C4K,
                "sequence_mixer_blocks": sm6,
                "mlp_blocks": mlp6,
            },
        },
        "tuning_args": {"tuning_method": "pretraining"},
        "save_args": {
            "save_path": "/tmp/dolomite_smoke_c4k_conv_s1",
            "save_interval": 100,
            "max_to_keep": 1,
            "token_milestones_b": [],
        },
        "logging_args": {"log_interval": 2},
        "training_parameters": {
            "num_training_steps": 12,
            "eval_interval": 6,
            "eval_during_training": True,
            "micro_batch_size": 8,
            "gradient_accumulation_steps": 2,
            "gradient_clipping": 1.0,
        },
        "optimizer_args": {
            "class_name": "TorchAdamW",
            "class_args": {"lr": 1.0e-3, "weight_decay": 0.1, "betas": [0.9, 0.95], "eps": 1.0e-8},
        },
        "lr_scheduler_args": {
            "lr_decay_style": "cosine",
            "lr_decay_factor": 0.1,
            "num_warmup_steps": 2,
            "num_constant_steps": 0,
            "num_decay_steps": 10,
        },
        "mixed_precision_args": {"dtype": "bf16"},
        "distributed_args": {
            "fsdp_algorithm": 2,
            "gradient_checkpointing_method": "block",
            "torch_compile": True,
            "stage": 0,
        },
    }
    write_yaml(
        OUT_DIR / "smoke_4090_compact4k_conv_s1.yml",
        "12-step local RTX 4090 smoke test of lm_engine.pretrain + learned_tokenizer (Compact-4k Pure-Conv s=1).",
        smoke_cfg,
    )

    # Also a 12-step local smoke test for Pure UTF-8 Byte Hybrid s=(2,2) U-Net!
    smoke_byte = yaml.safe_load(yaml.safe_dump(smoke_cfg))
    smoke_byte["datasets"][0]["class_args"].update(
        {
            "train_data_path": "/home/nima/__work/LLM/LM-experiments/projects/learned-conv-tokenizer/data/fineweb_edu/train_bytes.bin",
            "val_data_path": "/home/nima/__work/LLM/LM-experiments/projects/learned-conv-tokenizer/data/fineweb_edu/val_bytes.bin",
            "dtype": "uint8",
            "sequence_length": 1024,
        }
    )
    smoke_byte["tokenizer_args"]["tokenizer_name"] = "/home/nima/__work/LLM/dolomite-engine/tokenizers/utf8_bytes"
    smoke_byte["model_args"]["pretrained_config"].update(
        {
            "vocab_size": 256,
            "bos_token_id": 0,
            "eos_token_id": 0,
            "pad_token_id": 0,
            "strides": [2, 2],
            "stage_kernels": [4, 4],
            "block_type": "hybrid",
            "enc_pre_layers": 2,
            "stage_post_layers": 1,
            "dec_post_layers": 4,
            "local_n_heads": 4,
            "local_window_size": 16,
            "bytes_per_token": 1.0,
        }
    )
    smoke_byte["save_args"]["save_path"] = "/tmp/dolomite_smoke_byte_s4_hybrid"
    write_yaml(
        OUT_DIR / "smoke_4090_byte_s4_hybrid.yml",
        "12-step local RTX 4090 smoke test of lm_engine.pretrain + learned_tokenizer (Pure Byte 2-Stage Hybrid s=4 U-Net).",
        smoke_byte,
    )

    # Also a 12-step local smoke test for Compact-4k 2-Stage FSQ-16k Pyramid s=(2,2)!
    smoke_fsq = yaml.safe_load(yaml.safe_dump(smoke_cfg))
    smoke_fsq["datasets"][0]["class_args"]["sequence_length"] = 1024
    smoke_fsq["model_args"]["pretrained_config"].update(
        {
            "strides": [2, 2],
            "stage_kernels": [4, 4],
            "block_type": "hybrid",
            "enc_pre_layers": 2,
            "stage_post_layers": 1,
            "dec_post_layers": 2,
            "local_n_heads": 4,
            "local_window_size": 16,
            "use_conv_stride": True,
            "direct_input_concat": False,
            "use_unet_skips": True,
            "fsq_levels": [8, 8, 8, 8, 4],
            "fsq_alpha": 0.05,
        }
    )
    smoke_fsq["save_args"]["save_path"] = "/tmp/dolomite_smoke_c4k_s4_fsq16k"
    write_yaml(
        OUT_DIR / "smoke_4090_compact4k_s4_fsq16k_pyramid.yml",
        "12-step local RTX 4090 smoke test of lm_engine.pretrain + learned_tokenizer (Compact-4k 2-Stage FSQ-16k Pyramid s=(2,2)).",
        smoke_fsq,
    )

    # Also a 12-step local smoke test for Pure-Discrete Contrastive FSQ-16k + Slim stage_dims + Heavy Decoder!
    smoke_fsq_con = yaml.safe_load(yaml.safe_dump(smoke_fsq))
    sm6_384, mlp6_384 = make_backbone_blocks(6, hidden_size=384, intermediate_size=1536, num_heads=6)
    smoke_fsq_con["model_args"]["pretrained_config"].update(
        {
            "d_local": 256,
            "hidden_size": 384,
            "stage_dims": [256, 256, 384],
            "dec_post_layers": 6,
            "fsq_levels": [8, 8, 8, 8, 4],
            "fsq_alpha": 0.0,
            "fsq_contrastive_weight": 0.2,
            "fsq_contrastive_temp": 0.5,
            "fsq_contrastive_max_samples": 256,
            "sequence_mixer_blocks": sm6_384,
            "mlp_blocks": mlp6_384,
        }
    )
    smoke_fsq_con["save_args"]["save_path"] = "/tmp/dolomite_smoke_c4k_s4_fsq16k_contrastive"
    write_yaml(
        OUT_DIR / "smoke_4090_compact4k_s4_fsq16k_contrastive.yml",
        "12-step local RTX 4090 smoke test of pure-discrete Contrastive FSQ-16k + slim stage_dims=[256,256,384] + dec_post=6.",
        smoke_fsq_con,
    )

    # Also a 12-step local smoke test for Flash-GQA Global Cross-Attention Pyramid s=(2,2)!
    smoke_xattn = yaml.safe_load(yaml.safe_dump(smoke_cfg))
    smoke_xattn["datasets"][0]["class_args"]["sequence_length"] = 1024
    smoke_xattn["model_args"]["pretrained_config"].update(
        {
            "strides": [2, 2],
            "stage_kernels": [4, 4],
            "stage_dims": [256, 256, 512],
            "block_type": "hybrid",
            "enc_pre_layers": 2,
            "stage_post_layers": 1,
            "dec_post_layers": 4,
            "local_n_heads": 4,
            "local_window_size": 64,
            "use_conv_stride": True,
            "direct_input_concat": True,
            "use_unet_skips": True,
            "use_global_cross_attn": True,
        }
    )
    smoke_xattn["save_args"]["save_path"] = "/tmp/dolomite_smoke_c4k_s4_crossattn"
    write_yaml(
        OUT_DIR / "smoke_4090_compact4k_s4_crossattn.yml",
        "12-step local RTX 4090 smoke test of Flash-GQA Global Cross-Attention Pyramid s=(2,2) with torch.compile + FSDP-2.",
        smoke_xattn,
    )

    # Also a 12-step local smoke test for CrossAttn-v2 (Upsampler-Free + Multi-Depth Taps + MTP)!
    smoke_xattn_v2 = yaml.safe_load(yaml.safe_dump(smoke_xattn))
    smoke_xattn_v2["model_args"]["pretrained_config"].update(
        {
            "use_upsample_decoder": False,
            "multi_depth_cross_attn": True,
            "mtp_loss_weight": 0.1,
        }
    )
    smoke_xattn_v2["save_args"]["save_path"] = "/tmp/dolomite_smoke_c4k_s4_crossattn_v2"
    write_yaml(
        OUT_DIR / "smoke_4090_compact4k_s4_crossattn_v2.yml",
        "12-step local RTX 4090 smoke test of CrossAttn-v2 (Upsampler-Free + Multi-Depth Taps + MTP) with torch.compile + FSDP-2.",
        smoke_xattn_v2,
    )

    # =========================================================================
    # 1B / 16B-Token Scaling Pilot (16x H100 = 2 nodes x 8 GPUs per arm)
    # Exact byte-matched budget using measured 4-shard cmix B/tok:
    #   cl100k = 4.4105 B/tok, compact4k = 3.0098 B/tok -> 16.0B cl100k = 70.57 GB UTF-8
    # Accelerated stack: no block grad-ckpt + high mbs (ga=2) + DDP (stage=0) + torch.compile.
    # (Avoids xma.fused_linear_cross_entropy which produced step-0 NaN with reduction="sum" over 32k tokens;
    # at mbs=4 ga=2 for 100k BPE, fp32 logits are only 6.6 GB -> ~45 GB total VRAM with gc=None!)
    # =========================================================================
    BPT_CL100K_CMIX = 4.4105
    BPT_C4K_CMIX = 3.0098
    target_bytes_16b = 16.0e9 * BPT_CL100K_CMIX  # 70.568 GB raw UTF-8
    n_gpus_1b = 16
    xma_kernels = None
    save_root_1b = "/proj/dmfexp/nima/checkpoints/learned_tokenizer_1B_16B"
    wandb_proj_1b = "learned-tokenizer-1B-16B"

    def milestones_16b(bpt: float, total_toks_b: float) -> list[float]:
        ms = [round(m * BPT_CL100K_CMIX / bpt, 2) for m in [4.0, 8.0, 12.0, 14.0, 16.0]]
        ms[-1] = min(ms[-1], round(total_toks_b - 0.05, 2))
        return ms

    # --- 1B Anchor: Standard cl100k 100k BPE (15L d=2048, inter=6144, 16H, 1,023.51M total) ---
    sm1b_bpe, mlp1b_bpe = make_backbone_blocks(15, hidden_size=2048, intermediate_size=6144, num_heads=16)
    m_1b_bpe = {
        "model_type": "gpt_base",
        "vocab_size": 100352,
        "hidden_size": 2048,
        "num_layers": 15,
        "max_position_embeddings": 4096,
        "normalization_function": "rmsnorm",
        "layer_norm_epsilon": 1.0e-5,
        "position_embedding_type": "rope",
        "rope_dim": 128,
        "initializer_range": 0.02,
        "init_method": "normal",
        "tie_word_embeddings": True,
        "num_iterations": 0,
        "num_pre_layers": 0,
        "num_post_layers": 0,
        "bos_token_id": 100257,
        "eos_token_id": 100257,
        "pad_token_id": 100256,
        "bytes_per_token": BPT_CL100K_CMIX,
        "sequence_mixer_blocks": sm1b_bpe,
        "mlp_blocks": mlp1b_bpe,
    }
    toks_per_step_1b_bpe = n_gpus_1b * 4 * 2 * 4096  # 524,288 tok/step
    steps_1b_bpe = int(round(target_bytes_16b / (toks_per_step_1b_bpe * BPT_CL100K_CMIX)))  # 30,518
    ds_1b_bpe = native_megatron_ds("lt_1B_bpe_cl100k_16B", seq_len=4096)
    ds_1b_bpe["class_args"]["data_cache_path"] = "/proj/dmfexp/nima/.cache/megatron_lt_1B/lt_1B_bpe_cl100k_16B"
    write_yaml(
        OUT_DIR / "lt_1B_bpe_cl100k_16B.yml",
        *build_h100_config(
            name="lt_1B_bpe_cl100k_16B",
            comment=(
                "1B Scaling Anchor: Standard Dense cl100k/Granite 100k BPE (1,023.51M total: 205.52M emb + 817.99M 15L d=2048 backbone).\n"
                "Accelerated 16x H100 (2 nodes x 8 GPUs): NO block grad-ckpt + DDP (stage=0) + torch.compile (battle-tested PyTorch F.cross_entropy).\n"
                f"16x GPU: mbs=4 x ga=2 x 4096 tok = 524,288 tok/step (2.312 MB/step) x {steps_1b_bpe} steps = 70.57 GB UTF-8 (16.0B cl100k)."
            ),
            model_cfg=m_1b_bpe,
            tokenizer_name=granite_tok,
            dataset_entry=ds_1b_bpe,
            micro_batch_size=4,
            grad_accum=2,
            num_steps=steps_1b_bpe,
            warmup_steps=1000,
            decay_steps=max(1000, steps_1b_bpe // 10),
            lr=6.0e-4,
            wandb_project=wandb_proj_1b,
            token_milestones_b=milestones_16b(BPT_CL100K_CMIX, steps_1b_bpe * toks_per_step_1b_bpe / 1e9),
            gradient_checkpointing_method=None,
            kernels=xma_kernels,
            save_root=save_root_1b,
            eval_interval=1500,
        ),
    )

    # --- 1B Contender #1: Compact-4k Pure Causal Conv1D k=5, s=1 (18L d=2048, d_local=768, ~999.6M total) ---
    sm1b_c4k, mlp1b_c4k = make_backbone_blocks(18, hidden_size=2048, intermediate_size=6144, num_heads=16)
    m_1b_c4k_conv = {
        "model_type": "learned_tokenizer",
        "vocab_size": 4096,
        "d_local": 768,
        "hidden_size": 2048,
        "num_layers": 18,
        "max_position_embeddings": 4096,
        "normalization_function": "rmsnorm",
        "layer_norm_epsilon": 1.0e-5,
        "position_embedding_type": "rope",
        "rope_dim": 128,
        "initializer_range": 0.02,
        "init_method": "normal",
        "tie_word_embeddings": True,
        "bos_token_id": 4095,
        "eos_token_id": 4095,
        "pad_token_id": 4095,
        "strides": [1],
        "block_type": "conv",
        "enc_pre_layers": 2,
        "dec_post_layers": 1,
        "res_kernel_size": 5,
        "bytes_per_token": BPT_C4K_CMIX,
        "sequence_mixer_blocks": sm1b_c4k,
        "mlp_blocks": mlp1b_c4k,
    }
    toks_per_step_1b_c4k = n_gpus_1b * 6 * 2 * 4096  # 786,432 pcs/step (~2.367 MB/step, matches bpe_cl100k!)
    steps_1b_c4k = int(round(target_bytes_16b / (toks_per_step_1b_c4k * BPT_C4K_CMIX)))  # 29,813
    write_yaml(
        OUT_DIR / "lt_1B_compact4k_conv_s1_16B.yml",
        *build_h100_config(
            name="lt_1B_compact4k_conv_s1_16B",
            comment=(
                "1B Scaling Contender #1: Compact-4k Pure Causal Conv1D k=5, s=1 (~1.00B total: 3.15M emb + ~15M conv/proj d_loc=768 + 981.6M 18L d=2048 backbone).\n"
                "Accelerated 16x H100 (2 nodes x 8 GPUs): NO block grad-ckpt + DDP (stage=0) + torch.compile (battle-tested PyTorch F.cross_entropy).\n"
                f"16x GPU: mbs=6 x ga=2 x 4096 pcs = 786,432 pcs/step (2.367 MB/step) x {steps_1b_c4k} steps = 70.57 GB UTF-8 (exact byte match to 16.0B cl100k)."
            ),
            model_cfg=m_1b_c4k_conv,
            tokenizer_name="tokenizers/compact4k",
            dataset_entry=retok_ds("compact4k", seq_len=4096, c4k_json="tokenizers/compact4k/compact4k_vocab.json"),
            micro_batch_size=6,
            grad_accum=2,
            num_steps=steps_1b_c4k,
            warmup_steps=1000,
            decay_steps=max(1000, steps_1b_c4k // 10),
            lr=6.0e-4,
            wandb_project=wandb_proj_1b,
            token_milestones_b=milestones_16b(BPT_C4K_CMIX, steps_1b_c4k * toks_per_step_1b_c4k / 1e9),
            gradient_checkpointing_method=None,
            kernels=xma_kernels,
            save_root=save_root_1b,
            eval_interval=1500,
        ),
    )

    # --- 1B Control A: Factorized cl100k 100k BPE (17L d=2048, d_local=768, ZERO conv/compression, ~1,007M) ---
    sm1b_fac, mlp1b_fac = make_backbone_blocks(17, hidden_size=2048, intermediate_size=6144, num_heads=16)
    m_1b_bpe_fac = {
        "model_type": "learned_tokenizer",
        "vocab_size": 100352,
        "d_local": 768,
        "hidden_size": 2048,
        "num_layers": 17,
        "max_position_embeddings": 4096,
        "normalization_function": "rmsnorm",
        "layer_norm_epsilon": 1.0e-5,
        "position_embedding_type": "rope",
        "rope_dim": 128,
        "initializer_range": 0.02,
        "init_method": "normal",
        "tie_word_embeddings": True,
        "bos_token_id": 100257,
        "eos_token_id": 100257,
        "pad_token_id": 100256,
        "strides": [1],
        "block_type": "conv",
        "enc_pre_layers": 0,
        "dec_post_layers": 0,
        "bytes_per_token": BPT_CL100K_CMIX,
        "sequence_mixer_blocks": sm1b_fac,
        "mlp_blocks": mlp1b_fac,
    }
    ds_1b_fac = native_megatron_ds("lt_1B_bpe_cl100k_factorized_16B", seq_len=4096)
    ds_1b_fac["class_args"]["data_cache_path"] = "/proj/dmfexp/nima/.cache/megatron_lt_1B/lt_1B_bpe_cl100k_factorized_16B"
    write_yaml(
        OUT_DIR / "lt_1B_bpe_cl100k_factorized_16B.yml",
        *build_h100_config(
            name="lt_1B_bpe_cl100k_factorized_16B",
            comment=(
                "1B Control A: Factorized cl100k 100k BPE (d_local=768 emb 77.1M + 3.1M proj + 927.0M 17L d=2048 backbone = ~1,007M, ZERO conv/compression).\n"
                "Accelerated 16x H100 (2 nodes x 8 GPUs): NO block grad-ckpt + DDP (stage=0) + torch.compile.\n"
                f"16x GPU: mbs=4 x ga=2 x 4096 tok = 524,288 tok/step (2.312 MB/step) x {steps_1b_bpe} steps = 70.57 GB UTF-8 (16.0B cl100k)."
            ),
            model_cfg=m_1b_bpe_fac,
            tokenizer_name=granite_tok,
            dataset_entry=ds_1b_fac,
            micro_batch_size=4,
            grad_accum=2,
            num_steps=steps_1b_bpe,
            warmup_steps=1000,
            decay_steps=max(1000, steps_1b_bpe // 10),
            lr=6.0e-4,
            wandb_project=wandb_proj_1b,
            token_milestones_b=milestones_16b(BPT_CL100K_CMIX, steps_1b_bpe * toks_per_step_1b_bpe / 1e9),
            gradient_checkpointing_method=None,
            kernels=xma_kernels,
            save_root=save_root_1b,
            eval_interval=1500,
        ),
    )

    # --- 1B Contender #2 (Speed + 2.00x KV): cl100k BPE s=2 Flash-GQA Cross-Attention (16L d=2048 + 4L XA, d_local=512, 997.8M) ---
    sm1b_bpe_s2, mlp1b_bpe_s2 = make_backbone_blocks(16, hidden_size=2048, intermediate_size=6144, num_heads=16)
    m_1b_bpe_s2_xa = {
        "model_type": "learned_tokenizer",
        "vocab_size": 100352,
        "d_local": 512,
        "hidden_size": 2048,
        "num_layers": 16,
        "max_position_embeddings": 4096,
        "normalization_function": "rmsnorm",
        "layer_norm_epsilon": 1.0e-5,
        "position_embedding_type": "rope",
        "rope_dim": 128,
        "initializer_range": 0.02,
        "init_method": "normal",
        "tie_word_embeddings": True,
        "bos_token_id": 100257,
        "eos_token_id": 100257,
        "pad_token_id": 100256,
        "strides": [2],
        "stage_kernels": [4],
        "stage_dims": [512, 2048],
        "block_type": "hybrid",
        "enc_pre_layers": 2,
        "stage_post_layers": 1,
        "dec_post_layers": 4,
        "res_kernel_size": 5,
        "local_n_heads": 8,
        "local_window_size": 64,
        "use_conv_stride": True,
        "direct_input_concat": True,
        "use_unet_skips": True,
        "use_global_cross_attn": True,
        "bytes_per_token": BPT_CL100K_CMIX,
        "sequence_mixer_blocks": sm1b_bpe_s2,
        "mlp_blocks": mlp1b_bpe_s2,
    }
    toks_per_step_1b_bpe_s2 = n_gpus_1b * 2 * 2 * 8192  # 524,288 tok/step (same 6.6 GB logits as mbs=4x4096!)
    steps_1b_bpe_s2 = int(round(target_bytes_16b / (toks_per_step_1b_bpe_s2 * BPT_CL100K_CMIX)))  # 30,518
    ds_1b_bpe_s2 = native_megatron_ds("lt_1B_bpe_cl100k_s2_crossattn_16B", seq_len=8192)
    ds_1b_bpe_s2["class_args"]["data_cache_path"] = "/proj/dmfexp/nima/.cache/megatron_lt_1B/lt_1B_bpe_cl100k_s2_crossattn_16B"
    write_yaml(
        OUT_DIR / "lt_1B_bpe_cl100k_s2_crossattn_16B.yml",
        *build_h100_config(
            name="lt_1B_bpe_cl100k_s2_crossattn_16B",
            comment=(
                "1B Speed + 2.00x KV Hero: cl100k BPE s=2 Flash-GQA Cross-Attention (d_local=512 emb 51.4M + 73.9M enc/4L XA + 872.5M 16L d=2048 backbone = 997.8M).\n"
                "Accelerated 16x H100 (2 nodes x 8 GPUs): NO block grad-ckpt + DDP (stage=0) + torch.compile.\n"
                f"16x GPU: mbs=2 x ga=2 x 8192 tok = 524,288 tok/step (2.312 MB/step) x {steps_1b_bpe_s2} steps = 70.57 GB UTF-8 (16.0B cl100k)."
            ),
            model_cfg=m_1b_bpe_s2_xa,
            tokenizer_name=granite_tok,
            dataset_entry=ds_1b_bpe_s2,
            micro_batch_size=2,
            grad_accum=2,
            num_steps=steps_1b_bpe_s2,
            warmup_steps=1000,
            decay_steps=max(1000, steps_1b_bpe_s2 // 10),
            lr=6.0e-4,
            wandb_project=wandb_proj_1b,
            token_milestones_b=milestones_16b(BPT_CL100K_CMIX, steps_1b_bpe_s2 * toks_per_step_1b_bpe_s2 / 1e9),
            gradient_checkpointing_method=None,
            kernels=xma_kernels,
            save_root=save_root_1b,
            eval_interval=1500,
        ),
    )

    # --- 1B Contender #3 (Tokenizer-Free V=256 Hero): Pure-Byte s=(2,2)=4 Hybrid U-Net (17L d=2048, d_local=512, 990.8M) ---
    sm1b_byte, mlp1b_byte = make_backbone_blocks(17, hidden_size=2048, intermediate_size=6144, num_heads=16)
    m_1b_byte_s4 = {
        "model_type": "learned_tokenizer",
        "vocab_size": 256,
        "d_local": 512,
        "hidden_size": 2048,
        "num_layers": 17,
        "max_position_embeddings": 4096,
        "normalization_function": "rmsnorm",
        "layer_norm_epsilon": 1.0e-5,
        "position_embedding_type": "rope",
        "rope_dim": 128,
        "initializer_range": 0.02,
        "init_method": "normal",
        "tie_word_embeddings": True,
        "bos_token_id": 0,
        "eos_token_id": 0,
        "pad_token_id": 0,
        "strides": [2, 2],
        "stage_kernels": [4, 4],
        "stage_dims": [512, 512, 2048],
        "block_type": "hybrid",
        "enc_pre_layers": 2,
        "stage_post_layers": 1,
        "dec_post_layers": 4,
        "res_kernel_size": 5,
        "local_n_heads": 8,
        "local_window_size": 64,
        "use_conv_stride": True,
        "direct_input_concat": True,
        "use_unet_skips": True,
        "bytes_per_token": BPT_BYTES,
        "sequence_mixer_blocks": sm1b_byte,
        "mlp_blocks": mlp1b_byte,
    }
    toks_per_step_1b_byte = n_gpus_1b * 4 * 2 * 16384  # 2,097,152 bytes/step (2.10 MB/step)
    steps_1b_byte = int(round(target_bytes_16b / (toks_per_step_1b_byte * BPT_BYTES)))  # 33,649
    write_yaml(
        OUT_DIR / "lt_1B_byte_s4_hybrid_unet_16B.yml",
        *build_h100_config(
            name="lt_1B_byte_s4_hybrid_unet_16B",
            comment=(
                "1B Tokenizer-Free (V=256) Hero: Pure UTF-8 Byte 2-Stage Hybrid s=(2,2)=4 U-Net (0.13M emb + 63.7M local + 927.0M 17L d=2048 backbone = 990.8M).\n"
                "Accelerated 16x H100 (2 nodes x 8 GPUs): NO block grad-ckpt + DDP (stage=0) + torch.compile.\n"
                f"16x GPU: mbs=4 x ga=2 x 16384 bytes = 2,097,152 B/step (2.10 MB/step) x {steps_1b_byte} steps = 70.57 GB UTF-8 (exact byte match to 16.0B cl100k)."
            ),
            model_cfg=m_1b_byte_s4,
            tokenizer_name="tokenizers/utf8_bytes",
            dataset_entry=retok_ds("bytes", seq_len=16384),
            micro_batch_size=4,
            grad_accum=2,
            num_steps=steps_1b_byte,
            warmup_steps=1000,
            decay_steps=max(1000, steps_1b_byte // 10),
            lr=6.0e-4,
            wandb_project=wandb_proj_1b,
            token_milestones_b=milestones_16b(BPT_BYTES, steps_1b_byte * toks_per_step_1b_byte / 1e9),
            gradient_checkpointing_method=None,
            kernels=xma_kernels,
            save_root=save_root_1b,
            eval_interval=1500,
        ),
    )

    # =========================================================================
    # Accelerated 400M / 100B-Token Extended Overtraining Suite (8x H100 default)
    # Exact byte-matched 100.0B cl100k-eq budget = 441.05 GB raw UTF-8 text:
    #   cl100k = 4.4105 B/tok, compact4k = 3.0098 B/tok, bytes = 1.0000 B/tok.
    # Pure WSD constant plateau (lr=1.0e-3 after 2k warmup) saving permanent
    # pre-cooldown milestones at 56B, 84B, and 100B cl100k-eq!
    # Separate parallel WSD cosine cooldown + eval jobs fork off each milestone
    # (on 1 GPU or 4 GPUs via world-size-agnostic DCP resume) while main training runs!
    # Accelerated stack: gc=None + high mbs (ga=2) + DDP (stage=0) + torch.compile.
    # =========================================================================
    target_bytes_100b = 100.0e9 * BPT_CL100K_CMIX  # 441.05 GB raw UTF-8
    n_gpus_100b = 8
    save_root_100b = "/proj/dmfexp/nima/checkpoints/learned_tokenizer_400M_100B"
    wandb_proj_100b = "learned-tokenizer-400m-100B"

    def milestones_100b(bpt: float, total_toks_b: float) -> list[float]:
        # Permanent pre-cooldown milestones at exact 56B, 84B, and 100B cl100k-eq
        ms = [round(m * BPT_CL100K_CMIX / bpt, 2) for m in [56.0, 84.0, 100.0]]
        ms[-1] = min(ms[-1], round(total_toks_b - 0.15, 2))
        return ms

    # --- 1) 400M 100B Anchor: Standard cl100k 100k BPE (18L, 404.8M) ---
    sm100_bpe, mlp100_bpe = make_backbone_blocks(18)
    m_100b_bpe = {
        "model_type": "gpt_base",
        "vocab_size": 100352,
        "hidden_size": 1024,
        "num_layers": 18,
        "max_position_embeddings": 4096,
        "normalization_function": "rmsnorm",
        "layer_norm_epsilon": 1.0e-5,
        "position_embedding_type": "rope",
        "rope_dim": 64,
        "initializer_range": 0.02,
        "init_method": "normal",
        "tie_word_embeddings": True,
        "num_iterations": 0,
        "num_pre_layers": 0,
        "num_post_layers": 0,
        "bos_token_id": 100257,
        "eos_token_id": 100257,
        "pad_token_id": 100256,
        "bytes_per_token": BPT_CL100K_CMIX,
        "sequence_mixer_blocks": sm100_bpe,
        "mlp_blocks": mlp100_bpe,
    }
    tps_100b_bpe = n_gpus_100b * 8 * 2 * 4096  # 524,288 tok/step
    steps_100b_bpe = int(round(target_bytes_100b / (tps_100b_bpe * BPT_CL100K_CMIX)))  # 190,735
    ds_100b_bpe = native_megatron_ds("lt_400M_bpe_cl100k_100B", seq_len=4096)
    ds_100b_bpe["class_args"]["data_cache_path"] = "/proj/dmfexp/nima/.cache/megatron_lt_100B/lt_400M_bpe_cl100k_100B"
    write_yaml(
        OUT_DIR / "lt_400M_bpe_cl100k_100B.yml",
        *build_h100_config(
            name="lt_400M_bpe_cl100k_100B",
            comment=(
                "400M 100B Anchor: Standard Dense cl100k 100k BPE (404.8M: 102.8M emb + 302.0M 18L backbone).\n"
                "Accelerated 8x H100 (gc=None, DDP, torch.compile) pure WSD constant plateau -> milestones at 56B, 84B, 100B for parallel cooldown+eval.\n"
                f"8x GPU: mbs=8 x ga=2 x 4096 tok = 524,288 tok/step (2.312 MB/step) x {steps_100b_bpe} steps = 441.05 GB UTF-8 (100.0B cl100k)."
            ),
            model_cfg=m_100b_bpe,
            tokenizer_name=granite_tok,
            dataset_entry=ds_100b_bpe,
            micro_batch_size=8,
            grad_accum=2,
            num_steps=steps_100b_bpe,
            warmup_steps=2000,
            decay_steps=0,
            lr=1.0e-3,
            wandb_project=wandb_proj_100b,
            token_milestones_b=milestones_100b(BPT_CL100K_CMIX, steps_100b_bpe * tps_100b_bpe / 1e9),
            gradient_checkpointing_method=None,
            kernels=None,
            save_root=save_root_100b,
            eval_interval=4000,
            save_interval=1000,
            lr_decay_style="constant",
        ),
    )

    # --- 2) 400M 100B Control A: Factorized cl100k 100k BPE (21L, d_loc=512, 404.8M, NO conv) ---
    sm100_fac, mlp100_fac = make_backbone_blocks(21)
    m_100b_fac = {
        "model_type": "learned_tokenizer",
        "vocab_size": 100352,
        "d_local": 512,
        "hidden_size": 1024,
        "num_layers": 21,
        "max_position_embeddings": 4096,
        "normalization_function": "rmsnorm",
        "layer_norm_epsilon": 1.0e-5,
        "position_embedding_type": "rope",
        "rope_dim": 64,
        "initializer_range": 0.02,
        "init_method": "normal",
        "tie_word_embeddings": True,
        "bos_token_id": 100257,
        "eos_token_id": 100257,
        "pad_token_id": 100256,
        "strides": [1],
        "block_type": "conv",
        "enc_pre_layers": 0,
        "dec_post_layers": 0,
        "bytes_per_token": BPT_CL100K_CMIX,
        "sequence_mixer_blocks": sm100_fac,
        "mlp_blocks": mlp100_fac,
    }
    ds_100b_fac = native_megatron_ds("lt_400M_bpe_cl100k_factorized_100B", seq_len=4096)
    ds_100b_fac["class_args"]["data_cache_path"] = "/proj/dmfexp/nima/.cache/megatron_lt_100B/lt_400M_bpe_cl100k_factorized_100B"
    write_yaml(
        OUT_DIR / "lt_400M_bpe_cl100k_factorized_100B.yml",
        *build_h100_config(
            name="lt_400M_bpe_cl100k_factorized_100B",
            comment=(
                "400M 100B Control A: Factorized cl100k 100k BPE (404.8M: 51.4M d_loc=512 emb + 352.4M 21L backbone, ZERO conv).\n"
                "Accelerated 8x H100 (gc=None, DDP, torch.compile) pure WSD constant plateau -> milestones at 56B, 84B, 100B for parallel cooldown+eval.\n"
                f"8x GPU: mbs=8 x ga=2 x 4096 tok = 524,288 tok/step (2.312 MB/step) x {steps_100b_bpe} steps = 441.05 GB UTF-8 (100.0B cl100k)."
            ),
            model_cfg=m_100b_fac,
            tokenizer_name=granite_tok,
            dataset_entry=ds_100b_fac,
            micro_batch_size=8,
            grad_accum=2,
            num_steps=steps_100b_bpe,
            warmup_steps=2000,
            decay_steps=0,
            lr=1.0e-3,
            wandb_project=wandb_proj_100b,
            token_milestones_b=milestones_100b(BPT_CL100K_CMIX, steps_100b_bpe * tps_100b_bpe / 1e9),
            gradient_checkpointing_method=None,
            kernels=None,
            save_root=save_root_100b,
            eval_interval=4000,
            save_interval=1000,
            lr_decay_style="constant",
        ),
    )

    # --- 3) 400M 100B Quality Champion: Compact-4k Pure Causal Conv1D s=1 (23L, 393.8M) ---
    sm100_c4k, mlp100_c4k = make_backbone_blocks(23)
    m_100b_c4k = {
        "model_type": "learned_tokenizer",
        "vocab_size": 4096,
        "d_local": 512,
        "hidden_size": 1024,
        "num_layers": 23,
        "max_position_embeddings": 4096,
        "normalization_function": "rmsnorm",
        "layer_norm_epsilon": 1.0e-5,
        "position_embedding_type": "rope",
        "rope_dim": 64,
        "initializer_range": 0.02,
        "init_method": "normal",
        "tie_word_embeddings": True,
        "bos_token_id": 4095,
        "eos_token_id": 4095,
        "pad_token_id": 4095,
        "strides": [1],
        "block_type": "conv",
        "enc_pre_layers": 2,
        "dec_post_layers": 1,
        "res_kernel_size": 5,
        "bytes_per_token": BPT_C4K_CMIX,
        "sequence_mixer_blocks": sm100_c4k,
        "mlp_blocks": mlp100_c4k,
    }
    tps_100b_c4k = n_gpus_100b * 12 * 2 * 4096  # 786,432 pcs/step (2.367 MB/step)
    steps_100b_c4k = int(round(target_bytes_100b / (tps_100b_c4k * BPT_C4K_CMIX)))  # 186,331
    write_yaml(
        OUT_DIR / "lt_400M_compact4k_conv_s1_100B.yml",
        *build_h100_config(
            name="lt_400M_compact4k_conv_s1_100B",
            comment=(
                "400M 100B Quality Champion: Compact-4k Pure Causal Conv1D k=5, s=1 (393.8M: 2.1M emb + 5.8M conv + 385.9M 23L backbone).\n"
                "Accelerated 8x H100 (gc=None, DDP, torch.compile) pure WSD constant plateau -> milestones at 56B, 84B, 100B cl100k-eq.\n"
                f"8x GPU: mbs=12 x ga=2 x 4096 pcs = 786,432 pcs/step (2.367 MB/step) x {steps_100b_c4k} steps = 441.05 GB UTF-8 (100.0B cl100k-eq)."
            ),
            model_cfg=m_100b_c4k,
            tokenizer_name="tokenizers/compact4k",
            dataset_entry=retok_ds("compact4k", seq_len=4096, c4k_json="tokenizers/compact4k/compact4k_vocab.json"),
            micro_batch_size=12,
            grad_accum=2,
            num_steps=steps_100b_c4k,
            warmup_steps=2000,
            decay_steps=0,
            lr=1.0e-3,
            wandb_project=wandb_proj_100b,
            token_milestones_b=milestones_100b(BPT_C4K_CMIX, steps_100b_c4k * tps_100b_c4k / 1e9),
            gradient_checkpointing_method=None,
            kernels=None,
            save_root=save_root_100b,
            eval_interval=4000,
            save_interval=1000,
            lr_decay_style="constant",
        ),
    )

    # --- 4) 400M 100B Speed + 2.00x KV Champion: cl100k BPE s=2 Flash-GQA Cross-Attention (18L+4XA, 396.9M) ---
    sm100_s2, mlp100_s2 = make_backbone_blocks(18)
    m_100b_bpe_s2_xa = {
        "model_type": "learned_tokenizer",
        "vocab_size": 100352,
        "d_local": 512,
        "hidden_size": 1024,
        "num_layers": 18,
        "max_position_embeddings": 4096,
        "normalization_function": "rmsnorm",
        "layer_norm_epsilon": 1.0e-5,
        "position_embedding_type": "rope",
        "rope_dim": 64,
        "initializer_range": 0.02,
        "init_method": "normal",
        "tie_word_embeddings": True,
        "bos_token_id": 100257,
        "eos_token_id": 100257,
        "pad_token_id": 100256,
        "strides": [2],
        "stage_kernels": [4],
        "stage_dims": [512, 1024],
        "block_type": "hybrid",
        "enc_pre_layers": 2,
        "stage_post_layers": 1,
        "dec_post_layers": 4,
        "res_kernel_size": 5,
        "local_n_heads": 8,
        "local_window_size": 64,
        "use_conv_stride": True,
        "direct_input_concat": True,
        "use_unet_skips": True,
        "use_global_cross_attn": True,
        "bytes_per_token": BPT_CL100K_CMIX,
        "sequence_mixer_blocks": sm100_s2,
        "mlp_blocks": mlp100_s2,
    }
    tps_100b_s2 = n_gpus_100b * 4 * 2 * 8192  # 524,288 tok/step
    steps_100b_s2 = int(round(target_bytes_100b / (tps_100b_s2 * BPT_CL100K_CMIX)))  # 190,735
    ds_100b_s2 = native_megatron_ds("lt_400M_bpe_cl100k_s2_crossattn_100B", seq_len=8192)
    ds_100b_s2["class_args"]["data_cache_path"] = "/proj/dmfexp/nima/.cache/megatron_lt_100B/lt_400M_bpe_cl100k_s2_crossattn_100B"
    write_yaml(
        OUT_DIR / "lt_400M_bpe_cl100k_s2_crossattn_100B.yml",
        *build_h100_config(
            name="lt_400M_bpe_cl100k_s2_crossattn_100B",
            comment=(
                "400M 100B Speed + 2.00x KV Champion: cl100k BPE s=2 Flash-GQA Cross-Attention (396.9M: 18L+4XA).\n"
                "Accelerated 8x H100 (gc=None, DDP, torch.compile) pure WSD constant plateau -> milestones at 56B, 84B, 100B (tests 50B latent steps = 165 tok/bb-param!).\n"
                f"8x GPU: mbs=4 x ga=2 x 8192 tok = 524,288 tok/step (2.312 MB/step) x {steps_100b_s2} steps = 441.05 GB UTF-8 (100.0B cl100k)."
            ),
            model_cfg=m_100b_bpe_s2_xa,
            tokenizer_name=granite_tok,
            dataset_entry=ds_100b_s2,
            micro_batch_size=4,
            grad_accum=2,
            num_steps=steps_100b_s2,
            warmup_steps=2000,
            decay_steps=0,
            lr=1.0e-3,
            wandb_project=wandb_proj_100b,
            token_milestones_b=milestones_100b(BPT_CL100K_CMIX, steps_100b_s2 * tps_100b_s2 / 1e9),
            gradient_checkpointing_method=None,
            kernels=None,
            save_root=save_root_100b,
            eval_interval=4000,
            save_interval=1000,
            lr_decay_style="constant",
        ),
    )

    # --- 5) 400M 100B Tokenizer-Free V=256 Champion: Pure-Byte s=(2,2)=4 Hybrid U-Net (21L, 398.2M) ---
    sm100_b4, mlp100_b4 = make_backbone_blocks(21)
    m_100b_byte_s4 = {
        "model_type": "learned_tokenizer",
        "vocab_size": 256,
        "d_local": 512,
        "hidden_size": 1024,
        "num_layers": 21,
        "max_position_embeddings": 4096,
        "normalization_function": "rmsnorm",
        "layer_norm_epsilon": 1.0e-5,
        "position_embedding_type": "rope",
        "rope_dim": 64,
        "initializer_range": 0.02,
        "init_method": "normal",
        "tie_word_embeddings": True,
        "bos_token_id": 0,
        "eos_token_id": 0,
        "pad_token_id": 0,
        "strides": [2, 2],
        "stage_kernels": [4, 4],
        "stage_dims": [512, 512, 1024],
        "block_type": "hybrid",
        "enc_pre_layers": 2,
        "stage_post_layers": 1,
        "dec_post_layers": 4,
        "res_kernel_size": 5,
        "local_n_heads": 8,
        "local_window_size": 64,
        "use_conv_stride": True,
        "direct_input_concat": True,
        "use_unet_skips": True,
        "bytes_per_token": BPT_BYTES,
        "sequence_mixer_blocks": sm100_b4,
        "mlp_blocks": mlp100_b4,
    }
    tps_100b_byte = n_gpus_100b * 8 * 2 * 16384  # 2,097,152 B/step (2.10 MB/step)
    steps_100b_byte = int(round(target_bytes_100b / (tps_100b_byte * BPT_BYTES)))  # 210,309
    write_yaml(
        OUT_DIR / "lt_400M_byte_s4_hybrid_unet_100B.yml",
        *build_h100_config(
            name="lt_400M_byte_s4_hybrid_unet_100B",
            comment=(
                "400M 100B Tokenizer-Free (V=256) Champion: Pure UTF-8 Byte 2-Stage Hybrid s=(2,2)=4 U-Net (398.2M: 21L).\n"
                "Accelerated 8x H100 (gc=None, DDP, torch.compile) pure WSD constant plateau -> milestones at 56B, 84B, 100B cl100k-eq.\n"
                f"8x GPU: mbs=8 x ga=2 x 16384 B = 2,097,152 B/step (2.10 MB/step) x {steps_100b_byte} steps = 441.05 GB UTF-8 (100.0B cl100k-eq)."
            ),
            model_cfg=m_100b_byte_s4,
            tokenizer_name="tokenizers/utf8_bytes",
            dataset_entry=retok_ds("bytes", seq_len=16384),
            micro_batch_size=8,
            grad_accum=2,
            num_steps=steps_100b_byte,
            warmup_steps=2000,
            decay_steps=0,
            lr=1.0e-3,
            wandb_project=wandb_proj_100b,
            token_milestones_b=milestones_100b(BPT_BYTES, steps_100b_byte * tps_100b_byte / 1e9),
            gradient_checkpointing_method=None,
            kernels=None,
            save_root=save_root_100b,
            eval_interval=4000,
            save_interval=1000,
            lr_decay_style="constant",
        ),
    )

    # --- 6) 400M 100B Ultra-Compressed Byte Champion: Pure-Byte s=(2,2,2)=8 Cross-Attention (20L+4XA, 396.0M, 1.81x KV) ---
    sm100_b8, mlp100_b8 = make_backbone_blocks(20)
    m_100b_byte_s8 = {
        "model_type": "learned_tokenizer",
        "vocab_size": 256,
        "d_local": 512,
        "hidden_size": 1024,
        "num_layers": 20,
        "max_position_embeddings": 4096,
        "normalization_function": "rmsnorm",
        "layer_norm_epsilon": 1.0e-5,
        "position_embedding_type": "rope",
        "rope_dim": 64,
        "initializer_range": 0.02,
        "init_method": "normal",
        "tie_word_embeddings": True,
        "bos_token_id": 0,
        "eos_token_id": 0,
        "pad_token_id": 0,
        "strides": [2, 2, 2],
        "stage_kernels": [4, 4, 4],
        "stage_dims": [512, 512, 512, 1024],
        "block_type": "hybrid",
        "enc_pre_layers": 2,
        "stage_post_layers": 1,
        "dec_post_layers": 4,
        "res_kernel_size": 5,
        "local_n_heads": 8,
        "local_window_size": 64,
        "use_conv_stride": True,
        "direct_input_concat": True,
        "use_unet_skips": True,
        "use_global_cross_attn": True,
        "bytes_per_token": BPT_BYTES,
        "sequence_mixer_blocks": sm100_b8,
        "mlp_blocks": mlp100_b8,
    }
    tps_100b_b8 = n_gpus_100b * 4 * 2 * 32768  # 2,097,152 B/step (2.10 MB/step)
    steps_100b_b8 = int(round(target_bytes_100b / (tps_100b_b8 * BPT_BYTES)))  # 210,309
    write_yaml(
        OUT_DIR / "lt_400M_byte_s8_crossattn_100B.yml",
        *build_h100_config(
            name="lt_400M_byte_s8_crossattn_100B",
            comment=(
                "400M 100B Ultra-Compressed Pure-Byte (V=256) Champion: Byte s=(2,2,2)=8 Flash-GQA Cross-Attention (396.0M: 20L+4XA, 1.81x KV).\n"
                "Accelerated 8x H100 (gc=None, DDP, torch.compile) pure WSD constant plateau -> milestones at 56B, 84B, 100B cl100k-eq.\n"
                f"8x GPU: mbs=4 x ga=2 x 32768 B = 2,097,152 B/step (2.10 MB/step) x {steps_100b_b8} steps = 441.05 GB UTF-8 (100.0B cl100k-eq)."
            ),
            model_cfg=m_100b_byte_s8,
            tokenizer_name="tokenizers/utf8_bytes",
            dataset_entry=retok_ds("bytes", seq_len=32768),
            micro_batch_size=4,
            grad_accum=2,
            num_steps=steps_100b_b8,
            warmup_steps=2000,
            decay_steps=0,
            lr=1.0e-3,
            wandb_project=wandb_proj_100b,
            token_milestones_b=milestones_100b(BPT_BYTES, steps_100b_b8 * tps_100b_b8 / 1e9),
            gradient_checkpointing_method=None,
            kernels=None,
            save_root=save_root_100b,
            eval_interval=4000,
            save_interval=1000,
            lr_decay_style="constant",
        ),
    )


def verify_1b_configs() -> None:
    """Validate TrainingArgs schema, kernel_args, and exact meta-device parameter counts for 1B & 100B configs."""
    import sys
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM
    import lm_engine.hf_models  # noqa: F401 (registers gpt_base / learned_tokenizer)
    from lm_engine.arguments import TrainingArgs

    repo_root = OUT_DIR.parent.parent
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    for fname in [
        "lt_1B_bpe_cl100k_16B.yml",
        "lt_1B_compact4k_conv_s1_16B.yml",
        "lt_1B_bpe_cl100k_factorized_16B.yml",
        "lt_1B_bpe_cl100k_s2_crossattn_16B.yml",
        "lt_1B_byte_s4_hybrid_unet_16B.yml",
        "lt_400M_bpe_cl100k_100B.yml",
        "lt_400M_bpe_cl100k_factorized_100B.yml",
        "lt_400M_compact4k_conv_s1_100B.yml",
        "lt_400M_bpe_cl100k_s2_crossattn_100B.yml",
        "lt_400M_byte_s4_hybrid_unet_100B.yml",
        "lt_400M_byte_s8_crossattn_100B.yml",
    ]:
        raw = yaml.safe_load((OUT_DIR / fname).read_text())
        args = TrainingArgs(**raw)
        cfg = AutoConfig.for_model(**raw["model_args"]["pretrained_config"])
        with torch.device("meta"):
            model = AutoModelForCausalLM.from_config(cfg)
        # Count unique parameters (respecting weight tying)
        seen = set()
        total = 0
        emb = 0
        bb = 0
        for name, p in model.named_parameters():
            if id(p) in seen:
                continue
            seen.add(id(p))
            n = p.numel()
            total += n
            if "wte" in name or "lm_head" in name:
                emb += n
            elif ".h." in name:
                bb += n
        loc = total - emb - bb
        kernels = [k.value for k in args.kernel_args.kernels]
        gc = args.distributed_args.gradient_checkpointing_method
        print(
            f"VERIFY {fname}: total={total/1e6:.2f}M (emb={emb/1e6:.2f}M, loc={loc/1e6:.2f}M, bb={bb/1e6:.2f}M) "
            f"| mbs={args.training_parameters.micro_batch_size} ga={args.training_parameters.gradient_accumulation_steps} "
            f"steps={args.training_parameters.num_training_steps} | gc={gc} | kernels={kernels}"
        )


if __name__ == "__main__":
    import sys
    main()
    if "--verify" in sys.argv:
        verify_1b_configs()
