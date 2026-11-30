# USE THIS CONFIG — Recommended 32B 400M Learned-Tokenizer Suite

All 6 core 400M arms are parameter-matched (`394–406M` total), share an identical **4,096 backbone latent context**, train on an exact byte-matched **152.0 GB UTF-8 budget (`32.0B` cl100k-equivalent tokens)** using BlueVela's existing **4-shard `cmix` Nemotron-CC + Math blend** (`0.35 p2_0 + 0.35 p2_1 + 0.15 megamath + 0.15 finemath` — **0 downloads, 0 extra disk**), run `FSDP-2 stage: 0` + `block` gradient checkpointing + `bf16` + `torch.compile`, log to W&B project **`learned-tokenizer-400m-32B`** (including exact apple-to-apple `train-bpb` / `val-bpb`), and checkpoint every `500` steps (`max_to_keep: 2`, byte-matched permanent milestones at **`4B, 8B, 16B, 24B, 32B`** cl100k-eq + `load_args.load_path` auto-resume on `--requeue`).

## Recommended 6-Arm Plan: 8 GPUs (1 Node) per Arm in 2 Waves

### Wave 1 — 4 Arms × 8 GPUs = **32 GPUs** (fills BlueVela `gpu-mid` 32-GPU cap)

| Arm | Config (`configs/learned_tokenizer/...`) | Vocab | Total | Emb | Tok/Pyr | Backbone (`d=1024`) | Raw Seq | B / Latent | KV Compression vs cl100k | Role |
| :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :--- |
| **1** | `lt_400M_bpe_cl100k.yml` | 100,352 | 404.8M | 102.8M | 0.0M | 18L (302.0M) | 4,096 tok | 4.75 | **1.00×** | **Anchor Baseline**: native Granite/cl100k 100k BPE (`MegatronDataset`) |
| **2** | `lt_400M_compact4k_conv_s1.yml` | 4,096 | 393.8M | 2.1M | 5.8M | 23L (385.9M) | 4,096 pcs | 3.33 | 0.70× | **Quality Ceiling**: #1 BPC + tiny 4k vocab (beat 77M cl100k at 1 GB) |
| **3** | `lt_400M_compact4k_s2_hybrid.yml` | 4,096 | 395.0M | 2.1M | 23.8M | 22L (369.1M) | 8,192 pcs | **6.65** | **1.40×** | **Moderate Compression**: 1-stage stride-2 hybrid U-Net (~27.3 KB/seq) |
| **4** | `lt_400M_compact4k_s4_pyramid.yml` | 4,096 | 395.4M | 2.1M | 40.9M | 21L (352.4M) | 16,384 pcs | **13.30** | **2.80×** | **Continuous Pyramid (Inference Speedup)**: 2-stage `s=(2,2)` latent space (~54.5 KB/seq!) |

### Wave 2 — 2 Arms × 8 GPUs = **16 GPUs**

| Arm | Config (`configs/learned_tokenizer/...`) | Vocab | Total | Emb | Tok/Pyr | Backbone (`d=1024`) | Raw Seq | B / Latent | KV Compression vs cl100k | Role |
| :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :--- |
| **5** | `lt_400M_compact4k_s4_fsq16k_pyramid.yml` | 4,096 | 405.9M | 2.1M | 68.2M | 20L (335.6M) | 16,384 pcs | **13.30** | **2.80×** | **Discrete High-Codebook FSQ Pyramid**: 2-stage `s=(2,2)` with `16,384` codes/level (`levels=[8,8,8,8,4]`, `fsq_alpha=0.05` anti-collapse) |
| **6** | `lt_400M_byte_s4_hybrid_unet.yml` | 256 | 398.2M | 0.1M | 45.7M | 21L (352.4M) | 16,384 B | 4.00 | 0.84× | **Universal Tokenizer-Free UTF-8**: pure byte 2-stage `s=(2,2)` U-Net (multimodal-extensible) |

*(Optional extras kept in `configs/learned_tokenizer/`: `lt_400M_bpe_gpt2.yml` (50k BPE) and `lt_400M_compact4k_w4_s1.yml` (LocalAttn W=4).)*

## Why Include Both `s=(2,2)` Pyramids (Stable-Diffusion-Style Latent Inference)?

- Just as Stable Diffusion's latent autoencoder enables dramatically faster generation by running the heavy backbone on a compressed latent grid, our 2-stage `Compact-4k s=(2,2)` pyramids pack **13.30 raw UTF-8 bytes into every single backbone latent** — **2.80× fewer backbone KV-cache entries and 2.80× fewer heavy backbone forward passes per byte generated** than `cl100k` BPE (and **~7.8× smaller quadratic attention matrix** for long contexts!).
- Comparing Arm 4 (**Continuous `s=(2,2)` Pyramid**) directly against Arm 5 (**High-Codebook FSQ-16k `s=(2,2)` Pyramid**, `16,384` discrete codes/level with `fsq_alpha=0.05` and no collapse-inducing aux code CE) at **32B tokens** cleanly answers whether a large discrete codebook (`16k` codes vs. our earlier `2k` prototype) closes the BPC gap while preserving discrete latent tokens for speculative/parallel decoding!

## Checkpointing & W&B Details (Matches `experiments/boltzmann-moe/`)

- **W&B Project:** `learned-tokenizer-400m-32B` (uses existing BlueVela W&B login; run name = config stem).
- **Checkpoint root:** `/proj/dmfexp/nima/checkpoints/learned_tokenizer_32B/<run_name>/`
- **Rolling checkpoints:** `save_interval: 500`, `max_to_keep: 2` (~15–20 min cadence on 8× H100/H200; preemption loses at most ~15 min).
- **Permanent hard-linked milestones:** Exact byte-matched snapshots at **`19, 38, 76, 114, 152 GB` UTF-8** (= `4B, 8B, 16B, 24B, 32B` cl100k tokens; `5.71, 11.42, 22.84, 34.26, 45.65B` Compact-4k pieces; `18.99, 37.98, 75.96, 113.94, 151.91B` raw bytes).
- **Preemption-safe auto-resume:** Every YAML sets `load_args.load_path` to its `save_path` (fresh runs start cleanly from step 0; requeued runs resume automatically from `latest_checkpointed_iteration.json`).
