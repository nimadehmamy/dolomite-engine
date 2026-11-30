# USE THIS CONFIG — Recommended 400M Learned-Tokenizer Arms

All 400M arms are parameter-matched (~394–405M total), share an identical **4,096 backbone context**, run `FSDP-2 stage: 0` + `block` gradient checkpointing + `bf16` + `torch.compile`, auto-resume cleanly on `--requeue` (`load_args.load_path`), and log exact apple-to-apple `train-bpb` / `val-bpb` to W&B & stderr.

## Recommended Core 5-Arm Suite (~46.2 GB Raw UTF-8 Matched Budget on 8× H100/H200)

| Priority | Config (`configs/learned_tokenizer/...`) | Vocab | Total | Emb | Local Tok | Backbone (`d=1024`) | Raw Seq | B / Latent | Role |
| :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **P0** | `lt_400M_compact4k_conv_s1.yml` | 4,096 | 393.8M | 2.1M | 5.8M | 23L (385.9M) | 4,096 pcs | 3.33 | **Primary Winner #1**: best speed/VRAM/BPC Pareto (beat GPT-2 & 77M cl100k at 1 GB FineWeb-Edu) |
| **P0** | `lt_400M_bpe_cl100k.yml` | 100,352 | 404.8M | 102.8M | 0.0M | 18L (302.0M) | 4,096 tok | 4.75 | **Baseline #0a**: native Granite/cl100k 100k BPE (`MegatronDataset`) |
| **P0** | `lt_400M_bpe_gpt2.yml` | 50,304 | 403.9M | 51.5M | 0.0M | 21L (352.4M) | 4,096 tok | 4.62 | **Baseline #0b**: standard 50k GPT-2 BPE (`RetokenizedMegatronDataset`) |
| **P1** | `lt_400M_compact4k_s2_hybrid.yml` | 4,096 | 395.0M | 2.1M | 23.8M | 22L (369.1M) | 8,192 pcs | **6.65** | **Winner #2**: highest throughput + **1.44× longer byte context than BPE** |
| **P1** | `lt_400M_byte_s4_hybrid_unet.yml` | 256 | 398.2M | 0.1M | 45.7M | 21L (352.4M) | 16,384 B | 4.00 | **Winner #3**: pure tokenizer-free UTF-8 / multimodal-extensible U-Net |
| *Opt* | `lt_400M_compact4k_w4_s1.yml` | 4,096 | 398.7M | 2.1M | 10.7M | 23L (385.9M) | 4,096 pcs | 3.33 | LocalAttn `W=4` variant (`−0.003 BPC` vs `conv_s1` at 1 GB, ~14% slower) |

## Why Continuous Latents Remain the Default (Not `PyramidFSQLM` / Residual-FSQ)

Controlled RTX 4090 WikiText-103 benchmarks (6 `PyramidFSQLM` runs + 4 Residual-FSQ 2/8-stage runs) showed:
- Continuous `Compact-4k s=1` (`1.2739 BPC`) and `s=2` (`1.3096 BPC`) beat `PyramidFSQLM` (`1.5845–1.6670 BPC`) and 8-stage Residual-FSQ (`1.4212 BPC`) by **−0.11 to −0.37 BPC**.
- Pure byte continuous `Hybrid s=4 U-Net` (`1.5508 BPC`) beat `PyramidFSQLM` `K=2 s=4` (`1.9251 BPC`) and `K=3 s=8` (`2.1283 BPC`) by **−0.37 to −0.58 BPC**.
- Discrete FSQ pyramids suffer from top-level codebook collapse under U-Net skips + aux CE (`L2_used=1`) unless stabilized by AE pretraining or residual bypass, and even with healthy codebooks (`L1_ppl=2148`, `L2_ppl=292`), continuous latents remain decisively stronger for single-stage autoregressive LMs.
