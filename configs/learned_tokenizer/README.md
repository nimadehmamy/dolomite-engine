# Learned-Tokenizer 400M Suite on BlueVela SLURM (ZERO Downloads / ZERO Extra Disk!)

Parameter-matched (~400M total) H100/H200 scaling suite comparing standard subword BPE baselines against our top 3 Learned-Tokenizer architectures on BlueVela's **already-existing 10.4B-token (~49 GB) Nemotron-CC web shard**:
```text
/proj/dmfexp/datasets-shared/granite-4-cmix-FULL/web-nemotron-cc-hq-p2_0
```
- **ZERO downloads & ZERO extra cluster disk space:** `RetokenizedMegatronDataset` (`lm_engine/data/retokenized_megatron.py`) reads the existing Megatron `.bin/.idx` shard read-only and maps each token ID via an exact lossless in-RAM lookup table (`~0.32 ms/sample` = `3,000+ samples/s/worker` for `compact4k`; `~0.77 ms/sample` for `bytes`).
- All arms share identical `99 / 0.5 / 0.5` disjoint document splits, identical **4,096 backbone context**, `FSDP-2 stage: 0`, `block` gradient checkpointing, `bf16`, `torch.compile`, preemption-safe `load_args` auto-resume, and automatic apple-to-apple `bpb` logging to W&B & stderr.
- *(Want actual FineWeb-Edu instead? Swap `existing_shard` in `generate_configs.py` to `/proj/datasets/archive/web_deduped/fineweb-edu/<shard>` and re-run `python configs/learned_tokenizer/generate_configs.py`.)*

## Model Arms (Exact Parameter Match, Same 4096 Backbone Context)

| Config | Model Arm | Vocab $V$ | Total Params | Emb / Head | Local Tok/Detok | Backbone (`d=1024, I=4096`) | Raw Input Len | Bytes / Latent |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `lt_400M_bpe_cl100k.yml` | Baseline #0a: Granite/cl100k 100k BPE (native) | 100,352 | 404.79M | 102.76M | 0.00M | 18L (302.03M) | 4,096 tok | 4.75 |
| `lt_400M_bpe_gpt2.yml` | Baseline #0b: GPT-2 50k BPE | 50,304 | 403.88M | 51.51M | 0.00M | 21L (352.36M) | 4,096 tok | 4.62 |
| `lt_400M_compact4k_conv_s1.yml` | **Winner #1**: Compact-4k Pure-Conv (`k=5, s=1`) | 4,096 | 393.80M | 2.10M | 5.78M | 23L (385.92M) | 4,096 pcs | 3.33 |
| `lt_400M_compact4k_w4_s1.yml` | **Winner #1b**: Compact-4k Local-Attn (`W=4, s=1`) | 4,096 | 398.71M | 2.10M | 10.69M | 23L (385.92M) | 4,096 pcs | 3.33 |
| `lt_400M_compact4k_s2_hybrid.yml` | **Winner #2**: Compact-4k Stride-2 Hybrid U-Net | 4,096 | 394.99M | 2.10M | 23.75M | 22L (369.14M) | 8,192 pcs | **6.65** |
| `lt_400M_byte_s4_hybrid_unet.yml` | **Winner #3**: Pure UTF-8 Byte 2-Stage Hybrid `s=(2,2)` | 256 | 398.22M | 0.13M | 45.72M | 21L (352.36M) | 16,384 B | 4.00 |

## Quickstart on BlueVela SLURM (`--account=slurm_grp_ebm`)

**No data download or preprocessing needed — just pull and submit:**
```bash
cd /proj/dmfexp/nima/Code/dolomite-engine
git fetch origin && git checkout -f -B nima-learned-tokenizer origin/nima-learned-tokenizer

# Launch 8x GPU runs on gpu-mid (preemption-safe via --requeue + load_args):
scripts/slurm/submit_learned_tokenizer.sh configs/learned_tokenizer/lt_400M_bpe_cl100k.yml
scripts/slurm/submit_learned_tokenizer.sh configs/learned_tokenizer/lt_400M_bpe_gpt2.yml
scripts/slurm/submit_learned_tokenizer.sh configs/learned_tokenizer/lt_400M_compact4k_conv_s1.yml
scripts/slurm/submit_learned_tokenizer.sh configs/learned_tokenizer/lt_400M_compact4k_s2_hybrid.yml
scripts/slurm/submit_learned_tokenizer.sh configs/learned_tokenizer/lt_400M_byte_s4_hybrid_unet.yml

# Optional: non-preemptable gpu-high (1 node x 8 GPUs):
scripts/slurm/submit_learned_tokenizer.sh configs/learned_tokenizer/lt_400M_compact4k_conv_s1.yml 8 1 gpu-high slurm_grp_ebm_high_1n

# Optional: 1x GPU quick smoke check before launching all arms:
scripts/slurm/submit_learned_tokenizer.sh configs/learned_tokenizer/lt_400M_compact4k_conv_s1.yml 1 1 gpu-mid
```
*(Logs write to `~/slurm_logs/<jobname>_<jobid>.err`; verify CUDA init with `grep -m1 DeviceMesh ~/slurm_logs/<jobname>_<jobid>.err`.)*
