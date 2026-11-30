# Learned-Tokenizer 400M FineWeb-Edu Suite (`dolomite-engine` / `lm_engine` on BlueVela SLURM)

Parameter-matched (~400M total) H100/H200 scaling suite comparing standard subword BPE baselines against our top 3 Learned-Tokenizer architectures (all with `model_type: learned_tokenizer`, native `Block` backbone, FSDP-2 `stage: 0`, `block` gradient checkpointing, `bf16`, `torch.compile`, preemption-safe `load_args` auto-resume, and automatic apple-to-apple `bpb` logging to W&B & stderr).

## Model Arms (Exact Parameter Match, Same 4096 Backbone Context)

| Config | Model Arm | Vocab $V$ | Total Params | Emb / Head | Local Tok/Detok | Backbone (`d=1024, I=4096`) | Raw Input Len | Bytes / Latent |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `lt_400M_bpe_gpt2.yml` | Baseline #0a: GPT-2 BPE | 50,304 | 403.88M | 51.51M | 0.00M | 21L (352.36M) | 4,096 tok | 4.62 |
| `lt_400M_bpe_cl100k.yml` | Baseline #0b: cl100k / Granite BPE | 100,352 | 404.79M | 102.76M | 0.00M | 18L (302.03M) | 4,096 tok | 4.75 |
| `lt_400M_compact4k_conv_s1.yml` | **Winner #1**: Compact-4k Pure-Conv (`k=5, s=1`) | 4,096 | 393.80M | 2.10M | 5.78M | 23L (385.92M) | 4,096 pcs | 3.33 |
| `lt_400M_compact4k_w4_s1.yml` | **Winner #1b**: Compact-4k Local-Attn (`W=4, s=1`) | 4,096 | 398.71M | 2.10M | 10.69M | 23L (385.92M) | 4,096 pcs | 3.33 |
| `lt_400M_compact4k_s2_hybrid.yml` | **Winner #2**: Compact-4k Stride-2 Hybrid U-Net | 4,096 | 394.99M | 2.10M | 23.75M | 22L (369.14M) | 8,192 pcs | **6.65** |
| `lt_400M_byte_s4_hybrid_unet.yml` | **Winner #3**: Pure UTF-8 Byte 2-Stage Hybrid `s=(2,2)` | 256 | 398.22M | 0.13M | 45.72M | 21L (352.36M) | 16,384 B | 4.00 |

## Quickstart on BlueVela SLURM (`--account=slurm_grp_ebm`)

### 1. Pull this branch on BlueVela
```bash
cd /proj/dmfexp/nima/Code/dolomite-engine
git fetch origin
git checkout nima-learned-tokenizer
mkdir -p "$HOME/slurm_logs"
```

### 2. Prepare Matched FineWeb-Edu Megatron Splits (Once, on login / CPU node)
Encodes the **exact same documents** from `HuggingFaceFW/fineweb-edu` (`sample-10BT`) into Megatron `.bin`/`.idx` shards for `gpt2`, `compact4k`, and `bytes` (and optionally `cl100k`), plus writes `meta.json` with exact `bytes_per_token`:
```bash
source /proj/dmfexp/nima/Code/nanoGPT-og/.venv/bin/activate
PYTHONPATH=$PWD python tools/data/prepare_fineweb_learned_tok.py \
    --out-dir /proj/dmfexp/nima/datasets/fineweb_edu_lt_10BT \
    --compact4k-vocab tokenizers/compact4k/compact4k_vocab.json \
    --subset sample-10BT \
    --max-train-gb 46.5 \
    --val-mb 32.0 \
    --tokenizers gpt2 compact4k bytes \
    --format megatron
```

### 3. Submit on 1×–32× H100/H200 via SLURM (`slurm_grp_ebm`)
Use the convenience wrapper (auto-creates `$HOME/slurm_logs` and sets `--account=slurm_grp_ebm`, `--gres=gpu:<N>`, `--cpus-per-task`, `--mem`, `--requeue`, `--open-mode=append`):
```bash
# 8x GPU single node on gpu-mid (default, preemption-safe auto-resume):
scripts/slurm/submit_learned_tokenizer.sh configs/learned_tokenizer/lt_400M_bpe_gpt2.yml
scripts/slurm/submit_learned_tokenizer.sh configs/learned_tokenizer/lt_400M_compact4k_conv_s1.yml
scripts/slurm/submit_learned_tokenizer.sh configs/learned_tokenizer/lt_400M_compact4k_s2_hybrid.yml
scripts/slurm/submit_learned_tokenizer.sh configs/learned_tokenizer/lt_400M_byte_s4_hybrid_unet.yml

# Optional: non-preemptable gpu-high (1 node x 8 GPUs):
scripts/slurm/submit_learned_tokenizer.sh configs/learned_tokenizer/lt_400M_compact4k_conv_s1.yml 8 1 gpu-high slurm_grp_ebm_high_1n

# Optional: 32x GPU (4 nodes x 8 GPUs):
scripts/slurm/submit_learned_tokenizer.sh configs/learned_tokenizer/lt_400M_compact4k_conv_s1.yml 8 4 gpu-mid
```
Or call `sbatch` directly:
```bash
sbatch --account=slurm_grp_ebm --partition=gpu-mid --gres=gpu:8 --cpus-per-task=64 --mem=400G \
    --job-name=lt-c4k-conv scripts/slurm/pretrain_learned_tokenizer.sbatch \
    configs/learned_tokenizer/lt_400M_compact4k_conv_s1.yml
```
*(Note: `lm_engine` training logs go to stderr: `tail -f ~/slurm_logs/lt-c4k-conv_<jobid>.err` and check `grep -m1 DeviceMesh` to verify CUDA init.)*

### 4. Verify Exact Zero-Leakage Causality Anytime
```bash
PYTHONPATH=$PWD python tests/hf_models/single_gpu/learned_tokenizer_test.py
```
