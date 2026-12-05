# Unforgetful — 400M / 32B-Token BlueVela Scaling Suite (`dolomite-engine`)

Native `lm_engine` integration of **Unforgetful: Hybrid SWA + Outer Recurrent-Register Transformers** (`model_type: unforgetful` in `lm_engine/hf_models/models/unforgetful/`).

All 400M configs train on the **exact same `152.0 GB` UTF-8 (`32.0B` cl100k-equivalent) BlueVela 4-shard `cmix` Nemotron-CC + Math blend**, WSD cosine schedule, FSDP-2, block gradient checkpointing, `bf16`, and `torch.compile` settings as `configs/learned_tokenizer/`, enabling direct apples-to-apples comparisons against the 20-model 400M / 32B leaderboard (`Shared BPB`, `Avg11`, `MMLU`, `GSM8K`, `WT-PPL`).

## Existing 400M / 32B Anchors (from `learned-conv-tokenizer`)
- **`lt_400M_bpe_cl100k`** (`404.79M`, 18L, full 4096 attn): `Shared BPB 0.7744`, `Avg11 49.69`, `MMLU 26.05`, `WT-PPL 25.98`
- **`lt_400M_compact4k_conv_s1`** (`393.80M`, 23L, full 4096 attn): Wave-1 #1 compact4k anchor

## Unforgetful 400M / 32B Arms (`configs/unforgetful/`)

| Config | Track | Layers | Window / Chunk / Stride | Memory | Params |
| :--- | :--- | ---: | :--- | :--- | ---: |
| `uf_400M_bpe_cl100k_swa_lstm_W256_32B.yml` | `bpe_cl100k` | 18 | `W=256, C=512, S=256` (16× smaller win) | 16 Outer LSTM | `406.1M` |
| `uf_400M_bpe_cl100k_swa_lstm_W512_32B.yml` | `bpe_cl100k` | 18 | `W=512, C=1024, S=512` (8× smaller win, 7 ch) | 16 Outer LSTM | `406.1M` |
| `uf_400M_bpe_cl100k_swa_W256_32B.yml` | `bpe_cl100k` | 18 | `W=256, C=4096, S=4096` (pure SWA control) | None | `404.8M` |
| `uf_400M_compact4k_swa_lstm_W256_32B.yml` | `compact4k` | 23 | `W=256, C=512, S=256` (16× smaller win) | 16 Outer LSTM | `398.6M` |
| `uf_400M_compact4k_swa_lstm_W512_32B.yml` | `compact4k` | 23 | `W=512, C=1024, S=512` (8× smaller win, 7 ch) | 16 Outer LSTM | `398.6M` |

## Launch & Eval Commands (BlueVela)

```bash
# Submit flagship cl100k Hybrid SWA+LSTM runs + SWA-256 control
bash experiments/unforgetful/scripts/submit_unforgetful_400m.sh all-cl100k

# Submit compact4k 23L Cognitive Core runs
bash experiments/unforgetful/scripts/submit_unforgetful_400m.sh all-compact4k

# Run identical 15-task evaluation + Shared BPB on any finished checkpoint:
sbatch experiments/learned-tokenizer/scripts/eval_learned_tokenizer.sbatch \
  /proj/dmfexp/nima/checkpoints/unforgetful_32B/uf_400M_bpe_cl100k_swa_lstm_W256_32B/step_61070
```
