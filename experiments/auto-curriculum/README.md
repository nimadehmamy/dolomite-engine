# Running 350M WSD Baseline vs. Softened ZPD+LP & Compact-4k Experiments in `lm_engine` (`vela-fsdp-pretrain`)

This guide provides everything needed to run apples-to-apples **350M Causal LM** pretraining comparisons in `thinkahead/dolomite-engine` (`vela-fsdp-pretrain` branch, `lm_engine/training/`):

1. **350M `bpe_cl100k` WSD Static-Blend Baseline:** `configs/auto_curriculum/ac_350M_bpe_cl100k_wsd.yml`
2. **350M `bpe_cl100k` WSD + Softened `ZPD+LP`:** `configs/auto_curriculum/ac_350M_bpe_cl100k_zpd_lp.yml`
3. **350M `compact4k_conv_s1` WSD Static-Blend Baseline:** `configs/auto_curriculum/ac_350M_compact4k_conv_s1_wsd.yml`
4. **350M `compact4k_conv_s1` WSD + Softened `ZPD+LP`:** `configs/auto_curriculum/ac_350M_compact4k_conv_s1_zpd_lp.yml`

*(400M reference configs `configs/learned_tokenizer/lt_400M_{bpe_cl100k,compact4k_conv_s1}.yml` are also ported to `vela-fsdp-pretrain`, and all 350M configs are mirrored in `LM-experiments/projects/auto-curriculum/configs/` via `projects/auto-curriculum/scripts/train/generate_350m_lm_engine_configs.py`.)*

---

## 1. Architecture & Learning-Rate Scaling from the 400M Anchors

Both 350M model families are scaled cleanly by depth from their validated 400M anchors at fixed width (`d=1024`, `I=4096` SwiGLU, `16` heads, `rope_dim=64`):

| Hyperparameter | 400M `bpe_cl100k` | **350M `bpe_cl100k`** | 400M `compact4k_conv_s1` | **350M `compact4k_conv_s1`** |
| :--- | :---: | :---: | :---: | :---: |
| `model_type` | `gpt_base` | **`gpt_base`** | `learned_tokenizer` | **`learned_tokenizer`** |
| Tokenizer (`vocab_size`) | `granite-4.0-tiktoken` (`100,352`) | **`100,352`** | `compact4k` (`4,096`, `d_local=512`) | **`4,096` (`d_local=512`)** |
| Local Conv Stack | — | — | `enc=2, dec=1, k=5, s=1` (`5.78M`) | **`enc=2, dec=1, k=5, s=1` (`5.78M`)** |
| `num_layers` (`d=1024, I=4096`) | `18` | **`15`** | `23` | **`20`** |
| Tied Embedding Params | `102.76M` | **`102.76M`** | `2.10M` | **`2.10M`** |
| Non-Embedding Backbone Params | `302.03M` | **`251.69M`** | `385.92M` | **`335.59M`** |
| **Total Unique Params** | **`404.79M`** | **`354.45M`** | **`393.80M`** | **`343.46M`** |
| Global Batch (`seq_len=4096`) | `524,288` tok/step | **`524,288` tok/step** | `786,432` pcs/step (`2.62 MB`) | **`786,432` pcs/step (`2.62 MB`)** |
| **Peak Learning Rate (`lr`)** | `1.0e-3` (`0.0010`) | **`1.1e-3` (`0.0011`)** | `1.0e-3` (`0.0010`) | **`1.1e-3` (`0.0011`)** |

### Peak LR Scaling (`0.0010` $\to$ `0.0011`)
Following inverse-square-root non-embedding backbone scaling ($\eta \propto N_{\text{bb}}^{-0.5}$, calibrated across our 400M `1.0e-3` and 1B `6.0e-4` anchors):
- **`bpe_cl100k` (18L $\to$ 15L):** $1.0 \times 10^{-3} \sqrt{302.03\text{M} / 251.69\text{M}} = 1.0954 \times 10^{-3} \approx \mathbf{0.0011}$
- **`compact4k_conv_s1` (23L $\to$ 20L):** $1.0 \times 10^{-3} \sqrt{385.92\text{M} / 335.59\text{M}} = 1.0724 \times 10^{-3} \approx \mathbf{0.0011}$

---

## 2. Native WSD (Warmup–Stable–Decay) Schedule in `vela-fsdp-pretrain`

**WSD is natively built into `lm_engine/training/optimization/lr_scheduler/cosine.py` (`CosineScheduler` & `_LRScheduler`)** via `num_constant_steps`:

```yaml
lr_scheduler_args:
  lr_decay_style: cosine        # "cosine" (WSD w/ cosine cooldown), "linear" (WSD w/ linear cooldown), or "constant"
  lr_decay_factor: 0.1          # final min_lr = lr_decay_factor * lr (0.1 -> 1.1e-4)
  num_warmup_steps: 2000        # Phase 1 (Warmup): linear ramp 0 -> 1.1e-3
  num_constant_steps: 52963     # Phase 2 (Stable): constant plateau at 1.1e-3 (50300 for compact4k_conv_s1)
  num_decay_steps: 6107         # Phase 3 (Decay):  final 10% cooldown 1.1e-3 -> 1.1e-4 (5811 for compact4k_conv_s1)
```

- Always ensure `num_warmup_steps + num_constant_steps + num_decay_steps == training_parameters.num_training_steps`.
- Keeping LR constant across the 86.7% `stable` plateau prevents LR-decay confounding in `ZPD+LP` learning-progress probes, and `freeze_during_lr_decay: true` freezes curriculum weights automatically once `global_step > num_warmup_steps + num_constant_steps`.

---

## 3. Ported Modules in `vela-fsdp-pretrain`

1. **Softened `ZPD+LP` Auto-Curriculum:**
   - `lm_engine/training/arguments/__init__.py`: `ZPDLPArgs` (`zpd_lp_args:` top-level YAML block) + rolling `max_to_keep` / `token_milestones_b` on `SaveArgs`.
   - `lm_engine/training/data/megatron/zpd_lp_dataset.py`: `SoftenedZPDLPScheduler`, `DynamicZPDLPMegatronDataset` (OS shared-memory `weights_shm`), `ZPDLPController`, `get_zpd_lp_megatron_dataloaders`, and `get_zpd_lp_retokenized_dataloaders` (supporting **both** `MegatronDataset` and `RetokenizedMegatronDataset`).
   - `lm_engine/training/model_wrapper/base.py`: `@torch._dynamo.disable` `_maybe_compute_zpd_probe_score` (chunked 2048-token fp32 CE `<0.85 GB` VRAM, zero training-graph overhead) + `bytes_per_token` $\to$ `bpb` metric logging.
   - `lm_engine/training/train.py` & `lm_engine/training/checkpointing/__init__.py`: Step-0 + periodic `probe_interval` probing, `metadata["zpd_lp_state"]` serialization, and fresh-start preemption-safe `load_args` handling.
2. **`compact4k_conv_s1` Learned Tokenizer Stack:**
   - `tokenizers/compact4k/` & `lm_engine/tokenizers/compact4k.py`: `ExactLUTCompact4kTokenizer` (exact training-matched LUT tokenizer for downstream evaluation).
   - `lm_engine/training/data/retokenized_megatron.py`: Zero-disk on-the-fly lossless LUT `RetokenizedMegatronDataset`.
   - `lm_engine/training/models/learned_tokenizer/`: `LearnedTokenizerConfig`, `LearnedTokenizerModel`, `LearnedTokenizerForCausalLM`, and strictly causal local Conv1D / LocalAttn / U-Net blocks (`blocks.py`), registered in `hf_adapter.py` with `LLMAdapter_HF` save/load and KV-cached + bounded local lookback `generate()`.

---

## 4. Step-by-Step Instructions to Run Experiments

### Step 0: Environment & Pre-Flight Verification
```bash
cd /path/to/dolomite-engine   # checked out on `zpd-lp-compact4k` / `vela-fsdp-pretrain`
source /proj/dmfexp/nima/Code/nanoGPT-og/.venv/bin/activate
export PYTHONPATH="$PWD:${PYTHONPATH:-}"

# Run unit, schema, causality, and ZPD+LP integration tests
pytest tests/configs_test.py tests/megatron_data_test.py tests/zpd_lp_and_compact4k_test.py -v
```

Before launching full 32B-token runs under your own account, update `data_cache_path` (for `MegatronDataset`), `save_args.save_path`, `load_args.load_path`, and `logging_args.wandb_args` to paths under `/proj/dmfexp/$USER/...`.

### Step 1: Launch on BlueVela SLURM (`gpu-low` or `gpu-mid`, `--account=slurm_grp_ebm`)
```bash
# 1. 350M cl100k BPE — WSD Static Baseline vs. Softened ZPD+LP (8 GPUs each)
scripts/bluevela/submit_vela.sh configs/auto_curriculum/ac_350M_bpe_cl100k_wsd.yml 8 1 gpu-low
scripts/bluevela/submit_vela.sh configs/auto_curriculum/ac_350M_bpe_cl100k_zpd_lp.yml 8 1 gpu-low

# 2. 350M Compact-4k Conv (s=1) — WSD Static Baseline vs. Softened ZPD+LP (8 GPUs each)
scripts/bluevela/submit_vela.sh configs/auto_curriculum/ac_350M_compact4k_conv_s1_wsd.yml 8 1 gpu-low
scripts/bluevela/submit_vela.sh configs/auto_curriculum/ac_350M_compact4k_conv_s1_zpd_lp.yml 8 1 gpu-low
```
*(Note: `pretrain_vela.sbatch` includes `#SBATCH --requeue` and preemption-safe checkpoint auto-resume, which is especially important on `gpu-low`. To preserve exact global batch size on 4 or 2 GPUs, export `AUTO_SCALE_GA=1` before calling `submit_vela.sh`.)*

### Step 2: Direct `torchrun` Invocation (Non-SLURM / Interactive Node)
```bash
torchrun --standalone --nnodes=1 --nproc_per_node=8 \
    -m lm_engine.training.train \
    --config configs/auto_curriculum/ac_350M_bpe_cl100k_zpd_lp.yml
```

### Step 3: Unsharding Checkpoints for Downstream Evaluation
```bash
python -m lm_engine.training.unshard --config unshard_config.yml
```
For `compact4k_conv_s1` checkpoints, load the exact training-matched tokenizer via `from lm_engine.tokenizers import load_eval_tokenizer`.
