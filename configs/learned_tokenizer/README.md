# Learned-Tokenizer 400M Configs (`configs/learned_tokenizer/`)

All cluster documentation, SLURM submission scripts, recommended arms, and the minimal Git-backed `agent_bridge/` mailbox now live in:

**[`experiments/learned-tokenizer/`](../../experiments/learned-tokenizer/README.md)**

Quick submit (zero downloads, zero extra disk — reads existing BlueVela shard `web-nemotron-cc-hq-p2_0`):
```bash
experiments/learned-tokenizer/scripts/submit_smoke_1gpu.sh configs/learned_tokenizer/lt_400M_compact4k_conv_s1.yml
experiments/learned-tokenizer/scripts/submit_all_400m_arms.sh 8 gpu-mid
```
To regenerate all YAML configs after editing `generate_configs.py`:
```bash
python configs/learned_tokenizer/generate_configs.py
```
