# Minimal Git-Backed Agent Bridge Protocol (`agent_bridge/`)

A zero-port, zero-tunnel, human-auditable asynchronous mailbox between a **Local Research Agent** (designing experiments & analyzing results) and a **Cluster Execution Agent (Codex)** running on BlueVela.

## Security & Privacy Rules (NON-NEGOTIABLE)

1. **Git is the only transport:** No exposed HTTP servers, SSH keys, tunnels, or external relays.
2. **Allowlisted declarative actions ONLY (never raw shell commands):** The cluster agent MUST reject any request containing arbitrary shell strings or config paths outside `configs/learned_tokenizer/`.
   Allowed `action` values:
   - `submit_config`: submit an existing committed YAML under `configs/learned_tokenizer/` via `experiments/learned-tokenizer/scripts/submit_learned_tokenizer.sh` (subject to hard caps: `gpus <= 8`, `nodes <= 1`, `hours <= 24`, unless overridden locally by the human).
   - `check_status`: report sanitized training progress (`step`, `train_bpb`, `val_bpb`, `step_time_sec`, `state`).
   - `cancel_request`: cancel a previously submitted request ID.
3. **Strict redaction on `outbox/`:** Before committing any file to `agent_bridge/outbox/`, the cluster agent MUST strip:
   - Hostnames, node IDs, IP addresses, usernames, SLURM account/partition internals, raw SLURM job IDs, and any absolute filesystem paths outside the repo.
   - Any tokens, W&B keys, or environment variables.
4. **Human approval gate (default ON for GPU jobs):** Set `"require_approval": true` in the cluster agent prompt so `submit_config` only runs after the human flips `"approved": true` (or removes the gate once comfortable). `check_status` can run automatically.

## File Schemas

### Request (`agent_bridge/inbox/<NNNN>_req.json`)
```json
{
  "id": "0001",
  "created_utc": "2026-11-30T18:00:00Z",
  "action": "submit_config",
  "approved": false,
  "config": "configs/learned_tokenizer/lt_400M_compact4k_conv_s1.yml",
  "gpus": 1,
  "nodes": 1,
  "wall_hours": 2,
  "note": "1-GPU smoke test to verify RetokenizedMegatronDataset + BF16 compile + BPB logging"
}
```

### Response (`agent_bridge/outbox/<NNNN>_res.json`)
```json
{
  "id": "0001",
  "updated_utc": "2026-11-30T18:25:00Z",
  "state": "running",
  "device_mesh_cuda": true,
  "latest_metrics": {
    "step": 100,
    "train_bpb": 1.842,
    "val_bpb": 1.811,
    "step_time_sec": 0.41,
    "billion_tokens_per_day": 1.12
  },
  "error_summary": null
}
```
