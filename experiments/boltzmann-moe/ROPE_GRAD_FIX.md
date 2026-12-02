# Exact energy-attention gradient under RoPE (`energy_exact_rope_grad`) — NOT APPLIED

**Audience:** a Claude session working in `dolomite-engine`.
**Status (2026-10-08):** proposal only. The patch `rope_grad_fix.patch` (next to this file) is
**not applied** and nothing is committed. **Ask the user to approve before applying it.**
Written against branch `main`, commit `de75a298` ("Add S2: 12S all-Switch d=1280 ...").
(The request said branch `nima`; the checkout was on `main` at writing time — re-run
`git apply --check` on whatever branch you are on.)

---

## 1. Problem

`EnergyAttention_QK` treats its output as the gradient of the attention energy

    E_t = -LSE_{j<=t}( beta * q_t . k_j ),   q_t = R_t W_Q x_t,   k_j = R_j W_K x_j,

where `R_t` is the RoPE rotation at position t. The analytic gradient is

    grad_{x_t} E_t (Q-role)       = -beta * W_Q^T R_t^T  sum_j alpha_tj k_j
    grad_{x_t} E_t (self-K, j=t)  = -beta * W_K^T R_t^T  alpha_tt q_t
    grad_{x_B} sum_A E_A (K-role) = -beta * W_K^T R_B^T  sum_{A>=B} alpha_AB q_A

The code computes `y = softmax(q k^T) k` on the **RoPE-rotated** q, k and then contracts `y`
directly with W_Q (`einsum("bhts,hcs->btc", y, W_Q)`), i.e. it uses `W_Q^T y` instead of
`W_Q^T R_t^T y`. Same for the self-K diagonal (`W_K^T alpha_tt q_t`) and the full K-role
(`W_K^T alpha^T q`). With RoPE on, R_t != I, so **the analytic step is not grad E**: the
"energy descent" update is a rotated (position-dependent) version of the true gradient.
With NoPE / `rope_cos_sin=None` it is exact.

Fix: apply `R_t^T` (rotation by -theta_t) to the vector before the W_Q^T / W_K^T contraction,
at the position the vector belongs to (query position t for the Q-role and self-K terms,
key position B for the K-role term).

`beta` (attention multiplier) is still dropped from the step — absorbed by the learned
projection Π. That is intentional and unchanged.

### Inverse rotation in dolomite's RoPE convention

`lm_engine/hf_models/modeling_utils/position_embedding/rope.py`:
- `apply_rotary_pos_emb` (line 110) uses the **rotate_half** convention (not interleaved):
  `x*cos + rotate_half(x)*sin`, `rotate_half(x) = cat(-x2, x1)` (line 128).
- cos/sin are built from `cat(freqs, freqs)` (line 53), so sin is identical on both halves;
  hence `apply_rotary_pos_emb(x, (cos, -sin))` is **exactly** the transpose of the forward
  map. This also holds with YaRN (`mscale` multiplies cos and sin together → transpose
  still = negate sin).
- Partial RoPE: if `rope_dim < head_dim`, the **first** `head_dim - rope_dim` dims are NoPE
  and the **last** `rope_dim` dims rotate. `apply_rotary_pos_emb` already does this split, so
  the inverse via `(cos, -sin)` respects it automatically.
- cos/sin come from `mixins/dense/base.py::_get_rope_cos_sin` (line ~518) as
  `cos[position_ids].unsqueeze(1)` → `(B, 1, T, rope_dim)`, indexed by the **query**
  positions. That is the right index for the inverse too (see KV-cache below).
- The boltzmann-moe configs use `rope_dim: 64 = head_dim` (full RoPE), rotate_half.

## 2. Config → class trace (boltzmann-moe)

Example `configs/iclr_flops/iclr_hop_K32_top2.yml` (the recommended config,
`USE_THIS_CONFIG.md`): `model_type: energy`, `position_embedding_type: rope`, `rope_dim: 64`,
blocks 1–6 `softmax_attention` + MLP (GPT prefix), block 7 `sequence_mixer_type:
energy_attention` + `mlp_type: EnergyFF_BoltzmannMoE` × 6 iterations,
`energy_proj_type: dual_unconstrained`, `torch_compile: true`, no flash kernel, no
padding-free.

- `models/energy/layer.py::EnergyBlock.__init__` (line ~581) → `get_sequence_mixer(...)`
- `modeling_utils/sequence_mixer_blocks/__init__.py:197` → `EnergyAttention_QK`
  (`sequence_mixer_type: energy_attention`), `:220` → `BoltzmannMoE_Energy_Attention`
  (`boltzmann_moe_energy_attention`, K experts each an `EnergyAttention_QK`)
- `models/energy/layer.py:434` `PairedUnitMoE` (`boltzmann_moe_paired_unit`) builds its own
  `EnergyAttention_QK` experts (construction site ~line 745–771).
- `EnergyBlock.forward` (layer.py ~823–900) calls `self.attn(ln_x, ...)` and, for the
  descent projections (`psd_anti`, `unconstrained`, ...), adds
  `self.attn.k_role_grad` (`energy_unified_grad`, line 889) or
  `self.attn.k_role_self_diagonal` (`energy_self_k_diag` / `energy_full_per_token_grad`,
  line 893).
  **Note:** the `dual_unconstrained` branch (layer.py:860) uses only `attn_out` (Q-role) — it
  never adds the self-K diagonal. So for all `iclr_*` / `boltzmann_moe` configs (all
  `dual_unconstrained`) the patch affects only the Q-role forward. For `psd_anti` configs
  (`configs/iclr_26/ablations`, `configs/cmix`, EGPT-RL FET with
  `energy_full_per_token_grad`) it affects both terms.
- `EnergyBlock.forward_gradient` (layer.py:949) calls `self.attn(...)` → inherits the fix.

## 3. Every place a RoPE-rotated vector is projected back by W_Q / W_K

All in `lm_engine/hf_models/modeling_utils/sequence_mixer_blocks/energy_attention.py`
(line numbers = unpatched `de75a298`):

| # | where | what | layout at that point | fix |
|---|---|---|---|---|
| 1 | `forward`, flash-attn path, padding-free, **line 337** | `einsum("hts,hcs->tc", attn_output, W_Q)` | `attn_output` is `[total_q, H, d_h]` before the permute (= query layout when RoPE was applied, line 214) | unrope **before** `permute(1,0,2)` |
| 2 | `forward`, flash-attn path, padded, **line 340** | `einsum("bhts,hcs->btc", attn_output, W_Q)` | after `transpose(1,2)` → `[B,H,T,d_h]` | unrope after the transpose |
| 3 | `forward`, SDPA / TPU path, **line 374** | `einsum("bhts,hcs->btc", attn_output, W_Q)` | `[B,H,T,d_h]` | unrope before einsum (**this is the path the boltzmann-moe configs run**) |
| 4 | `k_role_self_diagonal`, **line 456→462** | `alpha_tt * q_t` contracted with W_K | `[B,H,T,d_h]`, index = query pos t | unrope `out` |
| 5 | `k_role_grad`, **line 504→510** | `alpha^T @ q` contracted with W_K | `[B,H,Tk,d_h]`, row index = key pos B | unrope `out_K` (with the same cos/sin: row B ↔ position B) |

Not touched (correct already / not a back-projection):
- `add_wv_wo` branches (W_O on W_V values — no W_Q/W_K back-projection; not an exact-RoPE
  gradient form anyway).
- `energy_per_token` (line 512) — the energy itself, used as the autograd reference.
- Register attention-balance side-softmax (line ~262) — measurement only.
- `BoltzmannMoE_Energy_Attention` / `PairedUnitMoE` routing — they just mix the experts'
  outputs; only the flag pass-through is added.

## 4. What the patch changes

`rope_grad_fix.patch` (unified diff, 5 files, `git apply --check` passes on `de75a298`):

1. `lm_engine/hf_models/config/__init__.py` — new kwarg/attr `energy_exact_rope_grad: bool = False`
   (next to `energy_full_per_token_grad`). Saved in `config.json`; old configs without the key
   get `False`.
2. `.../sequence_mixer_blocks/energy_attention.py`
   - `EnergyAttention_QK.__init__(..., exact_rope_grad: bool = False)`; stored as
     `self.exact_rope_grad`; shown in `extra_repr`.
   - new `EnergyAttention_QK._unrope(x, rope_cos_sin)`: identity unless
     `exact_rope_grad and position_embedding_type == "rope" and rope_cos_sin is not None`;
     else `apply_rotary_pos_emb(x, (cos, -sin))`.
   - applied at the 5 sites in the table above.
   - `BoltzmannMoE_Energy_Attention.__init__(..., exact_rope_grad=False)` passed to experts.
3. `.../sequence_mixer_blocks/__init__.py` — `get_sequence_mixer` passes
   `exact_rope_grad=getattr(config, "energy_exact_rope_grad", False)` to
   `EnergyAttention_QK` and `BoltzmannMoE_Energy_Attention`.
4. `lm_engine/hf_models/models/energy/layer.py` — `PairedUnitMoE.__init__(..., exact_rope_grad=False)`
   forwarded to its `EnergyAttention_QK` experts; `EnergyBlock` passes
   `getattr(config, 'energy_exact_rope_grad', False)`.
5. New test `experiments/boltzmann-moe/tests/test_exact_rope_grad.py` (fp64, CPU):
   - Q-role + self-K diagonal vs autograd of the per-token energy (off-diagonal keys frozen),
     and Q-role + `k_role_grad` vs autograd of Σ_t E_t (all keys live), for full
     (`rope_dim = head_dim`) and partial (`rope_dim = head_dim/2`) RoPE.
     Asserts `max|beta*analytic + autograd| < 1e-10` with the flag, `> 1e-3` without.
   - Flag is a bit-exact no-op with NoPE / `rope_cos_sin=None`.
   - Config plumbing: the flag reaches all `EnergyAttention_QK` (plain + Boltzmann-MoE experts).

Verified (on a scratch copy of `lm_engine`, not in this repo): test passes; measured
max errors — flag off: 7.57 (full K-role) / 6.29 (self-K diag) at rope_dim=16, 5.80 / 5.03
at rope_dim=8 (test uses inflated weights, std 0.4, so absolute numbers are large); flag on:
≤ 3e-14. With the flag at its default (False), `forward`, `k_role_grad`,
`k_role_self_diagonal` outputs were **bit-identical** to the unpatched code (fp64,
RoPE on).

## 5. Step-by-step for the dolomite Claude session

0. **Get user approval** to apply the patch (it edits core model code shared by every energy
   run). Check you are on a compute node (`hostname` → `pN-rM-nK`), else use bsub.
1. `cd /proj/dmfexp/nima/Code/dolomite-engine && git status && git log -1`
   (make sure the 4 lm_engine files have no local edits).
2. `git apply --check experiments/boltzmann-moe/rope_grad_fix.patch`
   - If it fails (the code moved), apply by hand following the table in §3: the change is
     one helper (`_unrope`) and one line before each of the 5 einsums.
3. `git apply experiments/boltzmann-moe/rope_grad_fix.patch`
4. Test:
   ```bash
   source /proj/dmfexp/nima/Code/nanoGPT-og/.venv/bin/activate
   export PYTHONPATH=/proj/dmfexp/nima/Code/dolomite-engine:$PYTHONPATH
   cd /proj/dmfexp/nima/Code/dolomite-engine
   python experiments/boltzmann-moe/tests/test_exact_rope_grad.py   # expect "ALL PASS"
   ```
   Also re-run the NanoFET↔dolomite equivalence test (flag default must keep it green):
   `cd /proj/dmfexp/nima/Code/GPT-experiments/.claude/worktrees/egpt-interpret && uv run python models_base/test_nanofet.py`.
5. Commit on a branch with a message referencing this file (only if the user asks to commit).
6. To use it: add `energy_exact_rope_grad: true` under `model_args.pretrained_config` in a
   **new** config (do not edit existing configs — project rule). Smoke-test a short run
   (`CUDA_LAUNCH_BLOCKING=1`, few hundred steps) before a full launch.

## 6. Checkpoint compatibility

- **Flag off (default) = identical behaviour**, bit-exact; all existing checkpoints and
  configs are unaffected (old `config.json` files have no key → False).
- **Flag on changes the dynamics** (the update direction at every energy iteration changes;
  no new parameters). An existing checkpoint trained with the flag off should be evaluated
  with the flag **off**; turning it on for a trained model is a distribution shift — only do
  it with fine-tuning (and then `load_optimizer` as usual; nothing in the state dict changes).
- Fair comparison = retrain from scratch with flag on vs off at matched everything.

## 7. Evidence (from the NanoFET port, GPT-experiments repo)

- Reference "before": `models_base/fet.py` (`EnergyAttention_QK.forward`,
  `k_role_self_diagonal`) mirrors dolomite exactly (`models_base/test_nanofet.py` imports the
  dolomite classes and checks numerical equivalence).
- "After": `models_base/egpt_interpret_models/frozen_context.py` (`exact_rope_grad`,
  `_unrope`, used in `forward`, `k_role_self_diagonal`, `grad_terms`).
- Unit test `models_base/egpt_interpret_models/test_frozen_context.py::test_exact_rope_grad`:
  max error vs autograd > 1e-3 without, < 1e-5 with.
- Empirical (`projects/EGPT-interpret/RESULTS.md`, 2026-10-08, "exact_rope_grad matters for the
  evolving model"): pure single-block FET on a CoT code-trace task (`ct_cotq`, d=256, N=6
  iterations, 6k steps, 3 seeds): exact match **0.602 → 0.787 ± 0.016**, target CE
  **0.0148 → 0.0061** with the fix. Frozen-context arms unaffected.
  Caveat: small model, synthetic task, pure-FET (no GPT prefix). Not yet tested at
  boltzmann-moe scale (d=768, 6 GPT + 1 EGPT×6, web data) — that is the experiment to run.

## 8. Caveats / not covered

- **KV-cache / generation:** handled implicitly. With `past_key_values`, `query` covers only the
  new positions and `rope_cos_sin` is indexed by those positions; the attention output has the
  query's positions, so `_unrope` with the same cos/sin is correct. Not separately tested with a
  cache; `k_role_self_diagonal` / `k_role_grad` do not take a cache (they recompute over `x`),
  so with cached decoding the self-K / K-role terms see only the current chunk — that is a
  pre-existing limitation, unchanged by this patch.
- **Flash-attn 2/3 and padding-free paths:** patched (sites 1–2) but **not exercised by the
  test** (CPU, SDPA). For padding-free, `_unrope` is applied in the `[total_q, H, d_h]` layout,
  the same layout in which RoPE was applied to `query`, so cos/sin broadcast identically. Verify
  on GPU if you enable those kernels.
- **TPU path:** goes through site 3; untested.
- **`torch_compile: true`:** the change is a Python-bool branch plus elementwise ops; should
  compile fine but not verified under compile.
- **`EnergyGradMixedHeadAttention`** (`sequence_mixer_blocks/mixed_head_attention.py:261`,
  `sequence_mixer_type: energy_grad_mixed_head_attention`) has the **same inexactness**
  (`einsum(attn_e, W_Q_e)` on RoPE'd Q_e/K_e, line 237) and is **not patched** — not used by the
  boltzmann-moe configs. Same fix applies (unrope `attn_e` before line 261) if needed.
  `MixedHeadAttention` (`mixed_head_energy_descent`) uses W_O and is not affected.
- **Attention multiplier mismatch (pre-existing, not changed):** the SDPA path (line 360)
  does not pass `scale=`, so it uses `1/sqrt(head_dim)` regardless of
  `attention_multiplier`; `k_role_*` and `energy_per_token` also hard-code `1/sqrt(head_dim)`.
  Some configs set `attention_multiplier: 0.0884` with head_dim 64 — that value is ignored on
  the SDPA path. Unrelated to RoPE; flagging only.
- `add_wv_wo: true` paths are left alone (no W_Q/W_K back-projection).
