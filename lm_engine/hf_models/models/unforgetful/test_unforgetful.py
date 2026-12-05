#!/usr/bin/env python3
"""Comprehensive verification suite for `model_type: unforgetful` in `dolomite-engine`.

Verifies:
  1. HF AutoConfig / AutoModelForCausalLM registration (`model_type="unforgetful"`)
  2. Strict causality (zero future leak & proven cross-chunk register propagation)
  3. Bit-for-bit train-vs-generate parity for short (T < C), exact-boundary (T == C),
     multi-chunk non-divisible (T = C + S + 3), AND left-padded batched prompts
  4. Forward + backward + CausalLMModelMixin loss + block gradient checkpointing
  5. HF save_pretrained / from_pretrained round-trip equivalence
  6. Exact parameter counts and TrainingArgs YAML validation of all 5 400M / 32B configs
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import torch
import yaml
from transformers import AutoConfig, AutoModelForCausalLM

import lm_engine.hf_models  # noqa: F401  (triggers register_model_classes)
from lm_engine.arguments import TrainingArgs
from lm_engine.gradient_checkpointing import apply_gradient_checkpointing
from lm_engine.enums import GradientCheckpointingMethod


def make_tiny_config(**overrides):
    n_layers = overrides.pop("num_layers", 3)
    base = dict(
        model_type="unforgetful",
        vocab_size=96,
        hidden_size=64,
        num_layers=n_layers,
        max_position_embeddings=64,
        normalization_function="rmsnorm",
        layer_norm_epsilon=1e-5,
        position_embedding_type="rope",
        rope_dim=16,
        initializer_range=0.02,
        init_method="normal",
        tie_word_embeddings=True,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
        chunk_size=16,
        chunk_stride=8,
        swa_window=8,
        n_registers=4,
        memory_type="lstm",
        sequence_mixer_blocks=[
            dict(sequence_mixer_type="softmax_attention", num_attention_heads=4, num_key_value_heads=4, add_bias=False)
            for _ in range(n_layers)
        ],
        mlp_blocks=[
            dict(mlp_type="MLP", activation_function="swiglu", intermediate_size=128, add_bias=False)
            for _ in range(n_layers)
        ],
    )
    base.update(overrides)
    return AutoConfig.for_model(**base)


@torch.no_grad()
def test_causality_and_parity() -> None:
    torch.manual_seed(0)
    for name, kw in [
        ("swa_lstm_W8", dict(chunk_size=16, chunk_stride=8, swa_window=8, n_registers=4, memory_type="lstm")),
        ("lstm_fullchunk", dict(chunk_size=16, chunk_stride=8, swa_window=None, n_registers=4, memory_type="lstm")),
        ("lstm_lean_W8", dict(chunk_size=16, chunk_stride=8, swa_window=8, n_registers=4, memory_type="lstm_lean", lstm_bottleneck=16)),
        ("swa_stateless", dict(chunk_size=16, chunk_stride=8, swa_window=8, n_registers=0, memory_type="stateless")),
        ("gqa_swa_lstm", dict(
            chunk_size=16, chunk_stride=8, swa_window=8, n_registers=4, memory_type="lstm",
            sequence_mixer_blocks=[
                dict(sequence_mixer_type="softmax_attention", num_attention_heads=4, num_key_value_heads=2, add_bias=False)
                for _ in range(3)
            ],
        )),
    ]:
        cfg = make_tiny_config(**kw)
        model = AutoModelForCausalLM.from_config(cfg).eval()

        # 1. Strict causality + long-range propagation past chunk_size
        x1 = torch.randint(3, 90, (2, 32))
        out1 = model(input_ids=x1).logits
        for p in (7, 15, 16, 23, 25):
            x2 = x1.clone()
            x2[:, p] = (x2[:, p] + 1) % 90 + 3
            out2 = model(input_ids=x2).logits
            max_leak = (out1[:, :p] - out2[:, :p]).abs().max().item()
            assert max_leak < 1e-5, f"[{name}] Causality leak at p={p}: {max_leak}"

        x_first = x1.clone()
        x_first[:, 0] = (x_first[:, 0] + 1) % 90 + 3
        out_first = model(input_ids=x_first).logits
        # Position 24..31 is in Chunk 2 (local window starts at 16), strictly disjoint from token 0
        diff_far = (out1[:, 24:] - out_first[:, 24:]).abs().max().item()
        if cfg.n_registers == 0:
            assert diff_far < 1e-5, f"[{name}] Stateless leaked token 0: {diff_far}"
        else:
            assert diff_far > 1e-6, f"[{name}] Memory did NOT propagate token 0: {diff_far}"

        # 2. Exact bit-for-bit train-vs-generate parity for short, boundary, and multi-chunk non-divisible prompts
        for prompt_len in (6, 16, 27):
            prompts = torch.randint(3, 90, (2, prompt_len))
            gen = model.generate(prompts, max_new_tokens=14, temperature=0.0, eos_token_id=None)
            par_logits = model(input_ids=gen[:, :-1]).logits
            par_preds = par_logits[:, prompt_len - 1 :, :].argmax(dim=-1)
            gen_toks = gen[:, prompt_len:]
            assert torch.equal(par_preds, gen_toks), f"[{name}] Parity mismatch at prompt_len={prompt_len}"

        # 3. Left-padded batched generate parity (lm-eval-harness generate_until style)
        p0 = torch.randint(3, 90, (1, 19))
        p1 = torch.randint(3, 90, (1, 12))
        g0 = model.generate(p0, max_new_tokens=10, temperature=0.0, eos_token_id=None)
        g1 = model.generate(p1, max_new_tokens=10, temperature=0.0, eos_token_id=None)
        pad1 = torch.cat([torch.zeros((1, 7), dtype=torch.long), p1], dim=1)
        batched_in = torch.cat([p0, pad1], dim=0)
        batched_am = torch.tensor([[1] * 19, [0] * 7 + [1] * 12], dtype=torch.long)
        gb = model.generate(batched_in, attention_mask=batched_am, max_new_tokens=10, temperature=0.0, eos_token_id=None, pad_token_id=0)
        assert torch.equal(gb[0, 19:], g0[0, 19:]), f"[{name}] Left-padded batch sample 0 mismatch"
        assert torch.equal(gb[1, 19:], g1[0, 12:]), f"[{name}] Left-padded batch sample 1 mismatch"

        n_params = sum(p.numel() for p in model.parameters())
        print(f"[PASS] {name:16s} | params={n_params:>7,d} | causality + multi-len parity + batched left-pad OK")


def test_training_block_gc_and_roundtrip() -> None:
    torch.manual_seed(1)
    cfg = make_tiny_config()
    model = AutoModelForCausalLM.from_config(cfg)
    apply_gradient_checkpointing(
        model,
        GradientCheckpointingMethod.block,
        block_name=model._no_split_modules[0],
    )
    model.train()
    x = torch.randint(3, 90, (2, 32))
    out = model(input_ids=x, labels=x)
    assert out.loss is not None and torch.isfinite(out.loss), f"Invalid loss: {out.loss}"
    out.loss.backward()
    assert model.transformer.update_cell.w_ifog.weight.grad is not None
    assert model.transformer.update_cell.w_ifog.weight.grad.norm().item() > 0

    # Save & reload round-trip
    model.eval()
    with torch.no_grad():
        logits_before = model(input_ids=x).logits
    with tempfile.TemporaryDirectory() as tmp:
        model.save_pretrained(tmp)
        reloaded = AutoModelForCausalLM.from_pretrained(tmp).eval()
        with torch.no_grad():
            logits_after = reloaded(input_ids=x).logits
    assert torch.allclose(logits_before, logits_after, atol=1e-5), "save_pretrained/from_pretrained mismatch!"
    print(f"[PASS] Training + block GC (`UnforgetfulBlock`) + HF save/load round-trip OK (loss={out.loss.item():.4f})")


def test_400m_yaml_configs() -> None:
    repo_root = Path(__file__).resolve().parents[4]
    cfg_dir = repo_root / "configs" / "unforgetful"
    yamls = sorted(cfg_dir.glob("uf_400M_*.yml"))
    assert len(yamls) == 5, f"Expected 5 400M configs, found {len(yamls)}"
    print("\n=== Validating 400M / 32B YAML Configs (TrainingArgs + Exact Meta Param Count) ===")
    for yp in yamls:
        raw = yaml.safe_load(yp.read_text(encoding="utf-8"))
        # Validate full TrainingArgs schema
        _ = TrainingArgs(**raw)
        p_cfg = dict(raw["model_args"]["pretrained_config"])
        hf_cfg = AutoConfig.for_model(**p_cfg)
        with torch.device("meta"):
            m = AutoModelForCausalLM.from_config(hf_cfg)
        n_params = sum(p.numel() for p in m.parameters())
        print(
            f"[PASS] {yp.name:44s} | params={n_params/1e6:6.2f}M ({n_params:,d}) | "
            f"L={hf_cfg.num_layers:2d} C={hf_cfg.chunk_size:4d} S={hf_cfg.chunk_stride:4d} "
            f"W={str(hf_cfg.swa_window):>4s} R={hf_cfg.n_registers:2d} {hf_cfg.memory_type}"
        )


def main() -> int:
    test_causality_and_parity()
    test_training_block_gc_and_roundtrip()
    test_400m_yaml_configs()
    print("\nALL UNFORGETFUL DOLOMITE-ENGINE TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
