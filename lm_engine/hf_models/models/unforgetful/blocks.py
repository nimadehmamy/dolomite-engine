# **************************************************
# Unforgetful Building Blocks (FSDP-2 & torch.compile Native)
# **************************************************

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...modeling_utils import ParameterizedLinear
from ...parameter import mark_parameter_as_no_weight_decay
from .config import UnforgetfulConfig


class UnforgetfulRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
        mark_parameter_as_no_weight_decay(self.weight)

    def reset_parameters(self) -> None:
        nn.init.ones_(self.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).type_as(x) * self.weight


class ChunkRotaryEmbedding(nn.Module):
    """Chunk-relative RoPE applied strictly to content tokens `X_k` (never to register slots)."""

    def __init__(self, head_dim: int, max_seq_len: int = 4096, base: float = 10000.0) -> None:
        super().__init__()
        assert head_dim % 2 == 0, "head_dim must be even for RoPE"
        self.head_dim = head_dim
        self.base = float(base)
        inv_freq = 1.0 / (self.base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._build_cache(max_seq_len)

    def _build_cache(self, seq_len: int) -> None:
        t = torch.arange(seq_len, device=self.inv_freq.device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq)
        self.register_buffer("cos_cached", freqs.cos()[None, None, :, :], persistent=False)
        self.register_buffer("sin_cached", freqs.sin()[None, None, :, :], persistent=False)
        self.max_seq_len_cached = seq_len

    def forward(
        self, seq_len: int, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if seq_len > self.max_seq_len_cached or self.cos_cached.device != device:
            self.inv_freq = self.inv_freq.to(device)
            self._build_cache(max(seq_len, self.max_seq_len_cached))
        return (
            self.cos_cached[:, :, :seq_len, :].to(dtype=dtype),
            self.sin_cached[:, :, :seq_len, :].to(dtype=dtype),
        )


def apply_rotary_emb(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., ::2], x[..., 1::2]
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos
    return torch.stack((out1, out2), dim=-1).flatten(-2)


def build_chunk_attention_mask(
    n_read: int,
    n_content: int,
    n_write: int,
    device: torch.device,
    swa_window: int | None = None,
) -> torch.Tensor:
    """Boolean mask `(S, S)` (`True` = allowed) for `[M_read, X_k, M_write]`.

    - `M_read`  -> `M_read` only (zero future leakage from `X_k`!)
    - `X_k`     -> all `M_read` + causal `X_k` (optionally banded to `swa_window`)
    - `M_write` -> all `M_read`, all `X_k`, and all `M_write` (full bidirectional chunk read)
    """
    total = n_read + n_content + n_write
    mask = torch.zeros((total, total), dtype=torch.bool, device=device)

    r_end = n_read
    c_end = r_end + n_content

    if n_read > 0:
        mask[:r_end, :r_end] = True
    if n_content > 0:
        if n_read > 0:
            mask[r_end:c_end, :r_end] = True
        if swa_window is not None:
            idx = torch.arange(n_content, device=device)
            diff = idx[:, None] - idx[None, :]
            causal = (diff >= 0) & (diff < swa_window)
        else:
            causal = torch.tril(torch.ones((n_content, n_content), dtype=torch.bool, device=device))
        mask[r_end:c_end, r_end:c_end] = causal
    if n_write > 0:
        mask[c_end:, :] = True
    return mask


class UnforgetfulSwiGLU(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        std: float,
        res_std: float,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.w12 = ParameterizedLinear(hidden_size, 2 * intermediate_size, bias=False, std=std)
        self.w3 = ParameterizedLinear(intermediate_size, hidden_size, bias=False, std=res_std)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, val = self.w12(x).chunk(2, dim=-1)
        return self.w3(self.dropout(F.silu(gate) * val))


class UnforgetfulBlock(nn.Module):
    """Transformer block supporting `[M_read, X_k, M_write]` with GQA/MHA, content-only RoPE, and SDPA."""

    def __init__(self, config: UnforgetfulConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        mixer_cfg = config.sequence_mixer_blocks[layer_idx]
        mlp_cfg = config.mlp_blocks[layer_idx]

        self.num_heads = int(mixer_cfg.num_attention_heads)
        self.num_kv_heads = int(mixer_cfg.num_key_value_heads)
        assert self.hidden_size % self.num_heads == 0
        assert self.num_heads % self.num_kv_heads == 0
        self.head_dim = self.hidden_size // self.num_heads
        self.dropout = float(config.dropout)

        std = float(config.initializer_range)
        res_std = std / math.sqrt(2.0 * max(1, config.num_layers))
        rope_base = float(getattr(config, "rope_theta", 10000.0))

        self.ln_1 = UnforgetfulRMSNorm(self.hidden_size, eps=config.layer_norm_epsilon)
        qkv_dim = (self.num_heads + 2 * self.num_kv_heads) * self.head_dim
        self.qkv = ParameterizedLinear(self.hidden_size, qkv_dim, bias=False, std=std)
        self.proj = ParameterizedLinear(self.hidden_size, self.hidden_size, bias=False, std=res_std)
        self.rope = ChunkRotaryEmbedding(
            self.head_dim,
            max_seq_len=max(config.chunk_size, config.max_position_embeddings),
            base=rope_base,
        )

        self.ln_2 = UnforgetfulRMSNorm(self.hidden_size, eps=config.layer_norm_epsilon)
        self.mlp = UnforgetfulSwiGLU(
            hidden_size=self.hidden_size,
            intermediate_size=int(mlp_cfg.intermediate_size),
            std=std,
            res_std=res_std,
            dropout=self.dropout,
        )

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor,
        n_read: int,
        n_content: int,
    ) -> torch.Tensor:
        B, S, D = x.shape
        h = self.ln_1(x)
        qkv = self.qkv(h)

        q_dim = self.num_heads * self.head_dim
        kv_dim = self.num_kv_heads * self.head_dim
        q, k, v = qkv.split((q_dim, kv_dim, kv_dim), dim=-1)
        q = q.view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, S, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, S, self.num_kv_heads, self.head_dim).transpose(1, 2)

        # Apply RoPE strictly to content tokens `X_k` (positions 0..n_content-1)
        cos_c, sin_c = self.rope(n_content, device=x.device, dtype=q.dtype)
        q_parts: list[torch.Tensor] = []
        k_parts: list[torch.Tensor] = []
        if n_read > 0:
            q_parts.append(q[:, :, :n_read])
            k_parts.append(k[:, :, :n_read])
        q_parts.append(apply_rotary_emb(q[:, :, n_read : n_read + n_content], cos_c, sin_c))
        k_parts.append(apply_rotary_emb(k[:, :, n_read : n_read + n_content], cos_c, sin_c))
        c_end = n_read + n_content
        if c_end < S:
            q_parts.append(q[:, :, c_end:])
            k_parts.append(k[:, :, c_end:])

        q = torch.cat(q_parts, dim=2)
        k = torch.cat(k_parts, dim=2)

        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=False,
            enable_gqa=(self.num_kv_heads != self.num_heads),
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, S, D)
        x = x + self.proj(attn_out)
        x = x + self.mlp(self.ln_2(x))
        return x


class RegisterUpdateCell(nn.Module):
    """Explicit chunk-boundary RNN update applied to persistent registers `(h_prev, c_prev)`."""

    def __init__(
        self,
        hidden_size: int,
        memory_type: str,
        gate_bias_init: float = 1.0,
        lstm_bottleneck: int = 128,
        std: float = 0.02,
        eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.memory_type = memory_type
        self.gate_bias_init = float(gate_bias_init)

        if memory_type == "direct":
            self.norm = UnforgetfulRMSNorm(hidden_size, eps=eps)
        elif memory_type == "gru":
            self.norm_in = UnforgetfulRMSNorm(hidden_size, eps=eps)
            self.w_zr = ParameterizedLinear(2 * hidden_size, 2 * hidden_size, bias=True, std=std)
            self.w_h = ParameterizedLinear(2 * hidden_size, hidden_size, bias=True, std=std)
            mark_parameter_as_no_weight_decay(self.w_zr.bias)
            mark_parameter_as_no_weight_decay(self.w_h.bias)
            self._init_gate_biases()
        elif memory_type == "lstm":
            self.norm_in = UnforgetfulRMSNorm(hidden_size, eps=eps)
            self.w_ifog = ParameterizedLinear(2 * hidden_size, 4 * hidden_size, bias=True, std=std)
            mark_parameter_as_no_weight_decay(self.w_ifog.bias)
            self._init_gate_biases()
        elif memory_type == "lstm_lean":
            self.norm_in = UnforgetfulRMSNorm(hidden_size, eps=eps)
            b_dim = min(lstm_bottleneck, hidden_size)
            self.w_down = ParameterizedLinear(2 * hidden_size, b_dim, bias=False, std=std)
            self.w_up = ParameterizedLinear(b_dim, 4 * hidden_size, bias=True, std=std)
            self.g_skip = nn.Parameter(torch.ones(1, 1, hidden_size))
            mark_parameter_as_no_weight_decay(self.w_up.bias)
            mark_parameter_as_no_weight_decay(self.g_skip)
            self._init_gate_biases()
        else:
            raise ValueError(f"Unsupported RegisterUpdateCell memory_type: {memory_type}")

    def _init_gate_biases(self) -> None:
        with torch.no_grad():
            if self.memory_type == "gru":
                self.w_zr.bias[: self.hidden_size].fill_(-self.gate_bias_init)
                self.w_zr.bias[self.hidden_size :].zero_()
                self.w_h.bias.zero_()
            elif self.memory_type == "lstm":
                self.w_ifog.bias.zero_()
                self.w_ifog.bias[self.hidden_size : 2 * self.hidden_size].fill_(self.gate_bias_init)
            elif self.memory_type == "lstm_lean":
                self.w_up.bias.zero_()
                self.w_up.bias[self.hidden_size : 2 * self.hidden_size].fill_(self.gate_bias_init)
                self.g_skip.fill_(1.0)

    def reset_parameters(self) -> None:
        self._init_gate_biases()

    def forward(
        self,
        state: tuple[torch.Tensor, torch.Tensor | None],
        m_write: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        h_prev, c_prev = state

        if self.memory_type == "direct":
            return (self.norm(m_write), None)

        if self.memory_type == "gru":
            x = self.norm_in(m_write)
            z, r = self.w_zr(torch.cat([h_prev, x], dim=-1)).chunk(2, dim=-1)
            z = torch.sigmoid(z)
            r = torch.sigmoid(r)
            h_cand = torch.tanh(self.w_h(torch.cat([r * h_prev, x], dim=-1)))
            h_new = (1.0 - z) * h_prev + z * h_cand
            return (h_new, None)

        assert c_prev is not None
        x = self.norm_in(m_write)
        if self.memory_type == "lstm_lean":
            bot = F.silu(self.w_down(torch.cat([h_prev, x], dim=-1)))
            i, f, o, g = self.w_up(bot).chunk(4, dim=-1)
            g = g + self.g_skip * x
        else:
            i, f, o, g = self.w_ifog(torch.cat([h_prev, x], dim=-1)).chunk(4, dim=-1)

        i, f, o, g = torch.sigmoid(i), torch.sigmoid(f), torch.sigmoid(o), torch.tanh(g)
        c_new = f * c_prev + i * g
        h_new = o * torch.tanh(c_new)
        return (h_new, c_new)
