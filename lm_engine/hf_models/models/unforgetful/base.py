# **************************************************
# Unforgetful Base Model (Hybrid SWA + Outer Recurrent Registers)
# **************************************************

from __future__ import annotations

import torch
import torch.nn as nn

from ...cache import GenerationCache
from ...mixins import BaseModelMixin, PreTrainedModelMixin
from ...mixins.modeling_outputs import BaseModelOutputWithPast
from ...modeling_utils import Dropout, ParameterizedEmbedding
from ...parameter import mark_parameter_as_no_weight_decay
from .blocks import (
    RegisterUpdateCell,
    UnforgetfulBlock,
    UnforgetfulRMSNorm,
    build_chunk_attention_mask,
)
from .config import UnforgetfulConfig


class UnforgetfulPreTrainedModel(PreTrainedModelMixin):
    config_class = UnforgetfulConfig
    _no_split_modules = ["UnforgetfulBlock"]


class UnforgetfulModel(UnforgetfulPreTrainedModel, BaseModelMixin):
    """Hybrid SWA + Outer Recurrent-Register Transformer Backbone for `lm_engine`.

    Processes any input sequence `(B, T)` (for ANY `T >= 1`) in overlapping or non-overlapping
    chunks `[M_read, X_k, M_write]` with optional per-layer `swa_window`, updating persistent
    LSTM/GRU/Direct registers at every completed chunk boundary.

    Returns `BaseModelOutputWithPast(last_hidden_state=(B, T, hidden_size))` aligned 1-to-1
    with standard causal LM targets `labels = tokens[:, 1:]`, supporting:
      - FSDP-2 (`_no_split_modules = ["UnforgetfulBlock"]`)
      - Block gradient checkpointing (`gradient_checkpointing_method: block`)
      - `torch.compile`, `bf16`, `MegatronDataset`, `RetokenizedMegatronDataset`
      - Exact bit-for-bit train-vs-generate parity for ANY prompt length `T >= 1`!
    """

    def _init_model(self, config: UnforgetfulConfig, **kwargs) -> None:
        self.embed_dim = config.hidden_size
        self.m_emb = config.m_emb
        self.initializer_range = float(config.initializer_range)
        self.chunk_size = int(config.chunk_size)
        self.chunk_stride = int(config.chunk_stride)
        self.swa_window = config.swa_window
        self.n_registers = int(config.n_registers)
        self.memory_type = config.memory_type

        self.wte = ParameterizedEmbedding(config.vocab_size, config.hidden_size, std=self.initializer_range)
        self.drop = Dropout(config.embedding_dropout)
        self.h = nn.ModuleList([UnforgetfulBlock(config, layer_idx=i) for i in range(config.num_layers)])
        self.ln_f = UnforgetfulRMSNorm(config.hidden_size, eps=config.layer_norm_epsilon)

        uses_cell = self.memory_type in ("lstm", "lstm_lean")
        if self.n_registers > 0:
            self.init_h = nn.Parameter(torch.randn(1, self.n_registers, config.hidden_size) * self.initializer_range)
            self.init_c = (
                nn.Parameter(torch.zeros(1, self.n_registers, config.hidden_size))
                if uses_cell
                else None
            )
            self.read_slot_emb = nn.Parameter(
                torch.randn(1, self.n_registers, config.hidden_size) * self.initializer_range
            )
            self.write_slot_emb = nn.Parameter(
                torch.randn(1, self.n_registers, config.hidden_size) * self.initializer_range
            )
            mark_parameter_as_no_weight_decay(self.init_h)
            if self.init_c is not None:
                mark_parameter_as_no_weight_decay(self.init_c)
            mark_parameter_as_no_weight_decay(self.read_slot_emb)
            mark_parameter_as_no_weight_decay(self.write_slot_emb)

            self.update_cell = RegisterUpdateCell(
                hidden_size=config.hidden_size,
                memory_type=self.memory_type,
                gate_bias_init=config.gate_bias_init,
                lstm_bottleneck=config.lstm_bottleneck,
                std=self.initializer_range,
                eps=config.layer_norm_epsilon,
            )
        else:
            self.init_h = None
            self.init_c = None
            self.read_slot_emb = None
            self.write_slot_emb = None
            self.update_cell = None

        self._mask_cache: dict[tuple[int, int, int, int | None, str], torch.Tensor] = {}
        self.post_init()

    def _get_chunk_mask(
        self,
        n_read: int,
        n_content: int,
        n_write: int,
        device: torch.device,
    ) -> torch.Tensor:
        key = (n_read, n_content, n_write, self.swa_window, str(device))
        mask = self._mask_cache.get(key)
        if mask is None:
            mask = build_chunk_attention_mask(
                n_read=n_read,
                n_content=n_content,
                n_write=n_write,
                device=device,
                swa_window=self.swa_window,
            )
            self._mask_cache[key] = mask
        return mask

    def init_memory(
        self,
        batch_size: int,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor | None] | None:
        if self.n_registers == 0:
            return None
        assert self.init_h is not None
        h0 = self.init_h.to(dtype=dtype).expand(batch_size, -1, -1).contiguous()
        c0 = (
            self.init_c.to(dtype=dtype).expand(batch_size, -1, -1).contiguous()
            if self.init_c is not None
            else None
        )
        return (h0, c0)

    def _chunk_windows(self, seq_len: int) -> list[tuple[int, int, int]]:
        """Return `(start, end, keep_from)` windows covering `[0, seq_len)` for ANY `seq_len >= 1`.

        When `seq_len` is not evenly divisible by `chunk_stride` (e.g., arbitrary prompts in
        lm-eval-harness), the trailing partial chunk begins at `pos - (C - S)` with length
        `<= C` and `keep_from = C - S`, guaranteeing 100% bit-exact parity with `generate()`.
        """
        C = self.chunk_size
        S = self.chunk_stride
        if seq_len <= C:
            return [(0, seq_len, 0)]
        windows: list[tuple[int, int, int]] = [(0, C, 0)]
        pos = C
        overlap = C - S
        while pos < seq_len:
            start = pos - overlap
            end = min(seq_len, pos + S)
            windows.append((start, end, overlap))
            pos = end
        return windows

    def forward_chunk(
        self,
        chunk_ids: torch.Tensor,
        state: tuple[torch.Tensor, torch.Tensor | None] | None,
        *,
        update_memory: bool = True,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor | None] | None]:
        """Run one chunk `(B, L <= chunk_size)` through all blocks and optionally update registers.

        Returns `(content_hidden_normed, next_state)`.
        """
        B, L = chunk_ids.shape
        tok = self.wte(chunk_ids)
        if self.m_emb is not None:
            tok = tok * self.m_emb
        tok = self.drop(tok)

        if self.n_registers == 0:
            mask = self._get_chunk_mask(0, L, 0, device=chunk_ids.device)
            x = tok
            for blk in self.h:
                x = blk(x, mask, 0, L)
            return self.ln_f(x), None

        assert state is not None
        assert self.read_slot_emb is not None and self.write_slot_emb is not None and self.update_cell is not None
        h_prev, c_prev = state
        R = self.n_registers
        m_read = h_prev + self.read_slot_emb.to(dtype=h_prev.dtype)

        if update_memory:
            m_write_in = h_prev + self.write_slot_emb.to(dtype=h_prev.dtype)
            x = torch.cat([m_read, tok, m_write_in], dim=1)
            mask = self._get_chunk_mask(R, L, R, device=chunk_ids.device)
        else:
            x = torch.cat([m_read, tok], dim=1)
            mask = self._get_chunk_mask(R, L, 0, device=chunk_ids.device)

        for blk in self.h:
            x = blk(x, mask, R, L)

        content_out = x[:, R : R + L, :]
        next_state = state
        if update_memory:
            m_write_out = x[:, R + L :, :]
            next_state = self.update_cell((h_prev, c_prev), m_write_out)

        return self.ln_f(content_out), next_state

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        past_key_values: GenerationCache | None = None,
        attention_mask: torch.Tensor | None = None,
        token_type_ids: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        use_cache: bool | None = None,
        output_hidden_states: bool | None = None,
        return_dict: bool = True,
        cu_seqlens: torch.Tensor | None = None,
        max_seqlen: int | None = None,
        init_state: tuple[torch.Tensor, torch.Tensor | None] | None = None,
    ) -> BaseModelOutputWithPast:
        assert input_ids is not None, "UnforgetfulModel requires input_ids"
        assert input_ids.ndim == 2, f"Expected 2D (B, T) input_ids, got shape {tuple(input_ids.shape)}"

        B, T = input_ids.shape
        windows = self._chunk_windows(T)
        n_chunks = len(windows)
        work_dtype = self.wte.weight.dtype
        state = init_state if init_state is not None else self.init_memory(B, dtype=work_dtype)

        all_hidden: list[torch.Tensor] = []
        for k, (start, end, keep_from) in enumerate(windows):
            chunk_ids = input_ids[:, start:end]
            # Only update memory when this chunk is a completed full chunk AND not the final window
            is_full_chunk = (end - start) == self.chunk_size
            need_update = (k < n_chunks - 1) and is_full_chunk
            h_k, state = self.forward_chunk(chunk_ids, state, update_memory=need_update)
            all_hidden.append(h_k[:, keep_from:, :])

        hidden_states = torch.cat(all_hidden, dim=1)  # (B, T, hidden_size)
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=None,
        )
