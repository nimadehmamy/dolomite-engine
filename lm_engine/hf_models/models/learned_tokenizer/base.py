# **************************************************
# Learned Tokenizer Base Model (FSDP-2 / Compile Native)
# **************************************************

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...cache import GenerationCache
from ...mixins import BaseModelMixin, PreTrainedModelMixin
from ...mixins.modeling_outputs import BaseModelOutputWithPast
from ...modeling_utils import (
    Dropout,
    ParameterizedEmbedding,
    ParameterizedLinear,
    get_normalization_function,
)
from ...parameter import mark_parameter_as_no_weight_decay
from .blocks import DownsampleStage, LocalRMSNorm, LocalResidualStack, UpsampleStage
from .config import LearnedTokenizerConfig


class LearnedTokenizerPreTrainedModel(PreTrainedModelMixin):
    config_class = LearnedTokenizerConfig
    _no_split_modules = ["Block"]


class LearnedTokenizerModel(LearnedTokenizerPreTrainedModel, BaseModelMixin):
    """Unified Learned-Tokenizer Transformer Model using lm-engine's native Block backbone.

    Supports:
      1. Stride-1 Compact-4k Pure-Conv / Local-Attn (`strides=[1]`):
         wte(d_local) -> enc_pre -> to_backbone -> Block*L(hidden_size) -> from_backbone + skip -> dec_post -> ln_f
      2. Strided Compact-4k (`strides=[2]`) & Pure UTF-8 Byte Hierarchical U-Net (`strides=[2, 2]`):
         wte(d_local) -> enc_pre -> DownsampleStage*K (+ direct raw-input concat highway)
         -> Block*L(hidden_size) at T//S
         -> prepend bos_latent -> UpsampleStage*K with right-shifted intermediate U-Net skips
         -> slice [:, 1:T+1] (exact 0..S-1 staleness matching HF next-token convention!)
         -> + intra-patch offset emb + gated fine skip enc_skips[0] -> dec_post -> ln_f

    Returns BaseModelOutputWithPast(last_hidden_state=(B, T, d_local)) aligned 1-to-1 with
    labels = tokens[:, 1:] so ModelWrapperForPretraining, FSDP-2, block gradient checkpointing,
    fused_linear_cross_entropy, and torch.compile work natively.
    """

    def _init_model(self, config: LearnedTokenizerConfig, **kwargs) -> None:
        self.embed_dim = config.hidden_size
        self.d_local = config.d_local
        self.m_emb = config.m_emb
        self.initializer_range = config.initializer_range
        self.total_stride = config.total_stride
        self.sequence_mixer_block_types = [
            config.sequence_mixer_blocks[i].sequence_mixer_type for i in range(config.num_layers)
        ]

        # Input token/byte embedding at d_local (tied cleanly with output lm_head)
        self.wte = ParameterizedEmbedding(config.vocab_size, config.d_local, std=self.initializer_range)
        self.embedding_dropout = Dropout(config.embedding_dropout)

        local_depth = max(1, config.enc_pre_layers + config.dec_post_layers)
        local_res_std = self.initializer_range / math.sqrt(2.0 * local_depth)
        max_fine_len = config.max_position_embeddings * self.total_stride

        # Local pre-encoder stack at raw/piece resolution
        self.enc_pre = LocalResidualStack(
            dim=config.d_local,
            n_layers=config.enc_pre_layers,
            block_type=config.block_type,
            kernel_size=config.res_kernel_size,
            n_heads=config.local_n_heads,
            window_size=config.local_window_size,
            dropout=config.local_dropout,
            max_seq_len=max_fine_len,
            std=self.initializer_range,
            res_std=local_res_std,
        )

        if self.total_stride == 1:
            self.to_backbone = ParameterizedLinear(config.d_local, config.hidden_size, bias=False, std=self.initializer_range)
            self.from_backbone = ParameterizedLinear(config.hidden_size, config.d_local, bias=False, std=self.initializer_range)
            self.down_stages = None
            self.up_stages = None
            self.direct_concat_proj = None
            self.direct_concat_norm = None
            self.bos_latent = None
            self.patch_pos_emb = None
            self.mid_skip_bos = None
            self.mid_skip_gates = None
            self.fuse_gate = None
        else:
            n_stages = len(config.strides)
            stage_dims = [config.d_local]
            for i in range(n_stages):
                if i == n_stages - 1:
                    stage_dims.append(config.hidden_size)
                else:
                    mid = ((int((config.d_local + config.hidden_size) / 2) + 63) // 64) * 64
                    stage_dims.append(mid)
            self.stage_dims = stage_dims

            # Cumulative stride entering each encoder stage i (for exact U-Net slicing)
            cum_strides = [1]
            for s in config.strides[:-1]:
                cum_strides.append(cum_strides[-1] * s)
            self.cum_strides = cum_strides

            self.down_stages = nn.ModuleList()
            cur_len = max_fine_len
            for i, (s, k) in enumerate(zip(config.strides, config.stage_kernels)):
                cur_len = max(1, cur_len // s)
                self.down_stages.append(
                    DownsampleStage(
                        in_dim=stage_dims[i],
                        out_dim=stage_dims[i + 1],
                        stride=s,
                        kernel_size=k,
                        use_conv=config.use_conv_stride,
                        post_layers=config.stage_post_layers,
                        block_type=config.block_type,
                        res_kernel_size=config.res_kernel_size,
                        n_heads=config.local_n_heads,
                        window_size=config.local_window_size,
                        dropout=config.local_dropout,
                        max_seq_len=cur_len,
                        std=self.initializer_range,
                        res_std=local_res_std,
                        fsq_levels=config.fsq_levels,
                        fsq_alpha=config.fsq_alpha,
                    )
                )

            if config.direct_input_concat:
                self.direct_concat_proj = ParameterizedLinear(
                    config.d_local * self.total_stride,
                    config.hidden_size,
                    bias=False,
                    std=self.initializer_range,
                )
                self.direct_concat_norm = LocalRMSNorm(config.hidden_size)
            else:
                self.direct_concat_proj = None
                self.direct_concat_norm = None

            self.bos_latent = nn.Parameter(torch.empty(1, 1, config.hidden_size))
            self.patch_pos_emb = nn.Parameter(torch.empty(1, self.total_stride, config.d_local))
            mark_parameter_as_no_weight_decay(self.bos_latent)
            mark_parameter_as_no_weight_decay(self.patch_pos_emb)

            self.up_stages = nn.ModuleList()
            self.mid_skip_bos = nn.ParameterList()
            self.mid_skip_gates = nn.ModuleList()
            cur_len = max(1, max_fine_len // self.total_stride) + 1
            for i in reversed(range(n_stages)):
                s = config.strides[i]
                k = config.stage_kernels[i]
                cur_len = cur_len * s
                post_l = config.stage_post_layers if i > 0 else 0
                self.up_stages.append(
                    UpsampleStage(
                        in_dim=stage_dims[i + 1],
                        out_dim=stage_dims[i],
                        stride=s,
                        kernel_size=k,
                        use_conv=config.use_conv_stride,
                        post_layers=post_l,
                        block_type=config.block_type,
                        res_kernel_size=config.res_kernel_size,
                        n_heads=config.local_n_heads,
                        window_size=config.local_window_size,
                        dropout=config.local_dropout,
                        max_seq_len=cur_len,
                        std=self.initializer_range,
                        res_std=local_res_std,
                    )
                )
                if i > 0 and config.use_unet_skips:
                    bos_p = nn.Parameter(torch.empty(1, 1, stage_dims[i]))
                    self.mid_skip_bos.append(bos_p)
                    mark_parameter_as_no_weight_decay(self.mid_skip_bos[-1])
                    self.mid_skip_gates.append(
                        ParameterizedLinear(2 * stage_dims[i], stage_dims[i], bias=True, std=self.initializer_range)
                    )

            self.fuse_gate = ParameterizedLinear(2 * config.d_local, config.d_local, bias=True, std=self.initializer_range)
            self.to_backbone = None
            self.from_backbone = None

        # Native lm-engine Transformer backbone blocks (FSDP-2 & block-checkpointed)
        self.h = nn.ModuleList(
            [
                self.layer_class(config, use_padding_free_transformer=self.use_padding_free_transformer, layer_idx=i)
                for i in range(config.num_layers)
            ]
        )
        self.ln_backbone = get_normalization_function(
            config.normalization_function, config.hidden_size, eps=config.layer_norm_epsilon
        )

        # Local post-decoder stack at raw/piece resolution
        self.dec_post = LocalResidualStack(
            dim=config.d_local,
            n_layers=config.dec_post_layers,
            block_type=config.block_type,
            kernel_size=config.res_kernel_size,
            n_heads=config.local_n_heads,
            window_size=config.local_window_size,
            dropout=config.local_dropout,
            max_seq_len=max_fine_len,
            std=self.initializer_range,
            res_std=local_res_std,
        )
        self.ln_f = get_normalization_function(
            config.normalization_function, config.d_local, eps=config.layer_norm_epsilon
        )

        self.rope_dim = config.rope_dim
        self.position_embedding_type = config.position_embedding_type
        self._setup_positional_encoding()

        self._init_learned_tokens()
        self.post_init()

    @torch.no_grad()
    def _init_learned_tokens(self) -> None:
        if self.bos_latent is not None:
            nn.init.normal_(self.bos_latent, mean=0.0, std=self.initializer_range)
        if self.patch_pos_emb is not None:
            nn.init.normal_(self.patch_pos_emb, mean=0.0, std=self.initializer_range)
        if self.mid_skip_bos is not None:
            for p in self.mid_skip_bos:
                nn.init.normal_(p, mean=0.0, std=self.initializer_range)

    def reset_parameters(self) -> None:
        """Called during efficient_initialization after to_empty(device)."""
        self._init_learned_tokens()

    def _run_backbone(
        self,
        z: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, M, _ = z.shape
        device = z.device
        position_ids = torch.arange(0, M, dtype=torch.long, device=device).unsqueeze(0)
        rope_cos_sin = self._get_rope_cos_sin(M, position_ids, dtype=z.dtype)
        causal_mask = self._get_maybe_causal_mask(
            attention_mask=attention_mask,
            batch_size=B,
            query_length=M,
            key_length=M,
            dtype=z.dtype,
            device=device,
        )

        hidden_states = z
        for block in self.h:
            hidden_states = block(
                hidden_states,
                past_key_values=None,
                attention_mask=causal_mask,
                rope_cos_sin=rope_cos_sin,
                cu_seqlens=None,
                max_seqlen=None,
            )
        return self.ln_backbone(hidden_states)

    def forward_from_embeddings(
        self,
        x_emb: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward pass from raw token/byte embeddings (B, T, d_local) -> (B, T, d_local).

        Exposed separately so exact Jacobian causality tests can differentiate w.r.t. x_emb.
        """
        B, T, C = x_emb.shape
        S = self.total_stride

        if S == 1:
            h_local = self.enc_pre(x_emb)
            z = self.to_backbone(h_local)
            h_bb = self._run_backbone(z, attention_mask=attention_mask)
            y = self.dec_post(self.from_backbone(h_bb) + h_local)
            return self.ln_f(y)

        # Handle non-multiple lengths cleanly (e.g. during generation) by causal right-padding
        pad_len = (S - (T % S)) % S
        if pad_len > 0:
            x_in = F.pad(x_emb, (0, 0, 0, pad_len))
        else:
            x_in = x_emb
        L = T + pad_len
        M = L // S

        # 1) Strictly causal multi-stage encoder
        h = self.enc_pre(x_in)
        skips = [h]
        n_stages = len(self.down_stages)
        for idx, stage in enumerate(self.down_stages):
            h = stage(h)
            if idx < n_stages - 1:
                skips.append(h)

        if self.direct_concat_proj is not None and self.direct_concat_norm is not None:
            raw_cat = x_in.reshape(B, M, S * C)
            h = h + self.direct_concat_norm(self.direct_concat_proj(raw_cat))

        # 2) Native Transformer backbone at compressed resolution M = L // S
        # Note: if attention_mask is passed at fine resolution, pool causally (any valid token)
        bb_mask = None
        if attention_mask is not None:
            am = F.pad(attention_mask, (0, pad_len), value=0) if pad_len > 0 else attention_mask
            bb_mask = am.view(B, M, S).amax(dim=-1)
        h_bb = self._run_backbone(h, attention_mask=bb_mask)  # (B, M, D)

        # 3) Strictly causal hierarchical U-Net decoder aligned to HF next-token convention:
        # Prepend bos_latent -> length M+1. Upsampled position p in [0 .. L+S-1] uses backbone
        # latents <= (p // S) - 1, which saw raw inputs <= (p // S)*S - 1.
        # Slicing dec_ctx[:, 1 : L+1] aligns HF position t with p = t + 1, so position t ONLY
        # accesses raw inputs <= ((t+1)//S)*S - 1 <= t (exact 0..S-1 staleness, zero leakage!).
        dec_ctx = torch.cat([self.bos_latent.expand(B, 1, -1), h_bb], dim=1)  # (B, M+1, D)
        mid_idx = 0
        for k, stage in enumerate(self.up_stages):
            dec_ctx = stage(dec_ctx)
            res_idx = n_stages - 1 - k
            if res_idx > 0:
                target_len = L // self.cum_strides[res_idx] + 1
                dec_ctx = dec_ctx[:, :target_len, :]
                if self.config.use_unet_skips:
                    skip_enc = skips[res_idx]  # (B, L // cum_stride, C_r)
                    bos_s = self.mid_skip_bos[mid_idx].expand(B, 1, -1)
                    skip_ext = torch.cat([bos_s, skip_enc], dim=1)  # (B, target_len, C_r)
                    gate = torch.sigmoid(self.mid_skip_gates[mid_idx](torch.cat([dec_ctx, skip_ext], dim=-1)))
                    dec_ctx = dec_ctx + gate * skip_ext
                    mid_idx += 1

        # Slice to align p = t + 1 with HF position t in [0 .. L-1]
        dec_ctx = dec_ctx[:, 1 : L + 1, :]
        patch_pos = self.patch_pos_emb.repeat(1, M + 1, 1)[:, 1 : L + 1, :]
        dec_ctx = dec_ctx + patch_pos

        # Fuse fine encoder skip (enc_skips[0][:, t] already sees <= t, exact causal alignment!)
        fine_src = skips[0] if self.config.use_unet_skips else x_in
        gate = torch.sigmoid(self.fuse_gate(torch.cat([dec_ctx, fine_src], dim=-1)))
        fused = dec_ctx + gate * fine_src

        y = self.dec_post(fused)
        if pad_len > 0:
            y = y[:, :T, :]
        return self.ln_f(y)

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        past_key_values: GenerationCache | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        use_cache: bool | None = None,
        cu_seqlens: torch.Tensor | None = None,
        max_seqlen: int | None = None,
    ) -> BaseModelOutputWithPast:
        assert not self.use_padding_free_transformer, (
            "use_padding_free_transformer=True is not supported for learned_tokenizer; set it to false."
        )
        assert input_ids is not None

        x_emb = self.wte(input_ids)
        x_emb = self.embedding_dropout(x_emb)
        if self.m_emb is not None:
            x_emb = x_emb * self.m_emb

        hidden_states = self.forward_from_embeddings(x_emb, attention_mask=attention_mask)
        return BaseModelOutputWithPast(last_hidden_state=hidden_states, past_key_values=None)
