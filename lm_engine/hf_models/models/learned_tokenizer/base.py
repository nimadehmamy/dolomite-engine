# **************************************************
# Learned Tokenizer Base Model (FSDP-2 / Compile Native)
# **************************************************

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ....enums import Kernel
from ....kernels import is_kernel_allowed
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
from .blocks import (
    CausalConvResBlock,
    CausalGlobalCrossAttentionBlock,
    CausalGlobalCrossAttentionStack,
    DownsampleStage,
    LocalCausalAttentionBlock,
    LocalRMSNorm,
    LocalResidualStack,
    UpsampleStage,
)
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
            if config.stage_dims is not None:
                assert len(config.stage_dims) == n_stages + 1, (
                    f"stage_dims ({config.stage_dims}) must have length len(strides)+1 ({n_stages + 1})"
                )
                assert config.stage_dims[0] == config.d_local, (
                    f"stage_dims[0] ({config.stage_dims[0]}) must equal d_local ({config.d_local})"
                )
                assert config.stage_dims[-1] == config.hidden_size, (
                    f"stage_dims[-1] ({config.stage_dims[-1]}) must equal hidden_size ({config.hidden_size})"
                )
                stage_dims = list(config.stage_dims)
            else:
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
                        fsq_contrastive_weight=config.fsq_contrastive_weight,
                        fsq_contrastive_temp=config.fsq_contrastive_temp,
                        fsq_contrastive_max_samples=config.fsq_contrastive_max_samples,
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

        # Local post-decoder stack at raw/piece resolution (optionally with direct global cross-attn!)
        if config.use_global_cross_attn and self.total_stride > 1:
            self.dec_post: nn.Module = CausalGlobalCrossAttentionStack(
                d_local=config.d_local,
                d_global=config.hidden_size,
                n_layers=config.dec_post_layers,
                total_stride=self.total_stride,
                block_type=config.block_type,
                kernel_size=config.res_kernel_size,
                n_heads=config.local_n_heads,
                window_size=config.local_window_size,
                dropout=config.local_dropout,
                max_seq_len=max_fine_len,
                std=self.initializer_range,
                res_std=local_res_std,
            )
        else:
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

    def _embed_tokens(self, input_ids: torch.Tensor) -> torch.Tensor:
        x_emb = self.wte(input_ids)
        x_emb = self.embedding_dropout(x_emb)
        if self.m_emb is not None:
            x_emb = x_emb * self.m_emb
        return x_emb

    @staticmethod
    def _stack_lookback(stack: nn.Module) -> int:
        lb = 0
        for blk in stack.blocks:
            target = blk.local_block if isinstance(blk, CausalGlobalCrossAttentionBlock) else blk
            if isinstance(target, CausalConvResBlock):
                lb += target.dwconv.left_pad
            elif isinstance(target, LocalCausalAttentionBlock):
                lb += target.window_size - 1
        return lb

    def _get_local_lookbacks(self) -> tuple[int, int]:
        """Return exact lookbacks `(enc_lb, dec_lb)`.

        For `total_stride == 1`: fine-token lookbacks of `enc_pre` and `dec_post`.
        For `total_stride > 1`: chunk-resolution (backbone steps of size S) lookbacks
        `(enc_lb_bb, dec_lb_bb)` such that running the local encoder/decoder on the
        bounded suffix window matches full-sequence `forward_from_embeddings` bit-exactly.
        """
        S = self.total_stride
        enc_pre_lb = self._stack_lookback(self.enc_pre)
        dec_post_lb = self._stack_lookback(self.dec_post)
        if S == 1:
            return enc_pre_lb, dec_post_lb

        n_stages = len(self.down_stages)
        # Encoder fine-token lookback through enc_pre + all down_stages
        enc_fine_lb = enc_pre_lb
        for idx, stage in enumerate(self.down_stages):
            c_in = self.cum_strides[idx]
            c_out = c_in * stage.stride
            if stage.conv is not None:
                enc_fine_lb += stage.conv.left_pad * c_in
            enc_fine_lb += self._stack_lookback(stage.post) * c_out
        enc_lb_bb = math.ceil(enc_fine_lb / S) + 1

        # Decoder lookback traced backwards from fine output to backbone resolution
        dec_lb = dec_post_lb + S  # covers dec_post + up to (S-1) right-pad + 1 shift
        for r in range(n_stages):
            up = self.up_stages[n_stages - 1 - r]
            dec_lb_pre = dec_lb + self._stack_lookback(up.post)
            deconv_lb = math.ceil((up.deconv.deconv.kernel_size[0] - 1) / up.stride) if up.deconv is not None else 0
            dec_lb = math.ceil(dec_lb_pre / up.stride) + deconv_lb + 1
        return enc_lb_bb, dec_lb

    def _encode_strided(
        self, x_in: torch.Tensor, pos_offset: int = 0, return_aux: bool = False
    ) -> tuple[torch.Tensor, list[torch.Tensor]] | tuple[torch.Tensor, list[torch.Tensor], torch.Tensor | None]:
        """Run strictly causal multi-stage encoder on length-divisible-by-S embeddings."""
        B, L, C = x_in.shape
        S = self.total_stride
        M = L // S
        h = self.enc_pre(x_in, pos_offset=pos_offset)
        skips = [h]
        n_stages = len(self.down_stages)
        aux_terms: list[torch.Tensor] = []
        for idx, stage in enumerate(self.down_stages):
            if return_aux:
                h, aux = stage(h, pos_offset=pos_offset // self.cum_strides[idx], return_aux=True)
                if aux is not None:
                    aux_terms.append(aux)
            else:
                h = stage(h, pos_offset=pos_offset // self.cum_strides[idx])
            if idx < n_stages - 1:
                skips.append(h)

        if self.direct_concat_proj is not None and self.direct_concat_norm is not None:
            raw_cat = x_in.reshape(B, M, S * C)
            h = h + self.direct_concat_norm(self.direct_concat_proj(raw_cat))
        if return_aux:
            fsq_aux = (sum(aux_terms) / len(aux_terms)) if aux_terms else None
            return h, skips, fsq_aux
        return h, skips

    def _run_backbone(
        self,
        z: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_key_values: GenerationCache | None = None,
    ) -> torch.Tensor:
        B, M, _ = z.shape
        device = z.device
        past_length = 0 if past_key_values is None else past_key_values.get_seq_length()
        key_length = past_length + M
        position_ids = torch.arange(past_length, key_length, dtype=torch.long, device=device).unsqueeze(0)
        rope_cos_sin = self._get_rope_cos_sin(key_length, position_ids, dtype=z.dtype)

        # PyTorch SDPA's `is_causal=True` aligns the causal triangle to the top-left, which
        # would mask out cached keys when past_length > 0. Passing an all-ones mask forces
        # the exact bottom-right aligned causal mask for SDPA while leaving FA2/FA3 untouched.
        mask_in = attention_mask
        if (
            mask_in is None
            and past_length > 0
            and not (is_kernel_allowed(Kernel.flash_attention_2) or is_kernel_allowed(Kernel.flash_attention_3))
        ):
            mask_in = torch.ones((B, key_length), dtype=torch.bool, device=device)

        causal_mask = self._get_maybe_causal_mask(
            attention_mask=mask_in,
            batch_size=B,
            query_length=M,
            key_length=key_length,
            dtype=z.dtype,
            device=device,
        )

        hidden_states = z
        for block in self.h:
            hidden_states = block(
                hidden_states,
                past_key_values=past_key_values,
                attention_mask=causal_mask,
                rope_cos_sin=rope_cos_sin,
                cu_seqlens=None,
                max_seqlen=None,
            )
        return self.ln_backbone(hidden_states)

    def _decode_strided_suffix(
        self,
        h_bb_buf: torch.Tensor,
        h_bb_buf_start: int,
        x_emb_buf: torch.Tensor,
        x_emb_buf_start: int,
        T: int,
        enc_lb_bb: int,
        dec_lb_bb: int,
        cross_kvs: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        cross_mem_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Decode ONLY the last fine position `T - 1` using bounded suffix windows.

        Mathematically bit-exact with `forward_from_embeddings(...)[:, T - 1 : T, :]`.
        """
        B, _, C = x_emb_buf.shape
        S = self.total_stride
        n_stages = len(self.down_stages)
        pad_len = (S - (T % S)) % S
        L = T + pad_len
        M = L // S
        M_complete = T // S

        dec_start_bb = max(0, M - dec_lb_bb)
        enc_start_bb = max(0, dec_start_bb - enc_lb_bb) if dec_start_bb > 0 else 0
        enc_start_tok = enc_start_bb * S
        dec_start_tok = dec_start_bb * S

        # Extract x_emb[enc_start_tok : T] and right-pad to L
        x_win = x_emb_buf[:, enc_start_tok - x_emb_buf_start : T - x_emb_buf_start, :]
        if pad_len > 0:
            x_win = F.pad(x_win, (0, 0, 0, pad_len))

        _, skips_enc = self._encode_strided(x_win, pos_offset=enc_start_tok)

        # Build dec_ctx covering [dec_start_bb .. M] of [bos_latent, h_bb[0..M-1]]:
        # For an incomplete final chunk (pad_len > 0), append 1 dummy zero latent (unreachable at T-1).
        M_dec = M - dec_start_bb
        L_dec = M_dec * S
        if dec_start_bb == 0:
            parts = [self.bos_latent.expand(B, 1, -1)]
            if M_complete > 0:
                parts.append(h_bb_buf[:, 0 - h_bb_buf_start : M_complete - h_bb_buf_start, :])
            if pad_len > 0:
                parts.append(torch.zeros(B, 1, self.embed_dim, device=x_emb_buf.device, dtype=x_emb_buf.dtype))
            dec_ctx = torch.cat(parts, dim=1)
        else:
            parts = [h_bb_buf[:, (dec_start_bb - 1) - h_bb_buf_start : M_complete - h_bb_buf_start, :]]
            if pad_len > 0:
                parts.append(torch.zeros(B, 1, self.embed_dim, device=x_emb_buf.device, dtype=x_emb_buf.dtype))
            dec_ctx = torch.cat(parts, dim=1)

        mid_idx = 0
        cur_pos_off = dec_start_bb
        for k, stage in enumerate(self.up_stages):
            dec_ctx = stage(dec_ctx, pos_offset=cur_pos_off)
            cur_pos_off *= stage.stride
            res_idx = n_stages - 1 - k
            if res_idx > 0:
                c_r = self.cum_strides[res_idx]
                target_len = L_dec // c_r + 1
                dec_ctx = dec_ctx[:, :target_len, :]
                if self.config.use_unet_skips:
                    skip_enc = skips_enc[res_idx]
                    if dec_start_bb == 0:
                        bos_s = self.mid_skip_bos[mid_idx].expand(B, 1, -1)
                        skip_ext = torch.cat([bos_s, skip_enc], dim=1)
                    else:
                        enc_start_r = enc_start_tok // c_r
                        dec_start_r = dec_start_tok // c_r
                        off_r = (dec_start_r - 1) - enc_start_r
                        skip_ext = skip_enc[:, off_r : off_r + target_len, :]
                    gate = torch.sigmoid(self.mid_skip_gates[mid_idx](torch.cat([dec_ctx, skip_ext], dim=-1)))
                    dec_ctx = dec_ctx + gate * skip_ext
                    mid_idx += 1

        dec_ctx = dec_ctx[:, 1 : L_dec + 1, :]
        patch_pos = self.patch_pos_emb.repeat(1, M_dec + 1, 1)[:, 1 : L_dec + 1, :]
        dec_ctx = dec_ctx + patch_pos

        fine_off = dec_start_tok - enc_start_tok
        fine_src = (
            skips_enc[0][:, fine_off : fine_off + L_dec, :]
            if self.config.use_unet_skips
            else x_win[:, fine_off : fine_off + L_dec, :]
        )
        gate = torch.sigmoid(self.fuse_gate(torch.cat([dec_ctx, fine_src], dim=-1)))
        fused = dec_ctx + gate * fine_src

        if isinstance(self.dec_post, CausalGlobalCrossAttentionStack):
            y = self.dec_post(fused, cached_kvs=cross_kvs, mem_mask=cross_mem_mask, pos_offset=dec_start_tok)
        else:
            y = self.dec_post(fused, pos_offset=dec_start_tok)
        last_idx = (T - 1) - dec_start_tok
        return self.ln_f(y[:, last_idx : last_idx + 1, :])

    def forward_from_embeddings(
        self,
        x_emb: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        return_aux: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]:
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
            out = self.ln_f(y)
            return (out, None) if return_aux else out

        # Handle non-multiple lengths cleanly (e.g. during generation) by causal right-padding
        pad_len = (S - (T % S)) % S
        if pad_len > 0:
            x_in = F.pad(x_emb, (0, 0, 0, pad_len))
        else:
            x_in = x_emb
        L = T + pad_len
        M = L // S

        # 1) Strictly causal multi-stage encoder
        if return_aux:
            h, skips, fsq_aux = self._encode_strided(x_in, return_aux=True)
        else:
            h, skips = self._encode_strided(x_in)
            fsq_aux = None
        n_stages = len(self.down_stages)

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
        mem_global = dec_ctx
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

        if isinstance(self.dec_post, CausalGlobalCrossAttentionStack):
            mem_mask = (
                torch.cat(
                    [torch.ones((B, 1), dtype=torch.bool, device=x_emb.device), bb_mask.to(torch.bool)], dim=1
                )
                if bb_mask is not None
                else None
            )
            y = self.dec_post(fused, mem=mem_global, mem_mask=mem_mask)
        else:
            y = self.dec_post(fused)
        if pad_len > 0:
            y = y[:, :T, :]
        out = self.ln_f(y)
        return (out, fsq_aux) if return_aux else out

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

        x_emb = self._embed_tokens(input_ids)
        need_aux = self.training and self.config.fsq_contrastive_weight > 0.0
        if need_aux:
            hidden_states, fsq_con_loss = self.forward_from_embeddings(
                x_emb, attention_mask=attention_mask, return_aux=True
            )
        else:
            hidden_states = self.forward_from_embeddings(x_emb, attention_mask=attention_mask)
            fsq_con_loss = None
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=None,
            fsq_contrastive_loss=fsq_con_loss,
        )
