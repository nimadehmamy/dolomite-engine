# **************************************************
# Learned Tokenizer Language Model Configuration
# **************************************************

from __future__ import annotations

import math

from ...config import CommonConfig


class LearnedTokenizerConfig(CommonConfig):
    """Configuration for Learned-Tokenizer LMs (Compact-4k Conv/LocalAttn, Compact-4k Stride-2,
    and Pure UTF-8 Byte 2-Stage Hybrid U-Net) on top of lm-engine's native Transformer backbone.

    All backbone settings (hidden_size, num_layers, sequence_mixer_blocks, mlp_blocks,
    normalization_function, position_embedding_type, rope_dim, tie_word_embeddings, etc.)
    are inherited directly from CommonConfig so FSDP-2, block gradient checkpointing,
    FlashAttention-2/3, and torch.compile work natively.
    """

    model_type = "learned_tokenizer"

    def __init__(
        self,
        d_local: int = 512,
        strides: list[int] | tuple[int, ...] = (1,),
        stage_kernels: list[int] | tuple[int, ...] | None = None,
        block_type: str = "conv",
        enc_pre_layers: int = 2,
        stage_post_layers: int = 1,
        dec_post_layers: int = 1,
        res_kernel_size: int = 5,
        local_n_heads: int = 8,
        local_window_size: int = 16,
        use_conv_stride: bool = True,
        direct_input_concat: bool = True,
        use_unet_skips: bool = True,
        use_global_cross_attn: bool = False,
        use_upsample_decoder: bool = True,
        multi_depth_cross_attn: bool = False,
        mtp_loss_weight: float = 0.0,
        local_dropout: float = 0.0,
        fsq_levels: list[int] | tuple[int, ...] | None = None,
        fsq_alpha: float = 0.05,
        fsq_contrastive_weight: float = 0.0,
        fsq_contrastive_temp: float = 0.5,
        fsq_contrastive_max_samples: int = 256,
        stage_dims: list[int] | tuple[int, ...] | None = None,
        bytes_per_token: float = 1.0,
        **kwargs,
    ) -> None:
        # Force single-pass standard Transformer loop in BaseModelMixin unless user overrides
        kwargs.setdefault("num_iterations", 0)
        kwargs.setdefault("num_pre_layers", 0)
        kwargs.setdefault("num_post_layers", 0)
        super().__init__(**kwargs)

        self.d_local = int(d_local)
        self.strides = [int(s) for s in strides]
        assert len(self.strides) >= 1 and all(s >= 1 for s in self.strides), f"Invalid strides: {self.strides}"

        if stage_kernels is None:
            self.stage_kernels = [max(4, 2 * s) if s > 1 else 1 for s in self.strides]
        else:
            self.stage_kernels = [int(k) for k in stage_kernels]
        assert len(self.stage_kernels) == len(self.strides), "stage_kernels must match len(strides)"

        assert block_type in ("conv", "attn", "hybrid"), f"Invalid block_type: {block_type}"
        self.block_type = block_type
        self.enc_pre_layers = int(enc_pre_layers)
        self.stage_post_layers = int(stage_post_layers)
        self.dec_post_layers = int(dec_post_layers)
        self.res_kernel_size = int(res_kernel_size)
        self.local_n_heads = int(local_n_heads)
        self.local_window_size = int(local_window_size)
        self.use_conv_stride = bool(use_conv_stride)
        self.direct_input_concat = bool(direct_input_concat)
        self.use_unet_skips = bool(use_unet_skips)
        self.use_global_cross_attn = bool(use_global_cross_attn)
        self.use_upsample_decoder = bool(use_upsample_decoder)
        self.multi_depth_cross_attn = bool(multi_depth_cross_attn)
        self.mtp_loss_weight = float(mtp_loss_weight)
        self.local_dropout = float(local_dropout)
        self.fsq_levels = [int(v) for v in fsq_levels] if fsq_levels is not None else None
        self.fsq_alpha = float(fsq_alpha)
        self.fsq_contrastive_weight = float(fsq_contrastive_weight)
        self.fsq_contrastive_temp = float(fsq_contrastive_temp)
        self.fsq_contrastive_max_samples = int(fsq_contrastive_max_samples)
        self.stage_dims = [int(d) for d in stage_dims] if stage_dims is not None else None
        self.bytes_per_token = float(bytes_per_token)

    @property
    def total_stride(self) -> int:
        return math.prod(self.strides)
