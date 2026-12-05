# **************************************************
# Unforgetful (Hybrid SWA + Outer Recurrent Registers) Configuration
# **************************************************

from __future__ import annotations

from ...config import CommonConfig


class UnforgetfulConfig(CommonConfig):
    """Configuration for Unforgetful Hybrid SWA + Outer Recurrent-Register Transformers.

    Inherits all standard backbone fields from `CommonConfig` (`vocab_size`, `hidden_size`,
    `num_layers`, `max_position_embeddings`, `sequence_mixer_blocks`, `mlp_blocks`,
    `tie_word_embeddings`, `rope_theta`, `bytes_per_token`, etc.) so `lm_engine.pretrain`,
    FSDP-2, block gradient checkpointing, `torch.compile`, and `lm-evaluation-harness`
    work natively.
    """

    model_type = "unforgetful"

    def __init__(
        self,
        chunk_size: int = 512,
        chunk_stride: int | None = 256,
        swa_window: int | None = 256,
        n_registers: int = 16,
        memory_type: str = "lstm",
        lstm_bottleneck: int = 128,
        gate_bias_init: float = 1.0,
        dropout: float = 0.0,
        bytes_per_token: float = 4.7473,
        **kwargs,
    ) -> None:
        kwargs.setdefault("num_iterations", 0)
        kwargs.setdefault("num_pre_layers", 0)
        kwargs.setdefault("num_post_layers", 0)
        super().__init__(**kwargs)

        self.chunk_size = int(chunk_size)
        self.chunk_stride = int(chunk_stride) if chunk_stride is not None else int(chunk_size)
        assert 1 <= self.chunk_stride <= self.chunk_size, (
            f"chunk_stride ({self.chunk_stride}) must be in [1, chunk_size={self.chunk_size}]"
        )
        self.swa_window = int(swa_window) if swa_window is not None else None
        if self.swa_window is not None:
            assert self.swa_window >= 1, f"Invalid swa_window: {self.swa_window}"

        assert memory_type in ("stateless", "direct", "gru", "lstm", "lstm_lean"), (
            f"Unsupported Unforgetful memory_type: {memory_type}"
        )
        self.memory_type = memory_type
        self.n_registers = 0 if memory_type == "stateless" else int(n_registers)
        if memory_type != "stateless":
            assert self.n_registers > 0, f"memory_type='{memory_type}' requires n_registers > 0"

        self.lstm_bottleneck = int(lstm_bottleneck)
        self.gate_bias_init = float(gate_bias_init)
        self.dropout = float(dropout)
        self.bytes_per_token = float(bytes_per_token)
