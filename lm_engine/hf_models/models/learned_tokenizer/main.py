# **************************************************
# Learned Tokenizer CausalLM Model
# **************************************************

from __future__ import annotations

import torch
import torch.nn.functional as F

from ...mixins import CausalLMModelMixin
from ...modeling_utils import ParameterizedLinear
from .base import LearnedTokenizerModel, LearnedTokenizerPreTrainedModel
from .config import LearnedTokenizerConfig


class LearnedTokenizerForCausalLM(LearnedTokenizerPreTrainedModel, CausalLMModelMixin):
    base_model_class = LearnedTokenizerModel

    def _init_model(self, config: LearnedTokenizerConfig, **kwargs) -> None:
        self.transformer = self.base_model_class(config, **kwargs)

        if not self._tied_word_embeddings:
            self.lm_head = ParameterizedLinear(
                config.d_local, config.vocab_size, bias=False, std=config.initializer_range
            )

        self.m_width = config.m_width
        self.post_init()

    @torch.inference_mode()
    def generate(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        max_new_tokens: int = 20,
        temperature: float = 0.0,
        top_k: int | None = None,
        top_p: float | None = None,
        **kwargs,
    ) -> torch.Tensor:
        """Full-prefix autoregressive generation (safe for strided & local-conv tokenizers)."""
        pad_token_id = kwargs.pop("pad_token_id", self.generation_config.pad_token_id)
        if pad_token_id is None:
            pad_token_id = self.generation_config.eos_token_id
        kwargs.pop("use_cache", None)
        if "do_sample" in kwargs:
            if kwargs.pop("do_sample") and temperature == 0:
                temperature = 1.0
            else:
                temperature = 0.0

        generated = input_ids
        for _ in range(max_new_tokens):
            out = self(input_ids=generated, attention_mask=attention_mask, use_cache=False)
            lm_logits = out.logits[:, -1, :]
            if temperature == 0:
                next_token = lm_logits.argmax(dim=-1, keepdim=True)
            else:
                lm_logits = lm_logits / temperature
                if top_k is not None and top_k < lm_logits.size(-1):
                    thresh = lm_logits.topk(k=top_k)[0][:, -1:]
                    lm_logits = lm_logits.masked_fill(lm_logits < thresh, -float("inf"))
                if top_p is not None:
                    sorted_logits, sorted_idx = lm_logits.sort(descending=True)
                    cum_probs = F.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
                    remove = cum_probs > top_p
                    remove[..., 1:] = remove[..., :-1].clone()
                    remove[..., 0] = False
                    mask = remove.scatter(1, sorted_idx, remove)
                    lm_logits = lm_logits.masked_fill(mask, -float("inf"))
                probs = F.softmax(lm_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
            generated = torch.cat([generated, next_token], dim=-1)
            if attention_mask is not None:
                attention_mask = torch.cat(
                    [attention_mask, torch.ones((generated.size(0), 1), device=generated.device, dtype=attention_mask.dtype)],
                    dim=-1,
                )
        return generated
