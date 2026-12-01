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
        max_new_tokens: int | None = None,
        max_length: int | None = None,
        temperature: float = 0.0,
        top_k: int | None = None,
        top_p: float | None = None,
        stopping_criteria=None,
        eos_token_id: int | list[int] | None = None,
        **kwargs,
    ) -> torch.Tensor:
        """Full-prefix autoregressive generation (compatible with lm-eval-harness generate_until)."""
        pad_token_id = kwargs.pop("pad_token_id", self.generation_config.pad_token_id)
        if eos_token_id is None:
            eos_token_id = self.generation_config.eos_token_id
        if pad_token_id is None:
            pad_token_id = eos_token_id[0] if isinstance(eos_token_id, (list, tuple)) else eos_token_id
        if pad_token_id is None:
            pad_token_id = 0
        kwargs.pop("use_cache", None)
        if "do_sample" in kwargs:
            if kwargs.pop("do_sample") and temperature == 0:
                temperature = 1.0
            else:
                temperature = 0.0

        if max_new_tokens is None:
            if max_length is not None:
                max_new_tokens = max(0, int(max_length) - input_ids.size(1))
            else:
                max_new_tokens = 20

        if eos_token_id is None:
            eos_ids: list[int] = []
        elif isinstance(eos_token_id, int):
            eos_ids = [eos_token_id]
        else:
            eos_ids = [int(x) for x in eos_token_id]

        generated = input_ids
        B = generated.size(0)
        finished = torch.zeros(B, dtype=torch.bool, device=generated.device)
        max_ctx = self.config.max_position_embeddings * self.config.total_stride

        for _ in range(int(max_new_tokens)):
            cur_in = generated[:, -max_ctx:] if generated.size(1) > max_ctx else generated
            cur_am = attention_mask[:, -max_ctx:] if (attention_mask is not None and attention_mask.size(1) > max_ctx) else attention_mask
            out = self(input_ids=cur_in, attention_mask=cur_am, use_cache=False)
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

            if eos_ids:
                next_token = torch.where(
                    finished.unsqueeze(-1),
                    torch.full_like(next_token, int(pad_token_id)),
                    next_token,
                )
            generated = torch.cat([generated, next_token], dim=-1)
            if attention_mask is not None:
                attention_mask = torch.cat(
                    [attention_mask, (~finished).to(attention_mask.dtype).unsqueeze(-1)],
                    dim=-1,
                )

            if eos_ids:
                hit_eos = torch.zeros(B, dtype=torch.bool, device=generated.device)
                for eid in eos_ids:
                    hit_eos |= next_token.squeeze(-1) == eid
                finished |= hit_eos
                if finished.all():
                    break
            if stopping_criteria is not None:
                stop_res = stopping_criteria(generated, None)
                if isinstance(stop_res, torch.Tensor):
                    if stop_res.all().item():
                        break
                elif stop_res:
                    break
        return generated
