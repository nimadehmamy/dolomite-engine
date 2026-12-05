# **************************************************
# Unforgetful CausalLM Model (Bit-Exact Chunked Streaming Generation)
# **************************************************

from __future__ import annotations

import torch
import torch.nn.functional as F

from ...mixins import CausalLMModelMixin
from .base import UnforgetfulModel, UnforgetfulPreTrainedModel
from .config import UnforgetfulConfig


def _sample_next_token(
    lm_logits: torch.Tensor,
    temperature: float,
    top_k: int | None,
    top_p: float | None,
) -> torch.Tensor:
    if temperature == 0:
        return lm_logits.argmax(dim=-1, keepdim=True)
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
    return torch.multinomial(probs, num_samples=1)


class UnforgetfulForCausalLM(UnforgetfulPreTrainedModel, CausalLMModelMixin):
    base_model_class = UnforgetfulModel

    def forward(self, *args, **kwargs):
        for k in ("output_attentions", "output_hidden_states"):
            kwargs.pop(k, None)
        return super().forward(*args, **kwargs)

    @torch.inference_mode()
    def _generate_unpadded(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float,
        top_k: int | None,
        top_p: float | None,
        eos_ids: list[int],
        pad_token_id: int,
        stopping_criteria=None,
    ) -> torch.Tensor:
        """Exact chunked streaming autoregressive decoding for unpadded `(B, T0)` prompts.

        Prefills any completed prompt chunks `[0..C], [S..S+C], ...` through the persistent
        LSTM/GRU/Direct register recurrence in one pass per chunk, then decodes token-by-token
        inside a strictly bounded active chunk buffer of size `<= chunk_size`.
        Bit-for-bit identical to `forward()` for ANY prompt length `T0 >= 1`!
        """
        tr: UnforgetfulModel = self.transformer
        B, T0 = input_ids.shape
        C = tr.chunk_size
        S = tr.chunk_stride
        overlap = C - S

        state = tr.init_memory(B, dtype=tr.wte.weight.dtype)

        # Prefill all completed chunks strictly before the active trailing chunk
        if T0 <= C:
            chunk_buf = input_ids.clone()
        else:
            windows = tr._chunk_windows(T0)
            for start, end, _ in windows[:-1]:
                _, state = tr.forward_chunk(input_ids[:, start:end], state, update_memory=True)
            last_start, last_end, _ = windows[-1]
            chunk_buf = input_ids[:, last_start:last_end].clone()

        generated = input_ids.clone()
        finished = torch.zeros(B, dtype=torch.bool, device=input_ids.device)

        for _ in range(max_new_tokens):
            chunk_full = chunk_buf.size(1) == C
            h_chunk, next_state = tr.forward_chunk(chunk_buf, state, update_memory=chunk_full)
            last_h = h_chunk[:, -1:, :]
            logits = self.get_lm_logits(last_h)
            if self.m_width is not None:
                logits = logits / self.m_width
            next_tok = _sample_next_token(logits[:, -1, :], temperature, top_k, top_p)

            if eos_ids:
                next_tok = torch.where(
                    finished.unsqueeze(-1),
                    torch.full_like(next_tok, int(pad_token_id)),
                    next_tok,
                )
            generated = torch.cat([generated, next_tok], dim=-1)

            if eos_ids:
                hit_eos = torch.zeros(B, dtype=torch.bool, device=generated.device)
                for eid in eos_ids:
                    hit_eos |= next_tok.squeeze(-1) == eid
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

            if chunk_full:
                state = next_state
                if overlap > 0:
                    chunk_buf = torch.cat([chunk_buf[:, -overlap:], next_tok], dim=1)
                else:
                    chunk_buf = next_tok
            else:
                chunk_buf = torch.cat([chunk_buf, next_tok], dim=1)

        return generated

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
        """Exact chunked streaming generation compatible with `lm-evaluation-harness` (`generate_until`)."""
        pad_token_id = kwargs.pop("pad_token_id", self.generation_config.pad_token_id)
        if eos_token_id is None:
            eos_token_id = self.generation_config.eos_token_id
        if pad_token_id is None:
            pad_token_id = eos_token_id[0] if isinstance(eos_token_id, (list, tuple)) else eos_token_id
        if pad_token_id is None:
            pad_token_id = 0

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
        max_new_tokens = int(max_new_tokens)
        if max_new_tokens <= 0:
            return input_ids

        if eos_token_id is None:
            eos_ids: list[int] = []
        elif isinstance(eos_token_id, int):
            eos_ids = [eos_token_id]
        else:
            eos_ids = [int(x) for x in eos_token_id]

        # If batched with left-padding (common in lm-eval-harness generate_until), decode per sample
        # on its unpadded prompt so chunk boundaries align cleanly with true token positions.
        has_left_pad = attention_mask is not None and bool((attention_mask[:, 0] == 0).any().item())
        if has_left_pad and input_ids.size(0) > 1:
            assert attention_mask is not None
            outputs = []
            max_len = 0
            for b in range(input_ids.size(0)):
                valid = attention_mask[b].bool()
                prompt_b = input_ids[b : b + 1, valid]
                if prompt_b.size(1) == 0:
                    prompt_b = input_ids[b : b + 1, -1:]
                gen_b = self._generate_unpadded(
                    prompt_b,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    eos_ids=eos_ids,
                    pad_token_id=int(pad_token_id),
                    stopping_criteria=stopping_criteria,
                )
                # Re-prepend original left padding so output[:, T0:] matches lm-eval-harness slice
                n_left = int((~valid).sum().item())
                if n_left > 0:
                    left_pad = torch.full((1, n_left), int(pad_token_id), dtype=gen_b.dtype, device=gen_b.device)
                    gen_b = torch.cat([left_pad, gen_b], dim=1)
                outputs.append(gen_b)
                max_len = max(max_len, gen_b.size(1))
            padded = []
            for g in outputs:
                if g.size(1) < max_len:
                    rpad = torch.full((1, max_len - g.size(1)), int(pad_token_id), dtype=g.dtype, device=g.device)
                    g = torch.cat([g, rpad], dim=1)
                padded.append(g)
            return torch.cat(padded, dim=0)

        return self._generate_unpadded(
            input_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            eos_ids=eos_ids,
            pad_token_id=int(pad_token_id),
            stopping_criteria=stopping_criteria,
        )
