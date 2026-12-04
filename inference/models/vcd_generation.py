# Derived in part from VCD (https://github.com/DAMO-NLP-SG/VCD, Apache-2.0); see LICENSE.VCD.
"""
VCD (Visual Contrastive Decoding) generation patch.

This module provides an **opt-in** patch for HuggingFace `transformers` generation
to support VCD-style contrastive logits during decoding:

    p_vcd ~ softmax((1+alpha)*logits(x,v) - alpha*logits(x,v'))

The patch is designed to be **non-invasive**:
- If no *_cd vision inputs are provided, generation falls back to the original
  transformers implementation (no behavior change).
- Only activates when model_kwargs contains a non-None CD vision tensor, e.g.:
  `pixel_values_videos_cd`, `pixel_values_cd`, `videos_cd`, or `images_cd`.
"""

from __future__ import annotations

from typing import Any, List, Optional, Union

import torch
import torch.distributed as dist
from torch import nn

import transformers
from transformers.generation.logits_process import LogitsProcessorList
from transformers.generation.stopping_criteria import (
    StoppingCriteriaList,
    validate_stopping_criteria,
)


_PATCHED = False
_ORIG_SAMPLE = None
_ORIG__SAMPLE = None
_ORIG_GREEDY_SEARCH = None
_ORIG__GREEDY_SEARCH = None
_ORIG_SAMPLE_FALLBACK = None
_ORIG_GREEDY_FALLBACK = None


def _has_cd_kwargs(model_kwargs: dict) -> bool:
    # Any non-None *_cd vision tensor enables VCD.
    for k in (
        "images_cd",
        "videos_cd",
        "pixel_values_cd",
        "pixel_values_videos_cd",
    ):
        if model_kwargs.get(k, None) is not None:
            return True
    return False


def _get_cd_params(model_kwargs: dict) -> tuple[float, float]:
    cd_alpha = model_kwargs.get("cd_alpha", None)
    cd_beta = model_kwargs.get("cd_beta", None)
    if cd_alpha is None:
        cd_alpha = 0.5
    if cd_beta is None:
        cd_beta = 0.1
    return float(cd_alpha), float(cd_beta)


def _compute_vcd_logits(
    next_token_logits: torch.Tensor,
    next_token_logits_cd: torch.Tensor,
    cd_alpha: float,
    cd_beta: float,
) -> torch.Tensor:
    # Paper: alpha=0 reduces to standard decoding (no contrastive effect / no truncation).
    if cd_alpha is None or float(cd_alpha) <= 0:
        return next_token_logits

    diffs = (1.0 + cd_alpha) * next_token_logits - cd_alpha * next_token_logits_cd

    # Adaptive plausibility constraint (per quoted VCD paragraph):
    #   V_head = { y : z_ori[y] >= beta * max(z_ori) }
    #   z_tilde[y] = z[y] if y in V_head else -inf
    if cd_beta is None or float(cd_beta) <= 0:
        return diffs
    thr = (float(cd_beta) * next_token_logits.max(dim=-1, keepdim=True).values).to(dtype=next_token_logits.dtype)
    mask = next_token_logits >= thr
    return diffs.masked_fill(~mask, -float("inf"))


def _prepare_model_kwargs_cd(model_kwargs: dict) -> dict:
    # Keep a separate kwargs copy for the CD forward pass.
    return model_kwargs.copy()


def _strip_vcd_kwargs(model_kwargs: dict) -> dict:
    """
    Remove VCD-only control keys before passing into a model's
    `prepare_inputs_for_generation`, to avoid unexpected-kwarg errors.
    """
    stripped = {}
    for k, v in model_kwargs.items():
        if k.endswith("_cd"):
            continue
        if k in ("cd_alpha", "cd_beta"):
            continue
        stripped[k] = v
    return stripped


def _ensure_cache_position(input_ids: torch.LongTensor, model_kwargs: dict) -> dict:
    """
    Newer transformers versions rely on `cache_position` inside
    `prepare_inputs_for_generation` / cache-dependent prep.

    The stock generation code initializes this; since we implement a custom
    decoding loop, we must ensure it is present.
    """
    if model_kwargs.get("cache_position", None) is None:
        # 1D tensor is sufficient for internal checks like cache_position[-1]
        model_kwargs["cache_position"] = torch.arange(input_ids.shape[1], device=input_ids.device)
    return model_kwargs


def _vcd_sample(
    self,
    input_ids: torch.LongTensor,
    logits_processor: Optional[LogitsProcessorList] = None,
    stopping_criteria: Optional[StoppingCriteriaList] = None,
    logits_warper: Optional[LogitsProcessorList] = None,
    max_length: Optional[int] = None,
    pad_token_id: Optional[int] = None,
    eos_token_id: Optional[Union[int, List[int]]] = None,
    output_attentions: Optional[bool] = None,
    output_hidden_states: Optional[bool] = None,
    output_scores: Optional[bool] = None,
    return_dict_in_generate: Optional[bool] = None,
    synced_gpus: bool = False,
    streamer: Optional["BaseStreamer"] = None,
    **model_kwargs,
):
    # If user didn't pass CD inputs, defer to original transformers sampling.
    if not _has_cd_kwargs(model_kwargs):
        if _ORIG_SAMPLE_FALLBACK is None:
            raise AttributeError("VCD patch expected an original sample function, but none was found.")
        return _ORIG_SAMPLE_FALLBACK(
            self,
            input_ids=input_ids,
            logits_processor=logits_processor,
            stopping_criteria=stopping_criteria,
            logits_warper=logits_warper,
            max_length=max_length,
            pad_token_id=pad_token_id,
            eos_token_id=eos_token_id,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            output_scores=output_scores,
            return_dict_in_generate=return_dict_in_generate,
            synced_gpus=synced_gpus,
            streamer=streamer,
            **model_kwargs,
        )

    logits_processor = logits_processor if logits_processor is not None else LogitsProcessorList()
    stopping_criteria = stopping_criteria if stopping_criteria is not None else StoppingCriteriaList()
    if max_length is not None:
        stopping_criteria = validate_stopping_criteria(stopping_criteria, max_length)
    logits_warper = logits_warper if logits_warper is not None else LogitsProcessorList()
    pad_token_id = pad_token_id if pad_token_id is not None else self.generation_config.pad_token_id
    eos_token_id = eos_token_id if eos_token_id is not None else self.generation_config.eos_token_id

    if isinstance(eos_token_id, int):
        eos_token_id = [eos_token_id]
    eos_token_id_tensor = torch.tensor(eos_token_id).to(input_ids.device) if eos_token_id is not None else None

    output_scores = output_scores if output_scores is not None else self.generation_config.output_scores
    output_attentions = output_attentions if output_attentions is not None else self.generation_config.output_attentions
    output_hidden_states = (
        output_hidden_states if output_hidden_states is not None else self.generation_config.output_hidden_states
    )
    return_dict_in_generate = (
        return_dict_in_generate
        if return_dict_in_generate is not None
        else self.generation_config.return_dict_in_generate
    )

    scores = () if (return_dict_in_generate and output_scores) else None
    decoder_attentions = () if (return_dict_in_generate and output_attentions) else None
    cross_attentions = () if (return_dict_in_generate and output_attentions) else None
    decoder_hidden_states = () if (return_dict_in_generate and output_hidden_states) else None

    if return_dict_in_generate and self.config.is_encoder_decoder:
        encoder_attentions = model_kwargs["encoder_outputs"].get("attentions") if output_attentions else None
        encoder_hidden_states = model_kwargs["encoder_outputs"].get("hidden_states") if output_hidden_states else None

    unfinished_sequences = torch.ones(input_ids.shape[0], dtype=torch.long, device=input_ids.device)
    this_peer_finished = False

    model_kwargs_cd = _prepare_model_kwargs_cd(model_kwargs)
    cd_alpha, cd_beta = _get_cd_params(model_kwargs)
    model_kwargs = _ensure_cache_position(input_ids, model_kwargs)
    model_kwargs_cd = _ensure_cache_position(input_ids, model_kwargs_cd)

    while True:
        if synced_gpus:
            this_peer_finished_flag = torch.tensor(0.0 if this_peer_finished else 1.0).to(input_ids.device)
            dist.all_reduce(this_peer_finished_flag, op=dist.ReduceOp.SUM)
            if this_peer_finished_flag.item() == 0.0:
                break

        model_inputs = self.prepare_inputs_for_generation(input_ids, **_strip_vcd_kwargs(model_kwargs))
        outputs = self(
            **model_inputs,
            return_dict=True,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
        )

        if synced_gpus and this_peer_finished:
            continue

        next_token_logits = outputs.logits[:, -1, :]

        # CD forward with distorted vision
        if not hasattr(self, "prepare_inputs_for_generation_cd"):
            raise AttributeError(
                "VCD is enabled (found *_cd kwargs) but model is missing `prepare_inputs_for_generation_cd`."
            )
        # CD prepare should handle VCD-only keys itself; pass the full cd kwargs.
        model_inputs_cd = self.prepare_inputs_for_generation_cd(input_ids, **model_kwargs_cd)
        outputs_cd = self(
            **model_inputs_cd,
            return_dict=True,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
        )
        next_token_logits_cd = outputs_cd.logits[:, -1, :]

        cd_logits = _compute_vcd_logits(next_token_logits, next_token_logits_cd, cd_alpha=cd_alpha, cd_beta=cd_beta)
        cd_logits = logits_processor(input_ids, cd_logits)
        cd_logits = logits_warper(input_ids, cd_logits)

        next_token_scores = cd_logits
        cd_probs = nn.functional.softmax(cd_logits, dim=-1)
        next_tokens = torch.multinomial(cd_probs, num_samples=1).squeeze(1)

        if return_dict_in_generate:
            if output_scores:
                scores += (next_token_scores,)
            if output_attentions:
                decoder_attentions += (
                    (outputs.decoder_attentions,) if self.config.is_encoder_decoder else (outputs.attentions,)
                )
                if self.config.is_encoder_decoder:
                    cross_attentions += (outputs.cross_attentions,)
            if output_hidden_states:
                decoder_hidden_states += (
                    (outputs.decoder_hidden_states,) if self.config.is_encoder_decoder else (outputs.hidden_states,)
                )

        if eos_token_id is not None:
            if pad_token_id is None:
                raise ValueError("If `eos_token_id` is defined, make sure that `pad_token_id` is defined.")
            next_tokens = next_tokens * unfinished_sequences + pad_token_id * (1 - unfinished_sequences)

        input_ids = torch.cat([input_ids, next_tokens[:, None]], dim=-1)
        if streamer is not None:
            streamer.put(next_tokens.cpu())
        model_kwargs = self._update_model_kwargs_for_generation(
            outputs, model_kwargs, is_encoder_decoder=self.config.is_encoder_decoder
        )
        model_kwargs_cd = self._update_model_kwargs_for_generation(
            outputs_cd, model_kwargs_cd, is_encoder_decoder=self.config.is_encoder_decoder
        )

        if eos_token_id_tensor is not None:
            unfinished_sequences = unfinished_sequences.mul(
                next_tokens.tile(eos_token_id_tensor.shape[0], 1)
                .ne(eos_token_id_tensor.unsqueeze(1))
                .prod(dim=0)
            )
            if unfinished_sequences.max() == 0:
                this_peer_finished = True

        if stopping_criteria(input_ids, scores):
            this_peer_finished = True

        if this_peer_finished and not synced_gpus:
            break

    if streamer is not None:
        streamer.end()

    # Keep return types simple: for our use-cases, we only need sequences tensor.
    return input_ids


def _vcd_greedy_search(
    self,
    input_ids: torch.LongTensor,
    logits_processor: Optional[LogitsProcessorList] = None,
    stopping_criteria: Optional[StoppingCriteriaList] = None,
    max_length: Optional[int] = None,
    pad_token_id: Optional[int] = None,
    eos_token_id: Optional[Union[int, List[int]]] = None,
    output_attentions: Optional[bool] = None,
    output_hidden_states: Optional[bool] = None,
    output_scores: Optional[bool] = None,
    return_dict_in_generate: Optional[bool] = None,
    synced_gpus: bool = False,
    streamer: Optional["BaseStreamer"] = None,
    **model_kwargs,
):
    # If user didn't pass CD inputs, defer to original transformers greedy search.
    if not _has_cd_kwargs(model_kwargs):
        if _ORIG_GREEDY_FALLBACK is None:
            raise AttributeError("VCD patch expected an original greedy_search function, but none was found.")
        return _ORIG_GREEDY_FALLBACK(
            self,
            input_ids=input_ids,
            logits_processor=logits_processor,
            stopping_criteria=stopping_criteria,
            max_length=max_length,
            pad_token_id=pad_token_id,
            eos_token_id=eos_token_id,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            output_scores=output_scores,
            return_dict_in_generate=return_dict_in_generate,
            synced_gpus=synced_gpus,
            streamer=streamer,
            **model_kwargs,
        )

    logits_processor = logits_processor if logits_processor is not None else LogitsProcessorList()
    stopping_criteria = stopping_criteria if stopping_criteria is not None else StoppingCriteriaList()
    if max_length is not None:
        stopping_criteria = validate_stopping_criteria(stopping_criteria, max_length)
    pad_token_id = pad_token_id if pad_token_id is not None else self.generation_config.pad_token_id
    eos_token_id = eos_token_id if eos_token_id is not None else self.generation_config.eos_token_id

    if isinstance(eos_token_id, int):
        eos_token_id = [eos_token_id]
    eos_token_id_tensor = torch.tensor(eos_token_id).to(input_ids.device) if eos_token_id is not None else None

    output_scores = output_scores if output_scores is not None else self.generation_config.output_scores
    output_attentions = output_attentions if output_attentions is not None else self.generation_config.output_attentions
    output_hidden_states = (
        output_hidden_states if output_hidden_states is not None else self.generation_config.output_hidden_states
    )
    return_dict_in_generate = (
        return_dict_in_generate
        if return_dict_in_generate is not None
        else self.generation_config.return_dict_in_generate
    )

    # We don't build the rich return_dict outputs; our pipeline only needs sequences.
    scores = () if (return_dict_in_generate and output_scores) else None

    unfinished_sequences = torch.ones(input_ids.shape[0], dtype=torch.long, device=input_ids.device)
    this_peer_finished = False

    model_kwargs_cd = _prepare_model_kwargs_cd(model_kwargs)
    cd_alpha, cd_beta = _get_cd_params(model_kwargs)
    model_kwargs = _ensure_cache_position(input_ids, model_kwargs)
    model_kwargs_cd = _ensure_cache_position(input_ids, model_kwargs_cd)

    while True:
        if synced_gpus:
            this_peer_finished_flag = torch.tensor(0.0 if this_peer_finished else 1.0).to(input_ids.device)
            dist.all_reduce(this_peer_finished_flag, op=dist.ReduceOp.SUM)
            if this_peer_finished_flag.item() == 0.0:
                break

        model_inputs = self.prepare_inputs_for_generation(input_ids, **_strip_vcd_kwargs(model_kwargs))
        outputs = self(
            **model_inputs,
            return_dict=True,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
        )

        if synced_gpus and this_peer_finished:
            continue

        next_token_logits = outputs.logits[:, -1, :]

        if not hasattr(self, "prepare_inputs_for_generation_cd"):
            raise AttributeError(
                "VCD is enabled (found *_cd kwargs) but model is missing `prepare_inputs_for_generation_cd`."
            )
        # CD prepare should handle VCD-only keys itself; pass the full cd kwargs.
        model_inputs_cd = self.prepare_inputs_for_generation_cd(input_ids, **model_kwargs_cd)
        outputs_cd = self(
            **model_inputs_cd,
            return_dict=True,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
        )
        next_token_logits_cd = outputs_cd.logits[:, -1, :]

        cd_logits = _compute_vcd_logits(next_token_logits, next_token_logits_cd, cd_alpha=cd_alpha, cd_beta=cd_beta)
        next_token_scores = logits_processor(input_ids, cd_logits)

        next_tokens = torch.argmax(next_token_scores, dim=-1)

        if return_dict_in_generate and output_scores:
            scores += (next_token_scores,)

        if eos_token_id is not None:
            if pad_token_id is None:
                raise ValueError("If `eos_token_id` is defined, make sure that `pad_token_id` is defined.")
            next_tokens = next_tokens * unfinished_sequences + pad_token_id * (1 - unfinished_sequences)

        input_ids = torch.cat([input_ids, next_tokens[:, None]], dim=-1)
        if streamer is not None:
            streamer.put(next_tokens.cpu())
        model_kwargs = self._update_model_kwargs_for_generation(outputs, model_kwargs, is_encoder_decoder=self.config.is_encoder_decoder)
        model_kwargs_cd = self._update_model_kwargs_for_generation(outputs_cd, model_kwargs_cd, is_encoder_decoder=self.config.is_encoder_decoder)

        if eos_token_id_tensor is not None:
            unfinished_sequences = unfinished_sequences.mul(
                next_tokens.tile(eos_token_id_tensor.shape[0], 1)
                .ne(eos_token_id_tensor.unsqueeze(1))
                .prod(dim=0)
            )
            if unfinished_sequences.max() == 0:
                this_peer_finished = True

        if stopping_criteria(input_ids, scores):
            this_peer_finished = True

        if this_peer_finished and not synced_gpus:
            break

    if streamer is not None:
        streamer.end()
    return input_ids


def evolve_vcd_generation() -> None:
    """
    Patch transformers generation to support VCD during `sample` and `greedy_search`.

    Safe to call multiple times.
    """
    global _PATCHED
    global _ORIG_SAMPLE, _ORIG__SAMPLE, _ORIG_SAMPLE_FALLBACK
    global _ORIG_GREEDY_SEARCH, _ORIG__GREEDY_SEARCH, _ORIG_GREEDY_FALLBACK
    if _PATCHED:
        return

    GM = transformers.generation.utils.GenerationMixin

    # Some transformers versions only expose protected methods (e.g. `_sample`) and
    # do not have public `sample`. Handle both safely.
    _ORIG_SAMPLE = getattr(GM, "sample", None)
    _ORIG__SAMPLE = getattr(GM, "_sample", None)
    _ORIG_GREEDY_SEARCH = getattr(GM, "greedy_search", None)
    _ORIG__GREEDY_SEARCH = getattr(GM, "_greedy_search", None)

    _ORIG_SAMPLE_FALLBACK = _ORIG_SAMPLE or _ORIG__SAMPLE
    _ORIG_GREEDY_FALLBACK = _ORIG_GREEDY_SEARCH or _ORIG__GREEDY_SEARCH

    if _ORIG_SAMPLE is not None:
        GM.sample = _vcd_sample
    if _ORIG__SAMPLE is not None:
        GM._sample = _vcd_sample

    if _ORIG_GREEDY_SEARCH is not None:
        GM.greedy_search = _vcd_greedy_search
    if _ORIG__GREEDY_SEARCH is not None:
        GM._greedy_search = _vcd_greedy_search

    _PATCHED = True


