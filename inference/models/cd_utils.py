# Derived in part from VCD (https://github.com/DAMO-NLP-SG/VCD, Apache-2.0); see LICENSE.VCD.
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch


def _infer_T_from_video_grid_thw(video_grid_thw: torch.Tensor) -> int:
    """
    Infer T from `video_grid_thw`.

    Accept shapes:
    - (3,)
    - (1, 3)
    - (B, 3)  (assumes all samples share the same T; uses the first row)
    """
    g = video_grid_thw
    if not torch.is_tensor(g):
        raise ValueError("video_grid_thw must be a torch.Tensor")
    if g.ndim == 1 and g.numel() == 3:
        T = int(g[0].item())
    elif g.ndim == 2 and g.shape[-1] == 3 and g.shape[0] >= 1:
        # NOTE: for (B, 3) we assume all samples share the same T; otherwise this is ambiguous.
        T = int(g[0, 0].item())
    else:
        raise ValueError(f"Unsupported video_grid_thw shape: {tuple(g.shape)}")
    if T <= 0:
        raise ValueError(f"Invalid T inferred from video_grid_thw: {T}")
    return T


def make_tcd_negative_pixel_values(
    pixel_values_videos: torch.Tensor,
    stride: int = 2,
    shuffle_block: int = 0,
    seed: int = 0,
    video_grid_thw: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Temporal Contrastive Decoding (TCD) negative branch constructor.

    IMPORTANT: This only applies **temporal degradation**:
    - Downsample along time with `stride`, but keeps the original frame count by repetition.
    - Optionally shuffle blocks along time (`shuffle_block` > 0), preserving per-block content.

    This avoids changing spatial content (no blur/noise), and avoids changing tensor shapes
    expected by the model (frame count stays the same).
    """
    if not torch.is_tensor(pixel_values_videos):
        raise TypeError(f"pixel_values_videos must be a torch.Tensor, got {type(pixel_values_videos)}")
    # Qwen3-VL often uses flattened patch tokens for video: [N, D] or [B, N, D],
    # with a companion `video_grid_thw` describing (T, H, W). Support both.
    if pixel_values_videos.ndim < 2:
        raise ValueError(f"Unsupported pixel_values_videos ndim={pixel_values_videos.ndim}")
    if pixel_values_videos.ndim in (2, 3) and video_grid_thw is None:
        raise ValueError(
            f"Expected video tensor with explicit time dim, or provide video_grid_thw. "
            f"got shape={tuple(pixel_values_videos.shape)}"
        )

    x = pixel_values_videos
    # We may temporarily reshape flattened tokens into explicit time chunks.
    # Track how to restore the original shape.
    restore: Optional[Tuple[str, Tuple[int, ...]]] = None

    # Case A: explicit time dimension exists (typical): [B,T,...] where ndim>=4
    if x.ndim >= 4:
        t_dim = 1
        T = int(x.shape[t_dim])
        base = x
    # Case B: flattened tokens, single sample: [N, D]
    elif x.ndim == 2:
        T = _infer_T_from_video_grid_thw(video_grid_thw)
        N, D = x.shape
        if N % T != 0:
            extra = N % T
            raise ValueError(
                f"Cannot reshape tokens into time chunks: N={N} not divisible by T={T}. "
                f"Extra tokens: {extra}. This can happen if special tokens are included in "
                f"pixel_values_videos or if video_grid_thw is inconsistent."
            )
        tokens_per_frame = N // T
        base = x.view(T, tokens_per_frame, D)
        t_dim = 0
        restore = ("flat", (N, D))
    # Case C: flattened tokens, batched: [B, N, D]
    elif x.ndim == 3:
        # If video_grid_thw is provided, treat as flattened tokens; otherwise treat as explicit time [T,...].
        if video_grid_thw is not None:
            T = _infer_T_from_video_grid_thw(video_grid_thw)
            B, N, D = x.shape
            if N % T != 0:
                extra = N % T
                raise ValueError(
                    f"Cannot reshape batched tokens into time chunks: B={B}, N={N} not divisible by T={T}. "
                    f"Extra tokens: {extra}. This can happen if special tokens are included in "
                    f"pixel_values_videos or if video_grid_thw is inconsistent."
                )
            tokens_per_frame = N // T
            base = x.view(B, T, tokens_per_frame, D)
            t_dim = 1
            restore = ("bflat", (B, N, D))
        else:
            # Explicit time without batch: [T,...]
            t_dim = 0
            T = int(x.shape[t_dim])
            base = x
    else:
        raise ValueError(f"Unsupported pixel_values_videos shape: {tuple(x.shape)}")

    stride = int(stride) if stride is not None else 1
    if stride <= 1:
        x_ds = base
    else:
        idx = torch.arange(0, T, stride, device=x.device)
        x_ds = base.index_select(t_dim, idx)
        # Repeat to keep original length
        # NOTE: The paper describes "chronological downsampling (fewer frames)". We keep the
        # original length by repetition as an engineering approximation to maintain tensor
        # shape compatibility with models that expect a fixed number of frame tokens.
        reps = stride
        x_rep = x_ds.repeat_interleave(reps, dim=t_dim)
        x_ds = x_rep.index_select(t_dim, torch.arange(T, device=x.device))

    shuffle_block = int(shuffle_block) if shuffle_block is not None else 0
    if shuffle_block and shuffle_block > 0 and T >= shuffle_block:
        # NOTE: Block shuffle is an extension (not part of TCD as described in the EventHallusion paper).
        g = torch.Generator(device=x.device)
        g.manual_seed(int(seed))
        num_blocks = (T + shuffle_block - 1) // shuffle_block
        perm = torch.randperm(num_blocks, generator=g, device=x.device)
        # Build permuted indices block-wise
        indices: List[torch.Tensor] = []
        for b in perm.tolist():
            start = b * shuffle_block
            end = min((b + 1) * shuffle_block, T)
            indices.append(torch.arange(start, end, device=x.device))
        perm_idx = torch.cat(indices, dim=0)
        x_ds = x_ds.index_select(t_dim, perm_idx)

    # Restore to original shape if we reshaped flattened tokens.
    if restore is None:
        return x_ds
    kind, shape = restore
    if kind == "flat":
        N, D = shape
        return x_ds.reshape(N, D)
    if kind == "bflat":
        B, N, D = shape
        return x_ds.reshape(B, N, D)
    raise RuntimeError(f"Unknown restore kind: {kind}")


@torch.no_grad()
def get_cd_logits(
    model,
    input_ids: torch.Tensor,
    video_pos_tensor: torch.Tensor,
    video_neg_tensors: List[torch.Tensor],
    alpha: float,
    beta: float,
    *,
    attention_mask: Optional[torch.Tensor] = None,
    vision_key: str = "pixel_values_videos",
    extra_model_kwargs: Optional[Dict] = None,
    neg_extra_model_kwargs: Optional[Dict] = None,
    neg_agg: str = "mean",
    debug: bool = False,
) -> torch.Tensor:
    """
    Unified contrastive logits: z = (1+alpha)*z_ori - alpha*z_con

    Adaptive plausibility constraint (VCD paper):
      V_head = { y : z_ori[y] >= beta * max(z_ori) }
      z_tilde[y] = z[y] if y in V_head else -inf

    Note on degeneracy:
      The paper states alpha=0 reduces to standard decoding. We therefore skip *all*
      contrastive effects (including beta truncation) when alpha <= 0.

    Notes:
    - This function is intentionally generic for HF-style models: it forwards `vision_key`
      (default: pixel_values_videos) plus optional `extra_model_kwargs` (e.g. video_grid_thw).
    - `video_neg_tensors` can contain K negatives (K>=1). Aggregation uses mean or max.
    """
    alpha = float(alpha)
    beta = float(beta) if beta is not None else 0.0
    extra_model_kwargs = extra_model_kwargs or {}
    neg_extra_model_kwargs = neg_extra_model_kwargs or extra_model_kwargs

    pos_kwargs = dict(extra_model_kwargs)
    pos_kwargs[vision_key] = video_pos_tensor
    if attention_mask is not None:
        pos_kwargs["attention_mask"] = attention_mask

    out_pos = model(input_ids=input_ids, use_cache=False, return_dict=True, **pos_kwargs)
    logits_pos = out_pos.logits[:, -1, :]  # [B,V]

    # Paper: alpha=0 reduces to standard decoding. Also avoids useless negative forwards.
    if alpha <= 0.0:
        return logits_pos

    if not video_neg_tensors:
        if debug:
            print(f"[CD_DEBUG] WARNING: video_neg_tensors is empty, returning logits_pos (CD not applied)", flush=True)
        fused = logits_pos
    else:
        neg_logits = []
        for i, vneg in enumerate(video_neg_tensors):
            neg_kwargs = dict(neg_extra_model_kwargs)
            neg_kwargs[vision_key] = vneg
            if attention_mask is not None:
                neg_kwargs["attention_mask"] = attention_mask
            out_neg = model(input_ids=input_ids, use_cache=False, return_dict=True, **neg_kwargs)
            neg_logits.append(out_neg.logits[:, -1, :])
        stack = torch.stack(neg_logits, dim=0)  # [K,B,V]
        if neg_agg == "max":
            logits_neg = stack.max(dim=0).values
        else:
            logits_neg = stack.mean(dim=0)

        fused = (1.0 + alpha) * logits_pos - alpha * logits_neg
        
        if debug:
            diff = logits_pos - logits_neg
            print(f"[CD_DEBUG] alpha={alpha}, neg_count={len(video_neg_tensors)}, "
                  f"max_diff={diff.max().item():.6f}, mean_diff={diff.mean().item():.6f}, "
                  f"std_diff={diff.std().item():.6f}", flush=True)

    if beta and beta > 0:
        # V_head is defined from z_ori, truncation is applied on z.
        thr = (beta * logits_pos.max(dim=-1, keepdim=True).values).to(dtype=logits_pos.dtype)
        mask = logits_pos >= thr
        fused = fused.masked_fill(~mask, float("-inf"))

    return fused


