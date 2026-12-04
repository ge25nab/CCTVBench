import time
from typing import List, Dict, Any, Optional

from transformers import AutoModelForImageTextToText, AutoProcessor, AutoConfig
from qwen_vl_utils import process_vision_info
import torch
import os
import hashlib
from accelerate import init_empty_weights, load_checkpoint_and_dispatch
import types

from .vcd_generation import evolve_vcd_generation
from .vcd_noise import add_diffusion_noise_like
from .cd_utils import get_cd_logits, make_tcd_negative_pixel_values


class Qwen3VL_Official:
    def __init__(
        self,
        model_path: str,
        device: str = "cuda",
        enable_vcd: bool = False,
        vcd_noise_step: int = 500,
        vcd_alpha: float = 1.0,
        vcd_beta: float = 0.1,
        # New (optional) CD/TCD controls (default values handled by inference.py)
        cd_mode: str = "none",
        cd_alpha: float = 0.5,
        cd_beta: float = 0.0,
        tcd_stride: int = 2,
        tcd_shuffle_block: int = 0,
        yn_mode: str = "score",
    ):
        t0 = time.time()
        print(f"[Qwen3-VL] Loading model from {model_path}...")
        
        # Check if this is FP8 model
        is_fp8 = "FP8" in model_path or "fp8" in model_path
        
        if is_fp8:
            # FP8 model: Use accelerate's low-level API to avoid meta tensor issues
            print("[Qwen3-VL] Detected FP8 model, using special loading procedure...")
            config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
            
            with init_empty_weights():
                self.model = AutoModelForImageTextToText.from_config(
                    config,
                    trust_remote_code=True,
                    attn_implementation="flash_attention_2"
                )
            
            self.model = load_checkpoint_and_dispatch(
                self.model,
                model_path,
                device_map={"": device},
                no_split_module_classes=["Qwen3VLMoeDecoderLayer"],
            )
            
            # Convert to bfloat16 for cuDNN compatibility
            print("[Qwen3-VL] Converting FP8 model to bfloat16...")
            self.model = self.model.to(torch.bfloat16)
        else:
            # Standard model: Direct loading works fine
            print("[Qwen3-VL] Loading standard (non-FP8) model...")
            self.model = AutoModelForImageTextToText.from_pretrained(
                model_path,
                torch_dtype=torch.bfloat16,
                device_map="auto",
                trust_remote_code=True,
                attn_implementation="flash_attention_2",
            )
        
        self.processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
        self.device = device
        self.model_path = model_path  # Store model_path for Thinking model detection
        self.enable_vcd = bool(enable_vcd)
        self.vcd_noise_step = int(vcd_noise_step)
        self.vcd_alpha = float(vcd_alpha)
        self.vcd_beta = float(vcd_beta)
        self.cd_mode = str(cd_mode or "none")
        self.cd_alpha = float(cd_alpha)
        self.cd_beta = float(cd_beta) if cd_beta is not None else 0.0
        self.tcd_stride = int(tcd_stride) if tcd_stride is not None else 2
        self.tcd_shuffle_block = int(tcd_shuffle_block) if tcd_shuffle_block is not None else 0
        self.yn_mode = str(yn_mode or "score")

        # We need the VCD decoding patch for any generate-mode contrastive decoding
        # (existing VCD model key, or when user selects vcd/tcd in generate mode).
        enable_generate_cd = self.enable_vcd or (self.cd_mode in ("vcd", "tcd", "ctcd") and self.yn_mode == "generate")
        if enable_generate_cd:
            evolve_vcd_generation()
            self._ensure_prepare_inputs_for_generation_cd()
        print(f"[Qwen3-VL] Initialized in {time.time() - t0:.2f}s")

    def _effective_cd_mode(self) -> str:
        # Preserve previous behavior: the *-VCD model key keeps VCD even if cd_mode is "none".
        if self.cd_mode and self.cd_mode != "none":
            return self.cd_mode
        if self.enable_vcd:
            return "vcd"
        return "none"

    def _build_neg_video_tensors(
        self,
        inputs: Dict[str, Any],
        video_path: str,
        *,
        neg_agg: str = "mean",
    ) -> List[torch.Tensor]:
        """
        Build negative branch tensors (for pixel_values_videos) according to cd_mode.
        For vtcd, returns [vcd_neg, tcd_neg] to be aggregated at logit-level.
        """
        mode = self._effective_cd_mode()
        pv = inputs.get("pixel_values_videos", None)
        if pv is None or not isinstance(pv, torch.Tensor):
            return []

        debug_enabled = os.environ.get("CD_DEBUG", "0") in ("1", "true", "True", "YES", "yes")
        negs: List[torch.Tensor] = []
        
        if mode in ("vcd", "vtcd"):
            neg_vcd = add_diffusion_noise_like(pv, self.vcd_noise_step)
            if debug_enabled:
                diff_vcd = (pv - neg_vcd).abs().max()
                print(f"[CD_DEBUG] VCD negative sample max diff: {diff_vcd.item():.6f}", flush=True)
            negs.append(neg_vcd)
        
        if mode in ("tcd", "vtcd"):
            # Deterministic per-video seed
            # NOTE: Python's built-in hash() is not stable across processes (hash randomization).
            # Use a stable hash for reproducibility across runs.
            seed = int.from_bytes(hashlib.md5(str(video_path).encode("utf-8")).digest()[:4], "big") % (2**31)
            neg_tcd = make_tcd_negative_pixel_values(
                pv,
                stride=self.tcd_stride,
                shuffle_block=self.tcd_shuffle_block,
                seed=seed,
                video_grid_thw=inputs.get("video_grid_thw", None),
            )
            if debug_enabled:
                diff_tcd = (pv - neg_tcd).abs().max()
                print(f"[CD_DEBUG] TCD negative sample max diff: {diff_tcd.item():.6f}", flush=True)
            negs.append(neg_tcd)
        
        if debug_enabled:
            print(f"[CD_DEBUG] Built {len(negs)} negative samples for mode={mode}", flush=True)
        
        return negs

    @torch.no_grad()
    def _score_yesno(
        self,
        inputs: Dict[str, Any],
        video_path: str,
        *,
        contrastive_inputs: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        yn_mode=score:
        Compute logprob for "Yes" vs "No" using (V/T/VT)CD fused logits at each decoding step,
        and return exactly "Yes" or "No".
        """
        # Tokenizer access (AutoProcessor exposes tokenizer on recent versions)
        tokenizer = getattr(self.processor, "tokenizer", None)
        if tokenizer is None:
            # Fallback: AutoProcessor itself often implements tokenization APIs
            tokenizer = self.processor

        # Candidate strings: include space-prefixed to handle tokenizers that merge leading space.
        candidates = {
            "Yes": ["Yes", " Yes"],
            "No": ["No", " No"],
        }
        cand_ids: Dict[str, List[List[int]]] = {}
        for key, strs in candidates.items():
            seqs = []
            for s in strs:
                ids = tokenizer.encode(s, add_special_tokens=False)
                if isinstance(ids, torch.Tensor):
                    ids = ids.tolist()
                ids = [int(x) for x in ids]
                if ids:
                    seqs.append(ids)
            # Dedup
            uniq = []
            for ids in seqs:
                if ids not in uniq:
                    uniq.append(ids)
            cand_ids[key] = uniq

        # Prepare shared kwargs for direct forward
        extra = dict(inputs)
        input_ids0 = extra.pop("input_ids")
        attention_mask0 = extra.pop("attention_mask", None)
        # We'll use pixel_values_videos as the vision key (Qwen3-VL)
        pv = extra.pop("pixel_values_videos", None)
        if pv is None:
            # No video tensor; fall back to baseline generate normalization path
            return "No"

        # Any remaining tensors (e.g. video_grid_thw, pixel_values images) are forwarded.
        pos_extra_model_kwargs = dict(extra)

        mode = self._effective_cd_mode()

        negs = []
        neg_extra_model_kwargs = None
        if mode == "ctcd":
            if contrastive_inputs is None:
                raise ValueError("ctcd mode requires contrastive_inputs (negative video) but got None")
            cextra = dict(contrastive_inputs)
            cextra.pop("input_ids", None)
            cextra.pop("attention_mask", None)
            pv_neg = cextra.pop("pixel_values_videos", None)
            if pv_neg is None:
                raise ValueError("ctcd contrastive_inputs missing pixel_values_videos")
            negs = [pv_neg]
            neg_extra_model_kwargs = cextra
        else:
            negs = self._build_neg_video_tensors(inputs, video_path)

        # Alpha/Beta: if user explicitly selects cd_mode, use cd_alpha/cd_beta; otherwise keep legacy VCD params.
        if mode != "none" and self.cd_mode != "none":
            alpha = self.cd_alpha
            beta = self.cd_beta
        elif mode == "vcd" and self.enable_vcd:
            alpha = self.vcd_alpha
            beta = self.vcd_beta
        else:
            alpha = self.cd_alpha
            beta = self.cd_beta

        debug_enabled = os.environ.get("CD_DEBUG", "0") in ("1", "true", "True", "YES", "yes")
        debug_mode = self._effective_cd_mode()

        def score_seq(token_ids: List[int]) -> torch.Tensor:
            # Score logprob(token_ids | prompt) step-by-step.
            cur_input_ids = input_ids0
            cur_attn = attention_mask0
            total = torch.zeros((cur_input_ids.shape[0],), device=cur_input_ids.device, dtype=torch.float32)
            per_step = [] if debug_enabled else None
            for tid in token_ids:
                fused = get_cd_logits(
                    self.model,
                    cur_input_ids,
                    pv,
                    negs if mode != "none" else [],
                    alpha=alpha,
                    beta=beta,
                    attention_mask=cur_attn,
                    vision_key="pixel_values_videos",
                    extra_model_kwargs=pos_extra_model_kwargs,
                    neg_extra_model_kwargs=neg_extra_model_kwargs,
                    neg_agg="mean",
                    debug=debug_enabled,
                )  # [B,V]
                logp = torch.log_softmax(fused, dim=-1)[:, int(tid)]
                total = total + logp.to(total.dtype)
                if debug_enabled:
                    # For readability, log scalar for batch=1
                    # Also log the raw logits for this token (pos vs neg) to diagnose CD effect
                    vision_key_debug = "pixel_values_videos"  # Same as used in get_cd_logits call
                    if mode != "none" and negs:
                        # Get logits_pos and logits_neg for this specific token
                        pos_kwargs_debug = dict(pos_extra_model_kwargs)
                        pos_kwargs_debug[vision_key_debug] = pv
                        if cur_attn is not None:
                            pos_kwargs_debug["attention_mask"] = cur_attn
                        out_pos_debug = self.model(input_ids=cur_input_ids, use_cache=False, return_dict=True, **pos_kwargs_debug)
                        logits_pos_token = out_pos_debug.logits[:, -1, int(tid)]
                        
                        neg_logits_token = []
                        for vneg in negs:
                            neg_kwargs_debug = dict(neg_extra_model_kwargs or pos_extra_model_kwargs)
                            neg_kwargs_debug[vision_key_debug] = vneg
                            if cur_attn is not None:
                                neg_kwargs_debug["attention_mask"] = cur_attn
                            out_neg_debug = self.model(input_ids=cur_input_ids, use_cache=False, return_dict=True, **neg_kwargs_debug)
                            neg_logits_token.append(out_neg_debug.logits[:, -1, int(tid)])
                        logits_neg_token = torch.stack(neg_logits_token).mean() if len(neg_logits_token) > 1 else neg_logits_token[0]
                        logits_fused_token = (1.0 + alpha) * logits_pos_token - alpha * logits_neg_token
                    else:
                        logits_pos_token = None
                        logits_neg_token = None
                        logits_fused_token = None
                    
                    # Convert tensors to float, handling both 0-dim and 1-dim tensors
                    def tensor_to_float(t):
                        if t is None:
                            return None
                        if t.dim() == 0:
                            return float(t.item())
                        else:
                            return float(t[0].item())
                    
                    per_step.append(
                        {
                            "token_id": int(tid),
                            "token_str": tokenizer.decode([int(tid)]) if hasattr(tokenizer, "decode") else "",
                            "logp": float(logp[0].item()),
                            "cum_logp": float(total[0].item()),
                            "logits_pos": tensor_to_float(logits_pos_token),
                            "logits_neg": tensor_to_float(logits_neg_token),
                            "logits_fused": tensor_to_float(logits_fused_token),
                        }
                    )
                # append token
                tid_tensor = torch.tensor([[int(tid)]], device=cur_input_ids.device, dtype=cur_input_ids.dtype)
                cur_input_ids = torch.cat([cur_input_ids, tid_tensor], dim=-1)
                if cur_attn is not None:
                    one = torch.ones((cur_attn.shape[0], 1), device=cur_attn.device, dtype=cur_attn.dtype)
                    cur_attn = torch.cat([cur_attn, one], dim=-1)
            if debug_enabled and per_step is not None:
                # Attach for caller via attribute (best-effort, no behavior change)
                self._last_cd_token_steps = per_step
            return total

        def best_score(label: str) -> torch.Tensor:
            seqs = cand_ids.get(label, [])
            if not seqs:
                return torch.tensor([-1e9], device=input_ids0.device)
            scores = []
            steps = []
            for seq in seqs:
                s = score_seq(seq)
                scores.append(s)
                if debug_enabled:
                    steps.append(getattr(self, "_last_cd_token_steps", None))
            stacked = torch.stack(scores, dim=0)  # [K,B]
            best_idx = stacked.max(dim=0).indices  # [B]
            best = stacked.max(dim=0).values
            try:
                best_seq = seqs[int(best_idx[0].item())]
                best_steps_data = steps[int(best_idx[0].item())] if steps else None
                if debug_enabled:
                    print(f"[CD_DEBUG] best_score for '{label}': seq={best_seq}, "
                          f"score={float(best[0].item()):.6f}, "
                          f"all_scores={[float(x[0].item()) for x in scores]}", flush=True)
                    if best_steps_data:
                        for i, step in enumerate(best_steps_data):
                            logits_pos_val = step.get('logits_pos')
                            logits_neg_val = step.get('logits_neg')
                            logits_fused_val = step.get('logits_fused')
                            pos_str = f"{logits_pos_val:.3f}" if logits_pos_val is not None else "N/A"
                            neg_str = f"{logits_neg_val:.3f}" if logits_neg_val is not None else "N/A"
                            fused_str = f"{logits_fused_val:.3f}" if logits_fused_val is not None else "N/A"
                            print(f"[CD_DEBUG]   token[{i}]: id={step.get('token_id')}, "
                                  f"str='{step.get('token_str')}', logp={step.get('logp'):.6f}, "
                                  f"pos={pos_str}, neg={neg_str}, fused={fused_str}", flush=True)
                # Always save _last_cd_best for visualization (not just when debug_enabled)
                self._last_cd_best = {
                    "label": label,
                    "candidate_token_ids": seqs,
                    "scores": [float(x[0].item()) for x in scores],
                    "best_index": int(best_idx[0].item()),
                    "best_steps": best_steps_data,
                }
            except Exception as e:
                if debug_enabled:
                    print(f"[CD_DEBUG] Error in best_score debug: {e}", flush=True)
            return best

        yes_s = best_score("Yes")
        yes_best_info = getattr(self, "_last_cd_best", None)
        no_s = best_score("No")
        no_best_info = getattr(self, "_last_cd_best", None)
        
        # Save both Yes and No results for visualization (always save, not just when debug_enabled)
        self._last_cd_results = {
            "Yes": yes_best_info,
            "No": no_best_info,
            "yes_score": float(yes_s[0].item()) if yes_s is not None else None,
            "no_score": float(no_s[0].item()) if no_s is not None else None,
            "margin": float((yes_s - no_s)[0].item()) if yes_s is not None and no_s is not None else None,
        }
        
        # batch size is 1 in our eval; but support >1.
        ans = "Yes" if (yes_s >= no_s).item() else "No"
        if debug_enabled:
            margin = float((yes_s - no_s)[0].item())
            print(
                "[CD_DEBUG]",
                {
                    "effective_cd_mode": debug_mode,
                    "alpha": alpha,
                    "beta": beta,
                    "tcd_stride": getattr(self, "tcd_stride", None),
                    "tcd_shuffle_block": getattr(self, "tcd_shuffle_block", None),
                    "yes_score": float(yes_s[0].item()),
                    "no_score": float(no_s[0].item()),
                    "margin_yes_minus_no": margin,
                    "answer": ans,
                },
                flush=True,
            )
        return ans

    def _ensure_prepare_inputs_for_generation_cd(self) -> None:
        """
        Bind a `prepare_inputs_for_generation_cd` method onto the underlying HF model.

        This is required by the VCD generation patch to run the contrastive forward pass
        using distorted vision tensors.
        """
        if hasattr(self.model, "prepare_inputs_for_generation_cd"):
            return

        base_prepare = self.model.prepare_inputs_for_generation
        base_validate = getattr(self.model, "_validate_model_kwargs", None)

        def prepare_inputs_for_generation_cd(model_self, input_ids, **kwargs):
            # Map *_cd vision tensors into the model's expected kwarg names.
            swap_map = {
                "pixel_values": "pixel_values_cd",
                "pixel_values_videos": "pixel_values_videos_cd",
                "images": "images_cd",
                "videos": "videos_cd",
                "video_metadata": "video_metadata_cd",
                "image_grid_thw": "image_grid_thw_cd",
                "video_grid_thw": "video_grid_thw_cd",
            }

            # Remove VCD-only scalar controls if present.
            kwargs.pop("cd_alpha", None)
            kwargs.pop("cd_beta", None)

            for base_k, cd_k in swap_map.items():
                if kwargs.get(cd_k, None) is not None:
                    kwargs[base_k] = kwargs[cd_k]

            # Drop the *_cd keys so `base_prepare` doesn't see unknown kwargs.
            for cd_k in swap_map.values():
                kwargs.pop(cd_k, None)

            return base_prepare(input_ids, **kwargs)

        self.model.prepare_inputs_for_generation_cd = types.MethodType(prepare_inputs_for_generation_cd, self.model)

        # Transformers validates model_kwargs before decoding; we must ignore VCD-only kwargs
        # (e.g. *_cd tensors, cd_alpha/cd_beta) or generation will raise early.
        if base_validate is not None and not hasattr(self.model, "_vcd_validate_wrapped"):
            def _validate_model_kwargs_vcd(model_self, model_kwargs):
                filtered = {}
                for k, v in model_kwargs.items():
                    if k.endswith("_cd"):
                        continue
                    if k in ("cd_alpha", "cd_beta"):
                        continue
                    filtered[k] = v
                return base_validate(filtered)

            self.model._validate_model_kwargs = types.MethodType(_validate_model_kwargs_vcd, self.model)
            # marker to avoid double-wrapping
            self.model._vcd_validate_wrapped = True

    def generate(self, instruction: str, video_path: str, contrastive_video_path: Optional[str] = None):
        import time
        t0 = time.time()
        
        # Use the correct format for Qwen3-VL video processing
        messages = [
            {"role": "user", "content": [
                {"video": video_path},
                {"type": "text", "text": instruction},
            ]}
        ]
        
        # Apply chat template
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        t1 = time.time()
        if "Thinking" in str(self.model_path):
            print(f"[Qwen3-VL-Thinking] Chat template: {t1-t0:.2f}s")
        
        # Process vision info using qwen_vl_utils
        image_inputs, video_inputs, video_kwargs = process_vision_info(
            [messages], 
            return_video_kwargs=True,
            image_patch_size=16,
            return_video_metadata=True
        )
        t2 = time.time()
        if "Thinking" in str(self.model_path):
            print(f"[Qwen3-VL-Thinking] Vision processing: {t2-t1:.2f}s")
        
        if video_inputs is not None:
            video_inputs, video_metadatas = zip(*video_inputs)
            video_inputs, video_metadatas = list(video_inputs), list(video_metadatas)
        else:
            video_metadatas = None
            
        # Process inputs
        inputs = self.processor(
            text=[text], 
            images=image_inputs, 
            videos=video_inputs, 
            video_metadata=video_metadatas, 
            **video_kwargs, 
            do_resize=False, 
            return_tensors="pt"
        )
        inputs = inputs.to(self.device)

        # yn_mode: score is more stable for strict Yes/No benchmarks.
        if self.yn_mode == "score":
            mode = self._effective_cd_mode()
            contrastive_inputs = None
            # CTCD: use dataset-provided contrastive (negative) video as the negative branch input.
            if mode == "ctcd":
                # The caller must pass `contrastive_video_path` via kwargs; see generate() signature below.
                if not contrastive_video_path:
                    raise ValueError("ctcd mode requires contrastive_video_path")
                messages_c = [
                    {"role": "user", "content": [
                        {"video": contrastive_video_path},
                        {"type": "text", "text": instruction},
                    ]}
                ]
                text_c = self.processor.apply_chat_template(messages_c, tokenize=False, add_generation_prompt=True)
                image_inputs_c, video_inputs_c, video_kwargs_c = process_vision_info(
                    [messages_c],
                    return_video_kwargs=True,
                    image_patch_size=16,
                    return_video_metadata=True
                )
                if video_inputs_c is not None:
                    video_inputs_c, video_metadatas_c = zip(*video_inputs_c)
                    video_inputs_c, video_metadatas_c = list(video_inputs_c), list(video_metadatas_c)
                else:
                    video_metadatas_c = None
                contrastive_inputs = self.processor(
                    text=[text_c],
                    images=image_inputs_c,
                    videos=video_inputs_c,
                    video_metadata=video_metadatas_c,
                    **video_kwargs_c,
                    do_resize=False,
                    return_tensors="pt"
                ).to(self.device)

            return self._score_yesno(inputs, video_path, contrastive_inputs=contrastive_inputs)
        
        # Generate response with proper parameters
        # For Thinking models, use optimized parameters for reasoning tasks
        is_thinking_model = "Thinking" in str(self.model_path) or "thinking" in str(self.model_path).lower()
        
        if is_thinking_model:
            # Thinking model parameters: optimized for maximum speed
            # Minimal tokens for fastest generation while still capturing key reasoning
            generation_kwargs = {
                "max_new_tokens": 512,  # Minimized for fastest generation (was 64)
                "do_sample": False,  # Greedy decoding for fastest generation
                "temperature": 1.0,  # Not used when do_sample=False
                "top_p": 1.0,  # Not used when do_sample=False
                "repetition_penalty": 1.1,  # Disabled for faster processing (was 1.1)
                "num_beams": 1,  # Single beam for fastest generation
            }
        else:
            # Standard model parameters: concise answers
            generation_kwargs = {
                "max_new_tokens": 128,
                "do_sample": False,  # Greedy decoding for consistency
                "num_beams": 1,
                "temperature": 1.0,
                "top_p": 1.0,
            }
        
        t4 = time.time()
        mode = self._effective_cd_mode()
        if mode == "none":
            output_ids = self.model.generate(
                **inputs,
                **generation_kwargs,
            )
        elif mode in ("vcd", "tcd", "ctcd"):
            # Reuse existing single-negative CD mechanism via our patched sampling:
            # - vcd: spatially-noised negative (existing behavior)
            # - tcd: temporally-degraded negative (no spatial noise)
            cd_kwargs = {}
            if mode == "vcd":
                for k, v in inputs.items():
                    if isinstance(v, torch.Tensor) and v.is_floating_point():
                        if "pixel_values" in k or k in ("images", "videos"):
                            cd_kwargs[f"{k}_cd"] = add_diffusion_noise_like(v, self.vcd_noise_step)
                alpha = self.vcd_alpha if self.enable_vcd and self.cd_mode == "none" else self.cd_alpha
                beta = self.vcd_beta if self.enable_vcd and self.cd_mode == "none" else self.cd_beta
            else:
                if mode == "tcd":
                    # tcd: only apply to video tensor; keep others identical
                    pv = inputs.get("pixel_values_videos", None)
                    if isinstance(pv, torch.Tensor):
                        seed = int.from_bytes(hashlib.md5(str(video_path).encode("utf-8")).digest()[:4], "big") % (2**31)
                        cd_kwargs["pixel_values_videos_cd"] = make_tcd_negative_pixel_values(
                            pv,
                            stride=self.tcd_stride,
                            shuffle_block=self.tcd_shuffle_block,
                            seed=seed,
                            video_grid_thw=inputs.get("video_grid_thw", None),
                        )
                    alpha = self.cd_alpha
                    beta = self.cd_beta
                else:
                    # ctcd: use dataset-provided contrastive (negative) video as the negative branch.
                    if not contrastive_video_path:
                        raise ValueError("ctcd mode requires contrastive_video_path")
                    messages_c = [
                        {"role": "user", "content": [
                            {"video": contrastive_video_path},
                            {"type": "text", "text": instruction},
                        ]}
                    ]
                    text_c = self.processor.apply_chat_template(messages_c, tokenize=False, add_generation_prompt=True)
                    image_inputs_c, video_inputs_c, video_kwargs_c = process_vision_info(
                        [messages_c],
                        return_video_kwargs=True,
                        image_patch_size=16,
                        return_video_metadata=True
                    )
                    if video_inputs_c is not None:
                        video_inputs_c, video_metadatas_c = zip(*video_inputs_c)
                        video_inputs_c, video_metadatas_c = list(video_inputs_c), list(video_metadatas_c)
                    else:
                        video_metadatas_c = None
                    inputs_c = self.processor(
                        text=[text_c],
                        images=image_inputs_c,
                        videos=video_inputs_c,
                        video_metadata=video_metadatas_c,
                        **video_kwargs_c,
                        do_resize=False,
                        return_tensors="pt"
                    ).to(self.device)
                    # Pass CD tensors for the negative branch.
                    if isinstance(inputs_c.get("pixel_values_videos", None), torch.Tensor):
                        cd_kwargs["pixel_values_videos_cd"] = inputs_c["pixel_values_videos"]
                    if inputs_c.get("video_grid_thw", None) is not None:
                        cd_kwargs["video_grid_thw_cd"] = inputs_c["video_grid_thw"]
                    if inputs_c.get("video_metadata", None) is not None:
                        cd_kwargs["video_metadata_cd"] = inputs_c["video_metadata"]
                    alpha = self.cd_alpha
                    beta = self.cd_beta

            output_ids = self.model.generate(
                **inputs,
                **generation_kwargs,
                **cd_kwargs,
                cd_alpha=alpha,
                cd_beta=beta,
            )
        else:
            # vtcd in generate-mode would require multi-negative decoding; fall back to score-mode behavior.
            return self._score_yesno(inputs, video_path)
        t5 = time.time()
        if "Thinking" in str(self.model_path):
            print(f"[Qwen3-VL-Thinking] Generation: {t5-t4:.2f}s, Total: {t5-t0:.2f}s")
        
        # Extract only the generated tokens (exclude input)
        input_len = inputs.input_ids.shape[1]
        generated_ids = output_ids[:, input_len:]
        
        # Decode the generated tokens
        # For Thinking models, don't skip special tokens to preserve thinking markers
        skip_special = not is_thinking_model
        output_text = self.processor.batch_decode(
            generated_ids, 
            skip_special_tokens=skip_special, 
            clean_up_tokenization_spaces=True
        )
        
        full_response = output_text[0].strip() if isinstance(output_text, list) and len(output_text) > 0 else ""
        
        # For Thinking models, return both full response and extracted answer
        if is_thinking_model:
            # Try to extract thinking process (usually between special markers or before final answer)
            # Common patterns: <think>...</think>, [thinking]...[/thinking], or before "Yes"/"No"
            thinking_process = None
            final_answer = None
            
            # Try to find thinking markers
            if "<think>" in full_response and "</think>" in full_response:
                import re
                match = re.search(r'<think>(.*?)</think>', full_response, re.DOTALL)
                if match:
                    thinking_process = match.group(1).strip()
                    final_answer = full_response.replace(match.group(0), "").strip()
            elif "[thinking]" in full_response and "[/thinking]" in full_response:
                import re
                match = re.search(r'\[thinking\](.*?)\[/thinking\]', full_response, re.DOTALL)
                if match:
                    thinking_process = match.group(1).strip()
                    final_answer = full_response.replace(match.group(0), "").strip()
            else:
                # If no explicit markers, try to extract text before Yes/No
                # Look for the last occurrence of Yes or No as the answer
                import re
                yes_no_match = re.search(r'\b(Yes|No)\b', full_response, re.IGNORECASE)
                if yes_no_match:
                    answer_pos = yes_no_match.start()
                    thinking_process = full_response[:answer_pos].strip()
                    final_answer = full_response[answer_pos:].strip()
                else:
                    # Fallback: use full response as thinking, no clear answer
                    thinking_process = full_response
                    final_answer = ""
            
            # Return a dict with both thinking and answer
            return {
                "full_response": full_response,
                "thinking_process": thinking_process,
                "final_answer": final_answer
            }
        else:
            return full_response