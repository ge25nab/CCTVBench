import os
import torch
from transformers import AutoModelForCausalLM, AutoProcessor
import json
from typing import Dict, Any, List, Optional

from .vcd_generation import evolve_vcd_generation
from .vcd_noise import add_diffusion_noise_like
from .cd_utils import get_cd_logits, make_tcd_negative_pixel_values


class VideoLLaMA3:
    def __init__(
        self,
        model_path,
        device="cuda",
        # VCD parameters
        enable_vcd: bool = False,
        vcd_noise_step: int = 500,
        vcd_alpha: float = 1.0,
        vcd_beta: float = 0.1,
        # CD/TCD parameters
        cd_mode: str = "none",
        cd_alpha: float = 0.5,
        cd_beta: float = 0.1,
        tcd_stride: int = 2,
        tcd_shuffle_block: int = 0,
        yn_mode: str = "score",
    ):
        self.device = device
        self.model_path = model_path
        
        # Store CD parameters
        self.enable_vcd = enable_vcd
        self.vcd_noise_step = vcd_noise_step
        self.vcd_alpha = vcd_alpha
        self.vcd_beta = vcd_beta
        self.cd_mode = cd_mode
        self.cd_alpha = cd_alpha
        self.cd_beta = cd_beta
        self.tcd_stride = tcd_stride
        self.tcd_shuffle_block = tcd_shuffle_block
        self.yn_mode = yn_mode
        
        # Load model and processor
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            trust_remote_code=True,
            device_map={"": device},
            torch_dtype=torch.bfloat16,
            attn_implementation="flash_attention_2",
        )
        self.processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
        
        # Enable VCD generation patch if needed
        enable_generate_cd = self.enable_vcd or (self.cd_mode in ("vcd", "tcd", "ctcd") and self.yn_mode == "generate")
        if enable_generate_cd:
            evolve_vcd_generation()
        
        # Determine effective mode for logging
        effective_mode = self._effective_cd_mode()
        print(f"[VideoLLaMA3] Loaded with enable_vcd={enable_vcd}, cd_mode={cd_mode}, effective_mode={effective_mode}, yn_mode={yn_mode}")
        
    def _effective_cd_mode(self) -> str:
        """Get effective CD mode (VCD takes precedence if enabled)"""
        if self.cd_mode and self.cd_mode != "none":
            return self.cd_mode
        if self.enable_vcd:
            return "vcd"
        return "none"
    
    def _build_neg_video_inputs(
        self,
        inputs: Dict[str, Any],
        video_path: str,
    ) -> List[Dict[str, Any]]:
        """Build negative video inputs for VCD/TCD modes
        
        Returns a list of input dicts with modified pixel_values but
        preserving all other keys (grid_sizes, etc.) from the original inputs.
        """
        mode = self._effective_cd_mode()
        
        if mode == "none":
            return []
        
        # Extract pixel_values from inputs
        pixel_values = inputs.get("pixel_values")
        if pixel_values is None:
            return []
        
        neg_inputs_list = []
        
        if mode == "vcd":
            # VCD: Add noise to pixel values
            noised_pv = add_diffusion_noise_like(
                pixel_values,
                self.vcd_noise_step,
            )
            # Create a copy of all inputs and update pixel_values
            neg_input = dict(inputs)
            neg_input["pixel_values"] = noised_pv
            neg_inputs_list.append(neg_input)
            
        elif mode == "tcd":
            # TCD: Temporal shuffling of video frames
            # VideoLLaMA3 uses flattened tokens, need video_grid_thw for TCD
            video_grid_thw = None
            
            # Try multiple possible keys for grid information
            possible_keys = ["grid_sizes", "video_grid_thw", "grid_size", "num_patches_per_frame"]
            
            for key in possible_keys:
                if key in inputs:
                    grid_info = inputs[key]
                    if isinstance(grid_info, torch.Tensor):
                        # Convert to video_grid_thw format [T, H, W]
                        if grid_info.ndim == 2:
                            # [B, 3] -> take first batch, keep batch dim
                            video_grid_thw = grid_info[0:1]
                        elif grid_info.ndim == 1:
                            # [3] -> add batch dim
                            if grid_info.shape[0] == 3:
                                video_grid_thw = grid_info.unsqueeze(0)
                        elif grid_info.ndim == 0:
                            # Scalar - might be number of frames
                            # This is less reliable, but we can try
                            pass
                    break
            
            # If still None, try to get from processor metadata or model config
            if video_grid_thw is None:
                # Check if processor has metadata
                if hasattr(self.processor, 'image_processor') and hasattr(self.processor.image_processor, 'size'):
                    # Try to infer from processor settings
                    # This is a heuristic - may not be accurate
                    pass
            
            # If still None, we cannot do TCD reliably
            if video_grid_thw is None:
                # For VideoLLaMA3 with flattened tokens, TCD requires grid_sizes
                # Without it, we cannot determine temporal structure
                # Print available keys for debugging
                print(f"[VideoLLaMA3] TCD ERROR: grid_sizes/video_grid_thw not found in inputs.")
                print(f"[VideoLLaMA3] Available input keys: {list(inputs.keys())}")
                print(f"[VideoLLaMA3] pixel_values shape: {pixel_values.shape}")
                print(f"[VideoLLaMA3] TCD cannot be applied without grid information.")
                print(f"[VideoLLaMA3] Please use VCD mode instead, or ensure processor provides grid_sizes.")
                raise ValueError(
                    f"TCD requires grid_sizes/video_grid_thw but not found. "
                    f"Available keys: {list(inputs.keys())}. "
                    f"Use VCD mode instead, or check VideoLLaMA3 processor configuration."
                )
            
            shuffled_pv = make_tcd_negative_pixel_values(
                pixel_values,
                stride=self.tcd_stride,
                shuffle_block=self.tcd_shuffle_block,
                seed=0,
                video_grid_thw=video_grid_thw,
            )
            # Create a copy of all inputs and update pixel_values
            neg_input = dict(inputs)
            neg_input["pixel_values"] = shuffled_pv
            neg_inputs_list.append(neg_input)
        
        return neg_inputs_list
    
    @torch.inference_mode()
    def generate(self, instruction, video_path=None, image_path=None, contrastive_video_path=None, max_new_tokens=1024):
        """
        Generate response based on instruction and optional video/image input.
        
        Args:
            instruction (str): The text instruction/question
            video_path (str, optional): Path to video file
            image_path (str, optional): Path to image file
            contrastive_video_path (str, optional): Path to contrastive video for CTCD mode
            max_new_tokens (int): Maximum number of new tokens to generate
            
        Returns:
            str: Generated response
        """
        # Build conversation format
        conversation = [
            {"role": "system", "content": "You are a helpful assistant."},
            {
                "role": "user",
                "content": []
            }
        ]
        
        # Add video if provided
        if video_path and os.path.exists(video_path):
            conversation[1]["content"].append({
                "type": "video", 
                "video": {"video_path": video_path, "fps": 1, "max_frames": 180}
            })
        
        # Add image if provided
        if image_path and os.path.exists(image_path):
            conversation[1]["content"].append({
                "type": "image", 
                "image": {"image_path": image_path}
            })
        
        # Add text instruction
        conversation[1]["content"].append({
            "type": "text", 
            "text": instruction
        })
        
        # Process inputs
        inputs = self.processor(
            conversation=conversation,
            add_system_prompt=True,
            add_generation_prompt=True,
            return_tensors="pt"
        )
        
        # Move inputs to device
        inputs = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
        if "pixel_values" in inputs:
            inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)
        
        mode = self._effective_cd_mode()
        
        # If using CD and yn_mode is "score", use score-based selection
        if mode != "none" and self.yn_mode == "score":
            return self._generate_with_score_cd(inputs, video_path, contrastive_video_path, instruction)
        
        # Otherwise, use generate mode (or no CD)
        # For generate mode with CD, we need to pass negative inputs
        if mode != "none" and self.yn_mode == "generate":
            if mode == "ctcd" and contrastive_video_path:
                # Process contrastive video
                conversation_neg = [
                    {"role": "system", "content": "You are a helpful assistant."},
                    {
                        "role": "user",
                        "content": [
                            {"type": "video", "video": {"video_path": contrastive_video_path, "fps": 1, "max_frames": 180}},
                            {"type": "text", "text": instruction}
                        ]
                    }
                ]
                inputs_neg = self.processor(
                    conversation=conversation_neg,
                    add_system_prompt=True,
                    add_generation_prompt=True,
                    return_tensors="pt"
                )
                inputs_neg = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in inputs_neg.items()}
                if "pixel_values" in inputs_neg:
                    inputs_neg["pixel_values"] = inputs_neg["pixel_values"].to(torch.bfloat16)
                
                # Add CD parameters to inputs
                inputs["pixel_values_cd"] = inputs_neg["pixel_values"]
                inputs["cd_alpha"] = self.cd_alpha
                inputs["cd_beta"] = self.cd_beta
            else:
                # VCD or TCD: build negative inputs
                neg_inputs = self._build_neg_video_inputs(inputs, video_path)
                if neg_inputs:
                    inputs["pixel_values_cd"] = neg_inputs[0]["pixel_values"]
                    inputs["cd_alpha"] = self.cd_alpha if mode != "vcd" else self.vcd_alpha
                    inputs["cd_beta"] = self.cd_beta if mode != "vcd" else self.vcd_beta
        
        # Generate response
        output_ids = self.model.generate(**inputs, max_new_tokens=max_new_tokens)
        response = self.processor.batch_decode(output_ids, skip_special_tokens=True)[0].strip()
        
        return response
    
    def _generate_with_score_cd(self, inputs: Dict[str, Any], video_path: str, contrastive_video_path: Optional[str] = None, instruction: Optional[str] = None):
        """Generate using score-based contrastive decoding (for Yes/No tasks)"""
        mode = self._effective_cd_mode()
        
        # Get tokenizer
        tokenizer = self.processor.tokenizer
        
        # Extract input_ids and attention_mask
        input_ids = inputs["input_ids"]
        attention_mask = inputs.get("attention_mask")

        # pixel_values are mandatory for VCD/CD; surface a clearer error if missing
        pixel_values = inputs.get("pixel_values")
        if pixel_values is None:
            available_keys = list(inputs.keys())
            raise ValueError(
                f"VideoLLaMA3 processor did not return pixel_values "
                f"(video_path={video_path}, exists={os.path.exists(video_path) if video_path else None}). "
                f"Available keys: {available_keys}"
            )
        
        # Build extra_model_kwargs from inputs (exclude standard keys)
        # VideoLLaMA3 needs grid_sizes and other metadata
        extra_keys = {"input_ids", "attention_mask", "pixel_values"}
        extra_model_kwargs = {k: v for k, v in inputs.items() if k not in extra_keys}
        
        # Build candidate token sequences for Yes/No
        cand_ids = {
            "Yes": [tokenizer.encode("Yes", add_special_tokens=False)],
            "No": [tokenizer.encode("No", add_special_tokens=False)],
        }
        
        # Build negative inputs
        neg_pixel_values_list = []
        neg_extra_kwargs_list = []
        if mode == "ctcd" and contrastive_video_path:
            # CTCD: Use contrastive video with the same instruction
            # The instruction should be the same for both positive and negative videos
            if instruction is None:
                raise ValueError("CTCD mode requires instruction parameter to be passed to _generate_with_score_cd")
            
            conversation_neg = [
                {"role": "system", "content": "You are a helpful assistant."},
                {
                    "role": "user",
                    "content": [
                        {"type": "video", "video": {"video_path": contrastive_video_path, "fps": 1, "max_frames": 180}},
                        {"type": "text", "text": instruction}
                    ]
                }
            ]
            # Process the contrastive video using the same processor and instruction
            inputs_neg = self.processor(
                conversation=conversation_neg,
                add_system_prompt=True,
                add_generation_prompt=True,
                return_tensors="pt"
            )
            inputs_neg = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in inputs_neg.items()}
            if "pixel_values" in inputs_neg:
                inputs_neg["pixel_values"] = inputs_neg["pixel_values"].to(torch.bfloat16)
            
            # For CTCD, we use the same input_ids and attention_mask (same question),
            # but different pixel_values (contrastive video)
            # However, since the processor may produce slightly different input_ids due to video token placement,
            # we'll use the negative input_ids but ensure the text part matches
            # Actually, for VideoLLaMA3, the input_ids structure should be the same if the instruction is the same
            # Only pixel_values differ
            neg_pixel_values_list.append(inputs_neg["pixel_values"])
            # Extract extra kwargs for negative samples (use same as positive except pixel_values)
            neg_extra = {k: v for k, v in inputs_neg.items() if k not in extra_keys}
            neg_extra_kwargs_list.append(neg_extra)
        else:
            # VCD or TCD: Build negative inputs
            neg_inputs = self._build_neg_video_inputs(inputs, video_path)
            for ni in neg_inputs:
                neg_pixel_values_list.append(ni["pixel_values"])
                # Extract extra kwargs for negative samples
                neg_extra = {k: v for k, v in ni.items() if k not in extra_keys}
                neg_extra_kwargs_list.append(neg_extra)
        
        # Use first negative's extra kwargs if available, otherwise use positive's
        neg_extra_model_kwargs = neg_extra_kwargs_list[0] if neg_extra_kwargs_list else extra_model_kwargs
        
        # Determine alpha and beta
        if mode != "none" and self.cd_mode != "none":
            alpha = self.cd_alpha
            beta = self.cd_beta
        elif mode == "vcd" and self.enable_vcd:
            alpha = self.vcd_alpha
            beta = self.vcd_beta
        else:
            alpha = self.cd_alpha
            beta = self.cd_beta
        
        # Score each candidate
        def score_seq(token_ids: List[int]) -> torch.Tensor:
            cur_input_ids = input_ids
            cur_attn = attention_mask
            total = torch.zeros((cur_input_ids.shape[0],), device=cur_input_ids.device, dtype=torch.float32)
            
            for tid in token_ids:
                # Get contrastive logits
                fused = get_cd_logits(
                    self.model,
                    cur_input_ids,
                    pixel_values,
                    neg_pixel_values_list if mode != "none" else [],
                    alpha=alpha,
                    beta=beta,
                    attention_mask=cur_attn,
                    vision_key="pixel_values",
                    extra_model_kwargs=extra_model_kwargs,
                    neg_extra_model_kwargs=neg_extra_model_kwargs,
                    neg_agg="mean",
                    debug=False,
                )
                logp = torch.log_softmax(fused, dim=-1)[:, int(tid)]
                total = total + logp.to(total.dtype)
                
                # Append token
                tid_tensor = torch.tensor([[int(tid)]], device=cur_input_ids.device, dtype=cur_input_ids.dtype)
                cur_input_ids = torch.cat([cur_input_ids, tid_tensor], dim=-1)
                if cur_attn is not None:
                    one = torch.ones((cur_attn.shape[0], 1), device=cur_attn.device, dtype=cur_attn.dtype)
                    cur_attn = torch.cat([cur_attn, one], dim=-1)
            
            return total
        
        # Score Yes and No
        scores = {}
        for label, seqs in cand_ids.items():
            if seqs:
                seq_scores = [score_seq(seq) for seq in seqs]
                scores[label] = max(seq_scores, key=lambda x: x.item())
        
        # Return the label with highest score
        if not scores:
            return "No"
        
        best_label = max(scores.keys(), key=lambda k: scores[k].item())
        return best_label
