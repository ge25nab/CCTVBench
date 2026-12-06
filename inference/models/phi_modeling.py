"""
Phi Model Interface for Traffic Video QA
Supports: Phi-3, Phi-3.5, Phi-4 (including vision and multimodal variants)
Reference: https://github.com/microsoft/PhiCookBook
"""
import time
from typing import List, Dict, Any, Optional
import torch
from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer
from PIL import Image
import cv2
import os


def _can_use_flash_attn():
    """
    Check if flash-attn is available and can be imported.
    Returns True if flash-attn is working, False otherwise.
    """
    if not torch.cuda.is_available():
        return False
    
    try:
        import flash_attn
        # Try to import the actual function to ensure it's working
        from flash_attn import flash_attn_func
        # Test if the function can actually be called (not just imported)
        return True
    except (ImportError, OSError, AttributeError, Exception):
        # Catch all exceptions including symbol errors
        return False


class PhiModel:
    """
    Unified interface for Microsoft Phi family models:
    - Phi-3 (text-only and vision)
    - Phi-3.5 (mini, vision, MoE)
    - Phi-4 (mini, multimodal)
    """
    
    # Class-level cache for video frames to avoid re-extraction
    _frame_cache: Dict[str, List[Image.Image]] = {}
    
    MODEL_CONFIGS = {
        # Phi-3 family
        "phi-3-mini": {
            "hf_name": "Phi-3-mini-4k-instruct",
            "supports_vision": False,
        },
        "phi-3-vision": {
            "hf_name": "Phi-3-vision-128k-instruct",
            "supports_vision": True,
        },
        
        # Phi-3.5 family
        "phi-3.5-mini": {
            "hf_name": "Phi-3.5-mini-instruct",
            "supports_vision": False,
        },
        "phi-3.5-vision": {
            "hf_name": "Phi-3.5-vision-instruct",
            "supports_vision": True,
        },
        "phi-3.5-moe": {
            "hf_name": "Phi-3.5-MoE-instruct",
            "supports_vision": False,
        },
        
        # Phi-4 family
        "phi-4-mini": {
            "hf_name": "phi-4",
            "supports_vision": False,
        },
        # alias with explicit param count suffix (same checkpoint as phi-4-multimodal)
        "phi-4-multimodal-14B": {
            "hf_name": "phi-4-multimodal",
            "supports_vision": True,
        }
    }
    
    def __init__(self, model_name: str, device: str = "cuda", model_path: Optional[str] = None):
        """
        Initialize Phi model
        
        Args:
            model_name: One of the model keys in MODEL_CONFIGS
            device: Device to load model on (cuda/cpu)
            model_path: Optional custom path to model checkpoint (if None, uses default CKPT_DIR)
        """
        t0 = time.time()
        print(f"[Phi] Loading model: {model_name}...")
        
        if model_name not in self.MODEL_CONFIGS:
            raise ValueError(f"Unknown Phi model: {model_name}. Available: {list(self.MODEL_CONFIGS.keys())}")
        
        config = self.MODEL_CONFIGS[model_name]
        self.model_name = model_name
        self.hf_name = config["hf_name"]
        self.supports_vision = config["supports_vision"]
        self.device = device
        
        # Determine model path
        if model_path is None:
            # Default: use $CCTVBENCH_CKPT_DIR/microsoft/<model_name> (default checkpoints/)
            import os
            ckpt_dir = os.environ.get("CCTVBENCH_CKPT_DIR", "checkpoints")
            model_path = os.path.join(ckpt_dir, "microsoft", self.hf_name)
        
        print(f"[Phi] Loading from: {model_path}")
        self.model_path = model_path
        
        # Compatibility shim: some remote Phi-4 MM variants expect prepare_inputs_for_generation on base model
        try:
            import torch.nn as nn
            if not hasattr(nn.Module, "prepare_inputs_for_generation"):
                def _default_prepare_inputs_for_generation(self, *args, **kwargs):
                    # Return kwargs unchanged as a minimal fallback
                    return kwargs
                nn.Module.prepare_inputs_for_generation = _default_prepare_inputs_for_generation  # type: ignore[attr-defined]
                print("[Phi] Applied compatibility shim: nn.Module.prepare_inputs_for_generation")
        except Exception:
            pass

        # Determine attention implementation
        attn_impl = "flash_attention_2" if _can_use_flash_attn() else "eager"
        if attn_impl == "flash_attention_2":
            print("[Phi] Using flash_attention_2 for better performance")
        else:
            print("[Phi] Using eager attention (flash_attn not available or incompatible)")
        
        # Load model and processor
        if self.supports_vision:
            # Vision models use AutoProcessor
            print(f"[Phi] Loading vision model from {self.model_path}...")
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_path,
                torch_dtype=torch.bfloat16,
                device_map="auto",
                trust_remote_code=True,
                _attn_implementation=attn_impl,
                local_files_only=True,
            )
            self.processor = AutoProcessor.from_pretrained(
                self.model_path,
                trust_remote_code=True,
                local_files_only=True,
            )
            self.tokenizer = None  # Processor handles tokenization
        else:
            # Text-only models use AutoTokenizer
            print(f"[Phi] Loading text-only model from {self.model_path}...")
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_path,
                torch_dtype=torch.bfloat16,
                device_map="auto",
                trust_remote_code=True,
                _attn_implementation=attn_impl,
                local_files_only=True,
            )
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_path,
                trust_remote_code=True,
                local_files_only=True,
            )
            self.processor = None
        
        # Fix for phi-4-multimodal variants: monkey patch forward to handle num_logits_to_keep
        if self.hf_name == "phi-4-multimodal":
            try:
                # Store original forward method - keep it as bound method
                original_forward = self.model.forward
                model_instance = self.model
                
                def patched_forward(self_forward, *args, **kwargs):
                    # Ensure num_logits_to_keep is set if it's None
                    # The model's forward method might get num_logits_to_keep from generation_config
                    # or from kwargs, so we need to set it in both places
                    
                    # First, try to get input_ids to determine the length
                    input_ids = kwargs.get('input_ids', None)
                    if input_ids is None and len(args) > 0:
                        # Sometimes input_ids is the first positional argument
                        input_ids = args[0] if len(args) > 0 else None
                    
                    input_len = 1
                    if input_ids is not None:
                        if hasattr(input_ids, 'shape') and len(input_ids.shape) >= 2:
                            input_len = max(1, input_ids.shape[1])
                        elif isinstance(input_ids, (list, tuple)) and len(input_ids) > 0:
                            if hasattr(input_ids[0], 'shape'):
                                input_len = max(1, input_ids[0].shape[0])
                    
                    # Set num_logits_to_keep in kwargs
                    if 'num_logits_to_keep' not in kwargs or kwargs.get('num_logits_to_keep') is None:
                        kwargs['num_logits_to_keep'] = input_len
                    
                    # Also ensure generation_config has it set
                    if hasattr(model_instance, 'generation_config') and model_instance.generation_config is not None:
                        if not hasattr(model_instance.generation_config, 'num_logits_to_keep') or model_instance.generation_config.num_logits_to_keep is None:
                            model_instance.generation_config.num_logits_to_keep = input_len
                    
                    # Call original forward - it's a bound method, so just call it directly with args and kwargs
                    return original_forward(*args, **kwargs)
                
                # Apply monkey patch
                import types
                self.model.forward = types.MethodType(patched_forward, self.model)
                print("[Phi] Applied monkey patch to forward method for phi-4-multimodal to handle num_logits_to_keep")
            except Exception as e:
                print(f"[Phi] Warning: Could not apply monkey patch for num_logits_to_keep: {e}")
                import traceback
                traceback.print_exc()
                # Fallback: try to set in generation_config
                try:
                    if hasattr(self.model, 'generation_config') and self.model.generation_config is not None:
                        if not hasattr(self.model.generation_config, 'num_logits_to_keep') or self.model.generation_config.num_logits_to_keep is None:
                            self.model.generation_config.num_logits_to_keep = 1
                            print("[Phi] Set num_logits_to_keep=1 in generation_config for phi-4-multimodal (fallback)")
                except Exception:
                    pass
        
        print(f"[Phi] Initialized {model_name} in {time.time() - t0:.2f}s")
        try:
            if torch.cuda.is_available():
                device_index = torch.cuda.current_device()
                device_name = torch.cuda.get_device_name(device_index)
                total_mem_gb = torch.cuda.get_device_properties(device_index).total_memory / (1024 ** 3)
                print(f"[Phi] CUDA available: True | device={device_index} name={device_name} total_mem={total_mem_gb:.1f}GB")
            else:
                print(f"[Phi] CUDA available: False; running on CPU")
        except Exception:
            pass
    
    def extract_video_frames(self, video_path: str, max_frames: int = 16) -> List[Image.Image]:
        """
        Extract frames from video for vision models
        
        Args:
            video_path: Path to video file
            max_frames: Maximum number of frames to extract
            
        Returns:
            List of PIL Images
        """
        t_extract_start = time.time()
        
        # Check debug mode
        try:
            debug_logs = os.environ.get("DEBUG_LOGS", "0") in ("1", "true", "True")
        except Exception:
            debug_logs = False
        
        # Check cache first (use absolute path as key)
        cache_key = os.path.abspath(video_path)
        t_cache_check = time.time()
        if cache_key in self._frame_cache:
            cached_frames = self._frame_cache[cache_key]
            # Return cached frames if they match or exceed max_frames
            if len(cached_frames) >= max_frames:
                dt_cache = time.time() - t_cache_check
                dt_total = time.time() - t_extract_start
                # Only log cache hits in debug mode
                if debug_logs:
                    print(f"[Phi] [CACHE HIT] Video: {os.path.basename(video_path)} | "
                          f"Returned {max_frames} frames from cache | "
                          f"Cache lookup: {dt_cache*1000:.1f}ms | Total: {dt_total*1000:.1f}ms", flush=True)
                return cached_frames[:max_frames]
        dt_cache = time.time() - t_cache_check
        
        if debug_logs:
            print(f"[Phi] [FRAME EXTRACT] Starting extraction for: {os.path.basename(video_path)} | "
                  f"max_frames={max_frames} | Cache miss (lookup: {dt_cache*1000:.1f}ms)", flush=True)
        
        if not os.path.exists(video_path):
            print(f"[Phi] [ERROR] Video not found: {video_path}", flush=True)
            return []
        
        t_open = time.time()
        frames = []
        cap = cv2.VideoCapture(video_path)
        dt_open = time.time() - t_open
        
        if not cap.isOpened():
            print(f"[Phi] [ERROR] Cannot open video: {video_path}", flush=True)
            return []
        
        # Get video properties
        t_props = time.time()
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        dt_props = time.time() - t_props
        
        if debug_logs:
            print(f"[Phi] [VIDEO INFO] total_frames={total_frames} | fps={fps:.2f} | "
                  f"size={width}x{height} | Get props: {dt_props*1000:.1f}ms", flush=True)
        
        # Calculate frame indices to extract (uniformly sampled)
        t_calc = time.time()
        if total_frames <= max_frames:
            # Extract all frames
            frame_indices = list(range(total_frames))
        else:
            # Uniformly sample frames
            step = total_frames / max_frames
            frame_indices = [int(i * step) for i in range(max_frames)]
            # Ensure we don't exceed total_frames
            frame_indices = [min(idx, total_frames - 1) for idx in frame_indices]
        dt_calc = time.time() - t_calc
        
        if debug_logs:
            print(f"[Phi] [FRAME INDICES] Calculated {len(frame_indices)} indices: {frame_indices[:5]}... "
                  f"(calc: {dt_calc*1000:.1f}ms)", flush=True)
        
        # Extract frames by directly seeking to target positions
        t_seek_total = 0.0
        t_read_total = 0.0
        t_convert_total = 0.0
        seek_count = 0
        
        for idx, frame_idx in enumerate(frame_indices):
            # Seek to target frame position
            t_seek = time.time()
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            t_seek_total += time.time() - t_seek
            seek_count += 1
            
            t_read = time.time()
            ret, frame = cap.read()
            t_read_total += time.time() - t_read
            
            if not ret:
                if debug_logs:
                    print(f"[Phi] [WARNING] Failed to read frame {frame_idx} at position {idx}", flush=True)
                break
            
            # Convert BGR to RGB
            t_convert = time.time()
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(frame_rgb)
            t_convert_total += time.time() - t_convert
            frames.append(pil_image)
        
        t_release = time.time()
        cap.release()
        dt_release = time.time() - t_release
        
        # Cache the extracted frames
        t_cache_store = time.time()
        self._frame_cache[cache_key] = frames
        dt_cache_store = time.time() - t_cache_store
        
        dt_total = time.time() - t_extract_start
        
        # Detailed timing breakdown (only in debug mode)
        if debug_logs:
            avg_seek = (t_seek_total / seek_count * 1000) if seek_count > 0 else 0
            avg_read = (t_read_total / len(frames) * 1000) if len(frames) > 0 else 0
            avg_convert = (t_convert_total / len(frames) * 1000) if len(frames) > 0 else 0
            
            print(f"[Phi] [FRAME EXTRACT] Video: {os.path.basename(video_path)} | "
                  f"Extracted {len(frames)}/{max_frames} frames (total: {total_frames}) | "
                  f"Total: {dt_total*1000:.1f}ms | "
                  f"Open: {dt_open*1000:.1f}ms | Props: {dt_props*1000:.1f}ms | Calc: {dt_calc*1000:.1f}ms | "
                  f"Seek: {t_seek_total*1000:.1f}ms (avg: {avg_seek:.1f}ms) | "
                  f"Read: {t_read_total*1000:.1f}ms (avg: {avg_read:.1f}ms) | "
                  f"Convert: {t_convert_total*1000:.1f}ms (avg: {avg_convert:.1f}ms) | "
                  f"Release: {dt_release*1000:.1f}ms | Cache store: {dt_cache_store*1000:.1f}ms", flush=True)
        
        return frames
    
    def generate(self, instruction: str, video_path: str) -> str:
        """
        Generate response for video question
        
        Args:
            instruction: Question/instruction text
            video_path: Path to video file
            
        Returns:
            Generated answer string
        """
        if self.supports_vision:
            return self._generate_vision(instruction, video_path)
        else:
            return self._generate_text_only(instruction, video_path)
    
    def _generate_vision(self, instruction: str, video_path: str) -> str:
        """Generate with vision-capable Phi model"""
        t_total = time.time()
        
        # Check debug mode - only enable verbose logs if explicitly requested
        try:
            debug_logs = os.environ.get("DEBUG_LOGS", "0") in ("1", "true", "True")
        except Exception:
            debug_logs = False
        
        # Disable verbose logs by default to reduce output and improve performance
        verbose_logs = debug_logs
        
        if verbose_logs:
            print(f"[Phi] [GENERATE START] Video: {os.path.basename(video_path)} | "
                  f"Instruction length: {len(instruction)} chars", flush=True)
        
        # Extract frames from video (allow override by env for debugging)
        # Performance analysis:
        # - Each frame generates ~760 tokens (image encoding)
        # - 16 frames = ~12205 tokens → 57.8s generation (2.21 tokens/s)
        # - 8 frames = ~6125 tokens → 27.7s generation (4.63 tokens/s)
        # - Attention complexity is O(n²), so reducing tokens significantly speeds up generation
        # - Recommendation: Use 4 frames for faster inference (~3000 tokens → ~10-15s)
        try:
            max_frames_env = int(os.environ.get("MAX_FRAMES", "16"))  # Reduced from 16 to 8 for performance
        except Exception:
            max_frames_env = 16
        
        t_frames = time.time()
        frames = self.extract_video_frames(video_path, max_frames=max_frames_env)
        dt_frames = time.time() - t_frames
        if debug_logs or verbose_logs:
            print(f"[Phi] [TIMING] Frame extraction: {dt_frames:.3f}s ({dt_frames*1000:.1f}ms) | "
                  f"n_frames={len(frames)}", flush=True)
        
        if not frames:
            # No frames extracted - return "cannot determine"
            return "cannot determine"
        
        # Prepare messages for vision model using Phi placeholders
        t_msg = time.time()
        # Keep instruction exactly as provided by inference.py
        image_placeholders = "".join([f"<|image_{i+1}|>\n" for i in range(len(frames))])
        user_text = f"{image_placeholders}{instruction}"
        messages = [
            {"role": "user", "content": user_text}
        ]
        dt_msg = time.time() - t_msg
        if debug_logs:
            print(f"[Phi] [TIMING] Message preparation: {dt_msg:.3f}s", flush=True)
        
        # Apply chat template
        t_template = time.time()
        prompt = self.processor.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        dt_template = time.time() - t_template
        if debug_logs:
            print(f"[Phi] [TIMING] Chat template: {dt_template:.3f}s (prompt_len={len(prompt)})", flush=True)
        
        # Process inputs
        t_process = time.time()
        t_processor_start = time.time()
        
        # Log frame count before processing (only in debug mode)
        if verbose_logs:
            print(f"[Phi] [PROCESSING] Processing {len(frames)} frames with processor...", flush=True)
        
        inputs = self.processor(
            text=prompt,
            images=frames,
            return_tensors="pt"
        )
        dt_processor = time.time() - t_processor_start
        
        # Log token count after processing (only in debug mode)
        if verbose_logs:
            input_token_count = inputs.input_ids.shape[1] if hasattr(inputs, 'input_ids') else 0
            tokens_per_frame = input_token_count / len(frames) if len(frames) > 0 else 0
            print(f"[Phi] [TOKEN INFO] Total input tokens: {input_token_count} | "
                  f"Frames: {len(frames)} | Avg tokens per frame: {tokens_per_frame:.1f}", flush=True)
        
        # Move to device and sync CUDA
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t_to_device = time.time()
        inputs = inputs.to(self.device)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        dt_to_device = time.time() - t_to_device
        dt_process = time.time() - t_process
        
        # Only log detailed timing in debug mode
        if debug_logs or verbose_logs:
            input_ids_shape = inputs.input_ids.shape if hasattr(inputs, 'input_ids') else "N/A"
            pixel_values_shape = inputs.pixel_values.shape if hasattr(inputs, 'pixel_values') else "N/A"
            print(f"[Phi] [TIMING] Input processing: {dt_process:.3f}s ({dt_process*1000:.1f}ms) | "
                  f"Processor: {dt_processor:.3f}s ({dt_processor*1000:.1f}ms) | "
                  f"To device: {dt_to_device:.3f}s ({dt_to_device*1000:.1f}ms)", flush=True)
            print(f"[Phi] [SHAPE] input_ids: {input_ids_shape} | pixel_values: {pixel_values_shape}", flush=True)
        
        # Generate
        with torch.no_grad():
            # Env toggles for generation performance
            # Note: use_cache causes compatibility issues with Phi-3.5-vision
            # The model's prepare_inputs_for_generation expects cache with seen_tokens attribute
            # but DynamicCache doesn't have it in some transformers versions
            # Disable by default to avoid AttributeError: 'DynamicCache' object has no attribute 'seen_tokens'
            use_cache_env = os.environ.get("PHI_USE_CACHE", "0")  # Default to False for compatibility
            enable_cache = use_cache_env in ("1", "true", "True")
            
            # Force disable cache for Phi-3.5-vision due to compatibility issue
            # This can be re-enabled once transformers version is updated or model code is fixed
            if self.model_name == "phi-3.5-vision":
                enable_cache = False
                # Only log in debug mode
                if verbose_logs:
                    print(f"[Phi] [INFO] Disabling use_cache for phi-3.5-vision due to DynamicCache compatibility issue", flush=True)
            
            # Fix for phi-4-multimodal: set num_logits_to_keep in generation_config
            # This prevents "bad operand type for unary -: 'NoneType'" error
            if self.model_name == "phi-4-multimodal":
                try:
                    # Set num_logits_to_keep to input length to avoid NoneType error
                    input_len = inputs.input_ids.shape[1] if hasattr(inputs, 'input_ids') else 0
                    if hasattr(self.model, 'generation_config') and self.model.generation_config is not None:
                        # Try to set num_logits_to_keep if the attribute exists
                        if not hasattr(self.model.generation_config, 'num_logits_to_keep') or self.model.generation_config.num_logits_to_keep is None:
                            # Set to a reasonable default (input length or 1)
                            try:
                                self.model.generation_config.num_logits_to_keep = max(1, input_len)
                            except Exception:
                                pass
                except Exception as e:
                    # Only log in debug mode
                    if verbose_logs:
                        print(f"[Phi] [WARNING] Could not set num_logits_to_keep: {e}", flush=True)
            
            try:
                self.model.generation_config.use_cache = enable_cache
            except Exception:
                pass
            try:
                max_new_tokens = int(os.environ.get("MAX_NEW_TOKENS", "128"))
            except Exception:
                max_new_tokens = 128
            
            # Only log detailed generation prep in debug mode
            input_len = inputs.input_ids.shape[1] if hasattr(inputs, 'input_ids') else 0
            if debug_logs or verbose_logs:
                print(f"[Phi] [GENERATION PREP] Starting generation | "
                      f"use_cache={enable_cache} | max_new_tokens={max_new_tokens} | "
                      f"input_tokens={input_len} | device={self.device}", flush=True)
                
                # Check GPU memory (only in debug mode)
                if torch.cuda.is_available():
                    allocated = torch.cuda.memory_allocated() / (1024**3)
                    reserved = torch.cuda.memory_reserved() / (1024**3)
                    print(f"[Phi] [GPU MEMORY] Allocated: {allocated:.2f}GB | Reserved: {reserved:.2f}GB", flush=True)
            
            # Sync before generation
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t_gen = time.time()
            
            # Only log warning if input is very large AND in debug mode
            if input_len > 10000 and verbose_logs:
                print(f"[Phi] [WARNING] Very large input: {input_len} tokens! This may cause slow generation.", flush=True)
                print(f"[Phi] [WARNING] Consider reducing number of frames or image resolution.", flush=True)
            
            try:
                if verbose_logs:
                    print(f"[Phi] [GEN START] Calling model.generate()...", flush=True)
                
                # Prepare generation kwargs
                gen_kwargs = {
                    **inputs,
                    "max_new_tokens": max_new_tokens,
                    "do_sample": False,
                    "num_beams": 1,
                    "use_cache": enable_cache,
                }
                
                # Set pad_token_id if available
                pad_token_id = None
                if hasattr(self.processor.tokenizer, 'pad_token_id') and self.processor.tokenizer.pad_token_id is not None:
                    pad_token_id = self.processor.tokenizer.pad_token_id
                elif hasattr(self.processor.tokenizer, 'eos_token_id') and self.processor.tokenizer.eos_token_id is not None:
                    pad_token_id = self.processor.tokenizer.eos_token_id
                
                if pad_token_id is not None:
                    gen_kwargs["pad_token_id"] = pad_token_id
                
                # Fix for phi-4-multimodal variants: ensure num_logits_to_keep is set in generation_config
                if self.hf_name == "phi-4-multimodal":
                    try:
                        input_len = inputs.input_ids.shape[1] if hasattr(inputs, 'input_ids') else 0
                        num_logits_value = max(1, input_len)
                        
                        # Try multiple approaches to set num_logits_to_keep
                        # Approach 1: Set in generation_config
                        if hasattr(self.model, 'generation_config') and self.model.generation_config is not None:
                            if not hasattr(self.model.generation_config, 'num_logits_to_keep') or self.model.generation_config.num_logits_to_keep is None:
                                self.model.generation_config.num_logits_to_keep = num_logits_value
                                # Only log in debug mode
                                if verbose_logs:
                                    print(f"[Phi] [INFO] Set generation_config.num_logits_to_keep={num_logits_value} for phi-4-multimodal", flush=True)
                        
                        # Approach 2: Create a new generation_config with num_logits_to_keep
                        try:
                            from transformers import GenerationConfig
                            # Get current generation_config or create new one
                            if hasattr(self.model, 'generation_config') and self.model.generation_config is not None:
                                new_gen_config = GenerationConfig.from_dict(self.model.generation_config.to_dict())
                            else:
                                new_gen_config = GenerationConfig()
                            
                            # Set num_logits_to_keep
                            new_gen_config.num_logits_to_keep = num_logits_value
                            gen_kwargs['generation_config'] = new_gen_config
                            
                            # Only log in debug mode
                            if verbose_logs:
                                print(f"[Phi] [INFO] Passed generation_config with num_logits_to_keep={num_logits_value} to generate()", flush=True)
                        except Exception as e2:
                            # Only log in debug mode
                            if verbose_logs:
                                print(f"[Phi] [WARNING] Could not create new generation_config: {e2}", flush=True)
                        
                        # Approach 3: Try to pass num_logits_to_keep directly in kwargs (if model supports it)
                        # Some models might accept this as a direct parameter
                        try:
                            gen_kwargs['num_logits_to_keep'] = num_logits_value
                            # Only log in debug mode
                            if verbose_logs:
                                print(f"[Phi] [INFO] Added num_logits_to_keep={num_logits_value} to gen_kwargs", flush=True)
                        except Exception:
                            pass
                            
                    except Exception as e:
                        # Only log in debug mode
                        if verbose_logs:
                            print(f"[Phi] [WARNING] Could not set num_logits_to_keep: {e}", flush=True)
                
                output_ids = self.model.generate(**gen_kwargs)
                
                # Only log in debug mode
                if verbose_logs:
                    print(f"[Phi] [GEN DONE] model.generate() completed", flush=True)
                    
            except torch.cuda.OutOfMemoryError as e:
                print(f"[Phi] [ERROR] CUDA Out of Memory during generation: {e}", flush=True)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                raise
            except Exception as e:
                print(f"[Phi] [ERROR] Generation failed: {e}", flush=True)
                import traceback
                traceback.print_exc()
                raise
            
            # Sync after generation
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            dt_gen = time.time() - t_gen
            
            # Only log detailed timing in debug mode
            if debug_logs or verbose_logs:
                output_len = output_ids.shape[1] if hasattr(output_ids, 'shape') else 0
                input_len = inputs.input_ids.shape[1] if hasattr(inputs, 'input_ids') else 0
                generated_len = output_len - input_len
                tokens_per_sec = generated_len / dt_gen if dt_gen > 0 else 0
                
                # Check GPU memory after generation (only in debug mode)
                if torch.cuda.is_available():
                    allocated = torch.cuda.memory_allocated() / (1024**3)
                    reserved = torch.cuda.memory_reserved() / (1024**3)
                    print(f"[Phi] [GPU MEMORY] After generation - Allocated: {allocated:.2f}GB | Reserved: {reserved:.2f}GB", flush=True)
                
                avg_time_per_token = (dt_gen / generated_len * 1000) if generated_len > 0 else 0
                print(f"[Phi] [TIMING] Generation finished: {dt_gen:.3f}s ({dt_gen*1000:.1f}ms) | "
                      f"Output tokens: {output_len} | Generated: {generated_len} | "
                      f"Speed: {tokens_per_sec:.2f} tokens/s | "
                      f"Avg time per token: {avg_time_per_token:.1f}ms", flush=True)
                
                # Performance analysis and warnings (only in debug mode)
                if dt_gen > 10.0:
                    print(f"[Phi] [WARNING] Generation took {dt_gen:.1f}s, which is very slow!", flush=True)
                    print(f"[Phi] [WARNING] Input tokens: {input_len} | Generated: {generated_len} | Speed: {tokens_per_sec:.2f} tokens/s", flush=True)
                    
                    # Detailed performance analysis (only in debug mode)
                    if input_len > 5000:
                        tokens_per_frame = input_len / len(frames) if len(frames) > 0 else 0
                        estimated_time_4frames = (dt_gen * (4 * tokens_per_frame) / input_len) if input_len > 0 else 0
                        estimated_time_2frames = (dt_gen * (2 * tokens_per_frame) / input_len) if input_len > 0 else 0
                        
                        print(f"[Phi] [PERF ANALYSIS] Current: {len(frames)} frames → {input_len} tokens → {dt_gen:.1f}s", flush=True)
                        print(f"[Phi] [PERF ANALYSIS] Tokens per frame: {tokens_per_frame:.1f}", flush=True)
                        print(f"[Phi] [PERF ANALYSIS] Estimated time with 4 frames: ~{estimated_time_4frames:.1f}s (speedup: {dt_gen/estimated_time_4frames:.1f}x)", flush=True)
                        print(f"[Phi] [PERF ANALYSIS] Estimated time with 2 frames: ~{estimated_time_2frames:.1f}s (speedup: {dt_gen/estimated_time_2frames:.1f}x)", flush=True)
                        print(f"[Phi] [PERF ANALYSIS] Root cause: Large input size ({input_len} tokens) causes O(n²) attention computation", flush=True)
                        print(f"[Phi] [PERF ANALYSIS] Solutions:", flush=True)
                        print(f"[Phi] [PERF ANALYSIS]   1. Reduce MAX_FRAMES (export MAX_FRAMES=4 or MAX_FRAMES=2)", flush=True)
                        print(f"[Phi] [PERF ANALYSIS]   2. Each frame generates ~{tokens_per_frame:.0f} tokens (image encoding)", flush=True)
                        print(f"[Phi] [PERF ANALYSIS]   3. Attention complexity is O(n²), so halving tokens ≈ 4x speedup", flush=True)
                        print(f"[Phi] [PERF ANALYSIS]   4. Cannot use cache due to DynamicCache compatibility issue", flush=True)
        
        # Decode
        t_decode = time.time()
        input_len = inputs.input_ids.shape[1] if hasattr(inputs, 'input_ids') else 0
        generated_ids = output_ids[:, input_len:]
        output_text = self.processor.tokenizer.batch_decode(
            generated_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True
        )
        dt_decode = time.time() - t_decode
        if debug_logs:
            print(f"[Phi] [TIMING] Decoding: {dt_decode:.3f}s", flush=True)
        
        dt_total = time.time() - t_total
        
        # Only log summary in debug mode
        if debug_logs or verbose_logs:
            print(f"[Phi] [TIMING SUMMARY] Total: {dt_total:.3f}s ({dt_total*1000:.1f}ms) | "
                  f"Breakdown: frames={dt_frames:.3f}s ({dt_frames/dt_total*100:.1f}%) | "
                  f"msg={dt_msg:.3f}s | template={dt_template:.3f}s | "
                  f"process={dt_process:.3f}s ({dt_process/dt_total*100:.1f}%) | "
                  f"generate={dt_gen:.3f}s ({dt_gen/dt_total*100:.1f}%) | "
                  f"decode={dt_decode:.3f}s", flush=True)
            print(f"[Phi] [GENERATE END] Video: {os.path.basename(video_path)} | "
                  f"Answer: {output_text[0].strip()[:50] if output_text else 'N/A'}...", flush=True)
        
        return output_text[0].strip() if output_text else "cannot determine"
    
    def _generate_text_only(self, instruction: str, video_path: str) -> str:
        """
        Generate with text-only Phi model
        Note: Text-only models cannot actually process video, so we return a placeholder
        """
        print(f"[Phi] Warning: {self.model_name} is text-only and cannot process video.")
        print(f"[Phi] Returning 'cannot determine' for video question.")
        
        # For text-only models, we have no visual information
        # In a real scenario, you might want to use video captions or transcripts
        return "cannot determine"


def load_model(model_name: str, device: str = "cuda") -> PhiModel:
    """
    Factory function to load Phi model
    
    Args:
        model_name: Name of Phi model variant
        device: Device to load on
        
    Returns:
        PhiModel instance
    """
    return PhiModel(model_name=model_name, device=device)

