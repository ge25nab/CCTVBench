"""API model backends (OpenAI and Gemini) for CCTVBench.

All questions of one video are sent in a single request, numbered "Q1:", "Q2:",
...; the answers are parsed back from the reply. API keys are read from the
environment only (OPENAI_API_KEY, GEMINI_API_KEY). Heavy libraries (decord,
PIL, openai, google-generativeai) are imported inside the functions.
"""
from __future__ import annotations

import os
import re
import time
import io
import base64

# Batch prompts (one instruction per API type, followed by the numbered questions).
OPENAI_BATCH_INSTRUCTION = '''You are given a traffic video and multiple questions. Answer each question based only on the video with exactly one word: Yes, No. Please answer each question on a separate line in the format: "Q1: [answer]", "Q2: [answer]", etc.'''
GEMINI_BATCH_INSTRUCTION = '''You are given a traffic video and multiple questions. Answer each question based only on the video with exactly one word: Yes or No. Please answer each question on a separate line in the format: "Q1: [answer]", "Q2: [answer]", etc.'''


def format_questions(questions):
    return "\n".join([f"Q{i+1}: {q}" for i, q in enumerate(questions)])


def encode_image_to_base64(image_bytes):
    """Encode image bytes to base64 string."""
    return base64.b64encode(image_bytes).decode()


def image_to_bytes(image: Image.Image, format_="PNG"):
    """Convert PIL Image to bytes."""
    image_bytes = io.BytesIO()
    image.save(image_bytes, format=format_)
    return image_bytes.getvalue()


def resize_image(image: Image.Image, max_size: int = 640, min_size: int = 28):
    """Resize image while maintaining aspect ratio."""
    from PIL import Image
    width, height = image.size
    if width < min_size or height < min_size:
        scale = min_size / min(width, height)
        new_width = int(width * scale)
        new_height = int(height * scale)
        image = image.resize((new_width, new_height), Image.Resampling.LANCZOS)
    elif max_size > 0 and (width > max_size or height > max_size):
        scale = max_size / max(width, height)
        new_width = int(width * scale)
        new_height = int(height * scale)
        image = image.resize((new_width, new_height), Image.Resampling.LANCZOS)
    return image


def load_video_frames(video_file, max_img_size=448, max_num_frames=128, target_fps=1.0):
    """Load and sample frames from video."""
    from decord import VideoReader
    from PIL import Image
    vr = VideoReader(video_file)
    orig_num_frms = len(vr)
    fps = vr.get_avg_fps()

    # Sample frames at target_fps
    total_duration = orig_num_frms / fps
    required_frames = int(total_duration * target_fps)
    step_size = fps / target_fps
    frame_indices = [int(i * step_size) for i in range(required_frames)]

    # If number of frames > max_num_frames, uniformly sample max_num_frames
    # Sample at interval boundaries (including first and last frames)
    if len(frame_indices) > max_num_frames:
        if max_num_frames == 1:
            frame_indices = [0]
        else:
            # Divide video into (max_num_frames - 1) intervals and sample at boundaries
            # This ensures we get first frame (0s) and last frame (end)
            step = (orig_num_frms - 1) / (max_num_frames - 1)
            frame_indices = [int(i * step) for i in range(max_num_frames)]
            # Ensure last frame is exactly the last frame
            frame_indices[-1] = orig_num_frms - 1

    frames_data = vr.get_batch(frame_indices).asnumpy()

    imgs = []
    for idx in range(len(frame_indices)):
        img = resize_image(Image.fromarray(frames_data[idx]).convert("RGB"), max_img_size)
        imgs.append(img)

    return imgs


def test_chat_completion_openai(model_name, contents, questions, max_tokens=2048, temperature=0.0, log_file=None, images_dir=None, video_id=None):
    """Call OpenAI API for video understanding with multiple questions."""
    from openai import OpenAI
    client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
    
    instruction = OPENAI_BATCH_INSTRUCTION
    
    # Format all questions
    questions_text = format_questions(questions)
    
    # Prepend instruction and questions to contents
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": instruction},
                *contents,
                {"type": "text", "text": f"\nQuestions:\n{questions_text}"}
            ]
        }
    ]
    
    # Log request
    if log_file:
        log_file.write(f"\n{'='*80}\n")
        log_file.write(f"[REQUEST] OpenAI API Call - {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        log_file.write(f"Model: {model_name}\n")
        log_file.write(f"Max Tokens: {max_tokens}, Temperature: {temperature}\n")
        log_file.write(f"Number of Questions: {len(questions)}\n")
        
        # Extract image contents
        image_contents = [c for c in contents if c.get('type') == 'image_url']
        log_file.write(f"Number of Video Frames: {len(image_contents)}\n")
        
        # Log image information and save images
        log_file.write(f"\nImage Information:\n")
        for idx, img_content in enumerate(image_contents):
            if 'image_url' in img_content and 'url' in img_content['image_url']:
                url = img_content['image_url']['url']
                if url.startswith('data:image'):
                    # Extract base64 data
                    if 'base64,' in url:
                        base64_data = url.split('base64,', 1)[1]
                        base64_size = len(base64_data)
                        
                        # Save image as JPEG file
                        if images_dir and video_id:
                            try:
                                import base64 as b64
                                img_bytes = b64.b64decode(base64_data)
                                img_filename = f"{video_id}_frame_{idx+1:03d}.jpg"
                                img_path = os.path.join(images_dir, img_filename)
                                with open(img_path, 'wb') as img_file:
                                    img_file.write(img_bytes)
                                log_file.write(f"  Frame {idx+1}:\n")
                                log_file.write(f"    Saved to: {img_path}\n")
                                log_file.write(f"    Base64 size: {base64_size} characters\n")
                            except Exception as e:
                                log_file.write(f"  Frame {idx+1}: Error saving image: {e}\n")
                        else:
                            # Log brief info only (no full base64 data)
                            preview_start = base64_data[:50] if len(base64_data) > 50 else base64_data
                            log_file.write(f"  Frame {idx+1}:\n")
                            log_file.write(f"    Base64 size: {base64_size} characters\n")
                            log_file.write(f"    Base64 preview (first 50 chars): {preview_start}...\n")
                    else:
                        log_file.write(f"  Frame {idx+1}: URL format: {url[:100]}...\n")
                else:
                    log_file.write(f"  Frame {idx+1}: URL: {url}\n")
        
        log_file.write(f"\nInstruction:\n{instruction}\n")
        log_file.write(f"\nQuestions:\n{questions_text}\n")
        log_file.write(f"\nFull Request (text content only):\n")
        for item in messages[0]['content']:
            if item.get('type') == 'text':
                log_file.write(f"  {item['text']}\n")
        
        # Log message structure summary
        log_file.write(f"\nMessage Structure Summary:\n")
        log_file.write(f"  Total content items: {len(messages[0]['content'])}\n")
        text_items = [item for item in messages[0]['content'] if item.get('type') == 'text']
        image_items = [item for item in messages[0]['content'] if item.get('type') == 'image_url']
        log_file.write(f"  Text items: {len(text_items)}\n")
        log_file.write(f"  Image items: {len(image_items)}\n")
        log_file.flush()
    
    try:
        # Determine which parameter to use based on model name
        # Newer models (o1, gpt-5, etc.) use max_completion_tokens
        # Older models (gpt-4, gpt-3.5, etc.) use max_tokens
        create_params = {
            "model": model_name,
            "messages": messages,
        }
        
        # Check if model requires max_completion_tokens
        if any(model_pattern in model_name.lower() for model_pattern in ["o1", "gpt-5", "gpt-4o-2024"]):
            create_params["max_completion_tokens"] = max_tokens
            # Some newer models (like gpt-5-nano) don't support custom temperature, only default (1)
            # Only set temperature if it's not 0.0 for these models
            if "gpt-5" in model_name.lower() and temperature == 0.0:
                # Don't set temperature for gpt-5 models when it's 0.0
                pass
            else:
                create_params["temperature"] = temperature
        else:
            create_params["max_tokens"] = max_tokens
            create_params["temperature"] = temperature
        
        response = client.chat.completions.create(**create_params)
        answer = response.choices[0].message.content if response.choices else ""
        token_count = response.usage.total_tokens if hasattr(response, 'usage') and response.usage else 0
        
        # Log response
        if log_file:
            log_file.write(f"\n[RESPONSE] OpenAI API Response\n")
            log_file.write(f"Token Count: {token_count}\n")
            log_file.write(f"Response Text:\n{answer if answer else '(empty response)'}\n")
            if not answer:
                log_file.write(f"WARNING: Empty response from API!\n")
                log_file.write(f"Response object: {response}\n")
                if hasattr(response, 'choices') and response.choices:
                    log_file.write(f"Choices: {response.choices}\n")
            log_file.write(f"{'='*80}\n")
            log_file.flush()
        
        return answer or "", token_count
    except Exception as e:
        error_msg = f"Error calling OpenAI API: {e}"
        print(error_msg)
        if log_file:
            log_file.write(f"\n[ERROR] {error_msg}\n")
            log_file.write(f"{'='*80}\n")
            log_file.flush()
        return "", 0


def test_chat_completion_gemini(
    model_name,
    questions,
    video_path,
    max_new_tokens=2048,
    temperature=0.0,
    thinking_budget=8192,
    max_img_size=448,
    max_num_frames=128,
    target_fps=1.0,
    log_file=None,
    images_dir=None,
    video_id=None,
):
    """Call Gemini API for video understanding with multiple questions."""
    import google.generativeai as genai
    from PIL import Image
    genai.configure(api_key=os.environ.get("GEMINI_API_KEY"))
    
    instruction = GEMINI_BATCH_INSTRUCTION
    
    # Load video frames and send as images (fallback to frame-based input)
    # Use provided max_img_size, max_num_frames and target_fps so CLI args take effect.
    frames = load_video_frames(
        video_path,
        max_img_size=max_img_size,
        max_num_frames=max_num_frames,
        target_fps=target_fps,
    )
    
    # Format all questions
    questions_text = format_questions(questions)
    
    # Combine instruction and questions
    prompt = f"{instruction}\n\nQuestions:\n{questions_text}"
    
    # Log request
    if log_file:
        log_file.write(f"\n{'='*80}\n")
        log_file.write(f"[REQUEST] Gemini API Call - {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        log_file.write(f"Model: {model_name}\n")
        log_file.write(f"Video Path: {video_path}\n")
        log_file.write(f"Max Tokens: {max_new_tokens}, Temperature: {temperature}, Thinking Budget: {thinking_budget}\n")
        log_file.write(f"Number of Questions: {len(questions)}\n")
        log_file.write(f"Number of Video Frames: {len(frames)}\n")
        
        # Log image information and save images (PIL Images for Gemini)
        log_file.write(f"\nImage Information:\n")
        for idx, frame in enumerate(frames):
            if isinstance(frame, Image.Image):
                width, height = frame.size
                mode = frame.mode
                try:
                    if images_dir and video_id:
                        img_filename = f"{video_id}_frame_{idx+1:03d}.jpg"
                        img_path = os.path.join(images_dir, img_filename)
                        frame_rgb = frame.convert('RGB') if frame.mode != 'RGB' else frame
                        frame_rgb.save(img_path, 'JPEG', quality=95)
                        log_file.write(f"  Frame {idx+1}:\n")
                        log_file.write(f"    Saved to: {img_path}\n")
                        log_file.write(f"    Size: {width}x{height}, Mode: {mode}\n")
                    else:
                        img_bytes = image_to_bytes(frame)
                        img_size = len(img_bytes)
                        log_file.write(f"  Frame {idx+1}:\n")
                        log_file.write(f"    Size: {width}x{height}, Mode: {mode}\n")
                        log_file.write(f"    Image bytes size: {img_size} bytes\n")
                except Exception as e:
                    log_file.write(f"  Frame {idx+1}: Size: {width}x{height}, Mode: {mode}, Error: {e}\n")
            else:
                log_file.write(f"  Frame {idx+1}: Type: {type(frame)}, Value: {str(frame)[:100]}...\n")
        
        log_file.write(f"\nPrompt:\n{prompt}\n")
        log_file.flush()
    
    try:
        model = genai.GenerativeModel(model_name)
        
        # For models that support thinking budget
        generation_config = {
            "max_output_tokens": max_new_tokens,
            "temperature": temperature,
        }
        
        max_retries = int(os.environ.get("GEMINI_RATE_LIMIT_RETRIES", "5"))
        for attempt in range(max_retries):
            try:
                response = model.generate_content(
                    [prompt] + frames,
                    generation_config=generation_config
                )
                break
            except Exception as e:
                msg = str(e)
                is_rate = "429" in msg or "quota" in msg.lower() or "rate limit" in msg.lower()
                if not is_rate or attempt == max_retries - 1:
                    raise
                # compute backoff
                delay = 40 + attempt * 10
                retry_delay = getattr(e, "retry_delay", None)
                if retry_delay:
                    try:
                        delay = max(delay, int(getattr(retry_delay, "seconds", 0)) + 1)
                    except Exception:
                        pass
                if log_file:
                    log_file.write(f"[RETRY] Gemini rate limit hit, sleep {delay}s (attempt {attempt+1}/{max_retries})\n")
                    log_file.flush()
                time.sleep(delay)
        
        answer = response.text if hasattr(response, 'text') else str(response)
        # Gemini doesn't always provide token count in the same way
        token_count = 0
        if hasattr(response, 'usage_metadata'):
            token_count = getattr(response.usage_metadata, 'total_token_count', 0)
        
        # Log response
        if log_file:
            log_file.write(f"\n[RESPONSE] Gemini API Response\n")
            log_file.write(f"Token Count: {token_count}\n")
            log_file.write(f"Response Text:\n{answer}\n")
            log_file.write(f"{'='*80}\n")
            log_file.flush()
        
        return answer, token_count
    except Exception as e:
        error_msg = f"Error calling Gemini API: {e}"
        print(error_msg)
        if log_file:
            log_file.write(f"\n[ERROR] {error_msg}\n")
            log_file.write(f"{'='*80}\n")
            log_file.flush()
        return "", 0


def inference_batch(model_name, video_path, questions, api_type, max_num_frames=128, target_fps=1.0, 
                     resolution=448, max_tokens=2048, temperature=0.0, thinking_budget=8192, log_file=None, images_dir=None, video_id=None):
    """Run inference using API model for multiple questions on the same video."""
    if api_type == "openai":
        # Get video frames (without question)
        frames = load_video_frames(video_path, resolution, max_num_frames, target_fps)
        contents = []
        for frame in frames:
            frame_bytes = image_to_bytes(frame)
            frame_base64 = encode_image_to_base64(frame_bytes)
            contents.append({
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/jpeg;base64,{frame_base64}",
                    "detail": "high",
                },
            })
        response, token_count = test_chat_completion_openai(
            model_name, contents, questions, max_tokens, temperature, log_file, images_dir, video_id
        )
    elif api_type == "gemini":
        response, token_count = test_chat_completion_gemini(
            model_name,
            questions,
            video_path,
            max_tokens,
            temperature,
            thinking_budget,
            resolution,
            max_num_frames,
            target_fps,
            log_file,
            images_dir,
            video_id,
        )
    else:
        raise ValueError(f"Unknown API type: {api_type}")
    
    return response, token_count


def parse_batch_answers(response_text, num_questions):
    """Parse batch response into individual answers."""
    import re
    answers = []
    response_text = response_text.strip()
    lines = response_text.split('\n')
    
    # Try to extract answers from formatted response (Q1: Yes, Q2: No, etc.)
    for i in range(num_questions):
        answer = ""
        # Look for Q{i+1}: pattern (case insensitive)
        pattern = re.compile(rf'Q{i+1}\s*[:\uff1a]\s*', re.IGNORECASE)
        for line in lines:
            match = pattern.search(line)
            if match:
                # Extract answer after colon
                answer_text = line[match.end():].strip()
                # Extract first word that matches Yes/No
                for word in ["Yes", "No"]:
                    if word.lower() in answer_text.lower():
                        # Find the exact match
                        words = answer_text.split()
                        for w in words:
                            if w.lower() == word.lower():
                                answer = word
                                break
                        if answer:
                            break
                if answer:
                    break
        
        # If not found in formatted way, try to extract from line by line
        if not answer and i < len(lines):
            line = lines[i].strip()
            # Try to extract Yes/No from the line (exact match preferred)
            for word in ["Yes", "No"]:
                # Look for exact word match (case insensitive)
                pattern_word = re.compile(rf'\b{word}\b', re.IGNORECASE)
                if pattern_word.search(line):
                    answer = word
                    break
        
        # If still not found, try to find any Yes/No in the entire response
        if not answer:
            for word in ["Yes", "No"]:
                pattern_word = re.compile(rf'\b{word}\b', re.IGNORECASE)
                matches = list(pattern_word.finditer(response_text))
                if i < len(matches):
                    answer = word
                    break
        
        # Default to empty if still not found
        if not answer:
            answer = ""
        
        answers.append(answer)
    
    return answers
