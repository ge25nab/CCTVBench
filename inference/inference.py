"""CCTVBench inference: run a model on questions.jsonl and write predictions.jsonl.

Usage (from the repository root):

    python -m inference.inference --model Qwen3-VL-2B \\
        --questions path/to/questions.jsonl --video-root path/to/videos \\
        --out path/to/Qwen3-VL-2B.jsonl [--cd_alpha A] [--ckpt-dir path/to/checkpoints]

Input rows (questions.jsonl): qa_id, scene_id, category, pair_id, video
("positive" | "negative"), polarity, question, answer. Output rows
(predictions jsonl): {"qa_id": ..., "model_answer": ...}.

Heavy libraries (torch, transformers, decord, API clients) are imported only
inside the code path of the selected model, so `--help` works without them.
"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

MODELS_DIR = Path(__file__).resolve().parent / "models"

# Prompt for the open-source models (the question is appended after a newline).
INSTRUCTION = '''You are given a traffic video and a question. Answer based only on the video with exactly one word: Yes, No.'''

# Models that are run through an API, with their API type.
API_MODELS = {
    "gemini-2.5-flash": "gemini",
    "gemini-2.5-flash-lite": "gemini",
    "gpt-5-mini": "openai",
    "gpt-5-nano": "openai",
}

# Open-source models (before any -cd_alpha_X suffix is stripped).
LOCAL_MODELS = (
    "InternVL3.5-2B", "InternVL3.5-8B",
    "PLLaVA-7B", "PLLaVA-13B",
    "Qwen3-VL-2B", "Qwen3-VL-2B-VCD", "Qwen3-VL-2B-TCD", "Qwen3-VL-2B-CTCD",
    "Qwen3-VL-8B", "Qwen3-VL-8B-VCD", "Qwen3-VL-8B-TCD", "Qwen3-VL-8B-CTCD",
    "VideoLLaMA3-2B", "VideoLLaMA3-7B",
    "VideoChatGPT",
    "phi-4-multimodal-14B",
)

# Models whose negative branch is the paired video of the same scene (C-TCD).
CTCD_MODELS = ("Qwen3-VL-2B-CTCD", "Qwen3-VL-8B-CTCD")


def _flag_present(flag: str) -> bool:
    # Reads sys.argv directly (original behaviour).
    # Detect whether user explicitly set a CLI flag (argparse defaults shouldn't change baseline behavior).
    try:
        return flag in sys.argv
    except Exception:
        return False


def _extract_cd_alpha_from_model_name(model_name: str):
    """
    Extract cd_alpha value from model name like 'Qwen3-VL-2B-VCD-cd_alpha_0.25'.
    Returns (base_model_name, cd_alpha_value) or (model_name, None) if not found.
    """
    match = re.search(r'-cd_alpha_([\d.]+)$', model_name)
    if match:
        cd_alpha = float(match.group(1))
        base_name = model_name[:match.start()]
        return base_name, cd_alpha
    return model_name, None


_YESNO_RE = re.compile(r"\b(yes|no)\b", re.IGNORECASE)


def normalize_yesno_answer(text) -> str:
    """
    Force model outputs into exactly one word: 'Yes' or 'No'.
    - Extracts the *last* occurrence of Yes/No (handles outputs containing prompt/history).
    - Strips punctuation like 'Yes.' -> 'Yes'.
    - Falls back to first token heuristics; if still unknown, returns 'No' (safe default).
    """
    if text is None:
        return "No"
    if isinstance(text, list):
        text = text[0] if len(text) > 0 else ""
    s = str(text).strip()
    if not s:
        return "No"

    matches = _YESNO_RE.findall(s)
    if matches:
        v = matches[-1].lower()
        return "Yes" if v == "yes" else "No"

    # Heuristic fallback: strip punctuation and inspect first token
    t = re.sub(r"[^A-Za-z]+", " ", s).strip().split()
    if not t:
        return "No"
    v0 = t[0].lower()
    if v0.startswith("yes"):
        return "Yes"
    if v0.startswith("no"):
        return "No"
    return "No"


def build_prompt(question: str) -> str:
    """Per-sample prompt of the open-source models."""
    return INSTRUCTION + "\n" + question


def is_supported_model(model_name: str) -> bool:
    base, _ = _extract_cd_alpha_from_model_name(model_name)
    return base in LOCAL_MODELS or model_name in API_MODELS


def api_type_of(model_name: str):
    """Return 'openai' / 'gemini' for API models, None for open-source models."""
    return API_MODELS.get(model_name)


def video_file(row: dict, pattern: str) -> str:
    """Relative video path of a question row, from the --video-pattern template."""
    return pattern.format(scene_id=row["scene_id"], video=row["video"])


def contrastive_video_file(row: dict, pattern: str) -> str:
    """Relative path of the paired video (positive <-> negative) of the same scene."""
    other = "positive" if row["video"] == "negative" else "negative"
    return pattern.format(scene_id=row["scene_id"], video=other)


def missing_videos(rows, args) -> list:
    """Videos below --video-root that the questions still to run need but that do not exist.

    Includes the paired video of the same scene for C-TCD models.
    """
    base_model, _ = _extract_cd_alpha_from_model_name(args.model_name)
    done = read_done_ids(args.out)
    root = Path(args.video_root)
    needed = set()
    for row in rows:
        if row["qa_id"] in done:
            continue
        needed.add(video_file(row, args.video_pattern))
        if base_model in CTCD_MODELS:
            needed.add(contrastive_video_file(row, args.video_pattern))
    return sorted(str(root / rel) for rel in needed if not (root / rel).is_file())


def read_questions(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def read_done_ids(path) -> set:
    """qa_ids that already have a non-empty answer in an existing predictions file (resume)."""
    done = set()
    p = Path(path)
    if not p.exists():
        return done
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if str(r.get("model_answer", "")).strip() != "":
                done.add(r["qa_id"])
    return done


def require_api_key(api_type: str) -> str:
    """API keys are read from the environment only."""
    var = {"openai": "OPENAI_API_KEY", "gemini": "GEMINI_API_KEY"}[api_type]
    key = os.environ.get(var)
    if not key:
        raise SystemExit(f"Error: environment variable {var} is not set")
    return key


def _add_models_to_path():
    # PLLaVA and Video-ChatGPT import their own packages as top-level modules.
    p = str(MODELS_DIR)
    if p not in sys.path:
        sys.path.insert(0, p)


def load_model(TESTING_MODEL, args=None):
    # Extract cd_alpha from model name if present (for ablation studies)
    base_model_name, cd_alpha_override = _extract_cd_alpha_from_model_name(TESTING_MODEL)
    # Use base_model_name for model selection logic
    TESTING_MODEL_KEY = base_model_name
    if TESTING_MODEL_KEY not in LOCAL_MODELS:
        raise ValueError(f"Unsupported model: {TESTING_MODEL}")
    CKPT_DIR = getattr(args, "ckpt_dir", None) or os.environ.get("CCTVBENCH_CKPT_DIR")
    if not CKPT_DIR:
        raise ValueError("No checkpoint directory: pass --ckpt-dir or set CCTVBENCH_CKPT_DIR")
    if TESTING_MODEL_KEY == 'VideoChatGPT':
        _add_models_to_path()
        from .models.videochatgpt_modeling import VideoChatGPT
        ckpt_path = f"{CKPT_DIR}/Video-ChatGPT-7B"
        model = VideoChatGPT({"model_path": ckpt_path, "device": 0})
    elif TESTING_MODEL_KEY == "PLLaVA-7B":
        _add_models_to_path()
        try:
            from .models.pllava_modeling import PLLaVA
        except ImportError as e:
            raise ImportError(
                "PLLaVA needs the upstream PLLaVA code in inference/models/pllava "
                "(see envs/README.md): " + str(e)
            ) from e
        ckpt_path = f"{CKPT_DIR}/PLLaVA/pllava-7b"
        model = PLLaVA({"model_path": ckpt_path, "device": 0})
    elif TESTING_MODEL_KEY == "PLLaVA-13B":
        _add_models_to_path()
        try:
            from .models.pllava_modeling import PLLaVA
        except ImportError as e:
            raise ImportError(
                "PLLaVA needs the upstream PLLaVA code in inference/models/pllava "
                "(see envs/README.md): " + str(e)
            ) from e
        ckpt_path = f"{CKPT_DIR}/PLLaVA/pllava-13b"
        model = PLLaVA({"model_path": ckpt_path, "device": 0})
    elif TESTING_MODEL_KEY == "InternVL3.5-2B":
        from .models.internvl_modeling import InternVL3_5
        ckpt_path = f"{CKPT_DIR}/OpenGVLab/InternVL3_5-2B-HF"
        model = InternVL3_5({"model_path": ckpt_path, "device": 0})
    elif TESTING_MODEL_KEY == "InternVL3.5-8B":
        from .models.internvl_modeling import InternVL3_5
        ckpt_path = f"{CKPT_DIR}/OpenGVLab/InternVL3_5-8B-HF"
        model = InternVL3_5({"model_path": ckpt_path, "device": 0})
    elif TESTING_MODEL_KEY == "Qwen3-VL-2B":
        from .models.qwen3_official_modeling import Qwen3VL_Official
        ckpt_path = f"{CKPT_DIR}/Qwen/Qwen3-VL-2B-Instruct"
        qwen3_kwargs = {"model_path": ckpt_path, "device": "cuda"}
        # Only pass new CD/TCD knobs if user explicitly asked for them.
        # Check both CLI flags and args object attributes (for programmatic calls)
        has_cd_params = (args is not None and (
            _flag_present("--cd_mode") or _flag_present("--yn_mode") or _flag_present("--cd_alpha") or 
            _flag_present("--cd_beta") or _flag_present("--tcd_stride") or _flag_present("--tcd_shuffle_block") or
            hasattr(args, "cd_mode") or hasattr(args, "yn_mode") or hasattr(args, "cd_alpha") or
            hasattr(args, "cd_beta") or hasattr(args, "tcd_stride") or hasattr(args, "tcd_shuffle_block")
        ))
        if has_cd_params:
            # If args has yn_mode attribute, use it (for programmatic calls)
            # Otherwise check CLI flag, default to "score" for Yes/No tasks
            if hasattr(args, "yn_mode"):
                yn_mode_val = args.yn_mode
            elif _flag_present("--yn_mode"):
                yn_mode_val = args.yn_mode
            else:
                yn_mode_val = "score"
            
            qwen3_kwargs.update(
                {
                    "cd_mode": getattr(args, "cd_mode", "none"),
                    "cd_alpha": getattr(args, "cd_alpha", 0.5),
                    "cd_beta": getattr(args, "cd_beta", 0.1),
                    "tcd_stride": getattr(args, "tcd_stride", 2),
                    "tcd_shuffle_block": getattr(args, "tcd_shuffle_block", 0),
                    "yn_mode": yn_mode_val,
                }
            )
        model = Qwen3VL_Official(**qwen3_kwargs)
    elif TESTING_MODEL_KEY == "Qwen3-VL-2B-TCD":
        from .models.qwen3_official_modeling import Qwen3VL_Official
        ckpt_path = f"{CKPT_DIR}/Qwen/Qwen3-VL-2B-Instruct"
        # TCD defaults (can be overridden via CLI flags or model name suffix for ablation)
        if cd_alpha_override is not None:
            cd_alpha = cd_alpha_override
        else:
            cd_alpha = getattr(args, "cd_alpha", 0.5) if args is not None else 0.5
        cd_beta = getattr(args, "cd_beta", 0.1) if args is not None else 0.1
        tcd_stride = getattr(args, "tcd_stride", 2) if args is not None else 2
        tcd_shuffle_block = getattr(args, "tcd_shuffle_block", 0) if args is not None else 0
        yn_mode = getattr(args, "yn_mode", "score") if args is not None else "score"
        model = Qwen3VL_Official(
            model_path=ckpt_path,
            device="cuda",
            cd_mode="tcd",
            cd_alpha=cd_alpha,
            cd_beta=cd_beta,
            tcd_stride=tcd_stride,
            tcd_shuffle_block=tcd_shuffle_block,
            yn_mode=yn_mode,
        )
    elif TESTING_MODEL_KEY == "Qwen3-VL-2B-CTCD":
        from .models.qwen3_official_modeling import Qwen3VL_Official
        ckpt_path = f"{CKPT_DIR}/Qwen/Qwen3-VL-2B-Instruct"
        # CTCD defaults (can be overridden via CLI flags or model name suffix for ablation)
        if cd_alpha_override is not None:
            cd_alpha = cd_alpha_override
        else:
            cd_alpha = getattr(args, "cd_alpha", 0.5) if args is not None else 0.5
        cd_beta = getattr(args, "cd_beta", 0.1) if args is not None else 0.1
        yn_mode = getattr(args, "yn_mode", "score") if args is not None else "score"
        model = Qwen3VL_Official(
            model_path=ckpt_path,
            device="cuda",
            cd_mode="ctcd",
            cd_alpha=cd_alpha,
            cd_beta=cd_beta,
            yn_mode=yn_mode,
        )
    elif TESTING_MODEL_KEY == "Qwen3-VL-2B-VCD":
        from .models.qwen3_official_modeling import Qwen3VL_Official
        ckpt_path = f"{CKPT_DIR}/Qwen/Qwen3-VL-2B-Instruct"
        # Optional overrides via env (only affects *-VCD model key; preserves previous behavior)
        try:
            vcd_noise_step = int(os.environ.get("VCD_NOISE_STEP", "500"))
        except Exception:
            vcd_noise_step = 500
        
        # cd_alpha can come from: 1) model name suffix (ablation), 2) env var, 3) default
        if cd_alpha_override is not None:
            vcd_alpha = cd_alpha_override
        else:
            try:
                vcd_alpha = float(os.environ.get("VCD_ALPHA", "1.0"))
            except Exception:
                vcd_alpha = 1.0
        
        try:
            vcd_beta = float(os.environ.get("VCD_BETA", "0.1"))
        except Exception:
            vcd_beta = 0.1
        
        # New CD/TCD controls are *optional overrides* for the VCD model key.
        # If user doesn't explicitly pass flags, we keep current VCD behavior.
        # Support both CLI flags and args object attributes (for programmatic calls)
        # Initialize defaults first
        cd_mode = "none"
        cd_alpha = 0.5
        cd_beta = 0.1  # Changed to 0.1 to enable Adaptive Plausibility Constraint (was 0.0)
        tcd_stride = 2
        tcd_shuffle_block = 0
        yn_mode = "score"  # Changed to "score" for Yes/No tasks (was "generate" for open generation)
        
        if args is not None and (hasattr(args, "cd_mode") or hasattr(args, "yn_mode") or hasattr(args, "cd_alpha") or 
                                 hasattr(args, "cd_beta") or hasattr(args, "tcd_stride") or hasattr(args, "tcd_shuffle_block") or
                                 _flag_present("--cd_mode") or _flag_present("--yn_mode") or _flag_present("--cd_alpha") or
                                 _flag_present("--cd_beta") or _flag_present("--tcd_stride") or _flag_present("--tcd_shuffle_block")):
            cd_mode = getattr(args, "cd_mode", "none") if (hasattr(args, "cd_mode") or _flag_present("--cd_mode")) else "none"
            cd_alpha = getattr(args, "cd_alpha", 0.5) if (hasattr(args, "cd_alpha") or _flag_present("--cd_alpha") or _flag_present("--cd_mode")) else 0.5
            cd_beta = getattr(args, "cd_beta", 0.1) if (hasattr(args, "cd_beta") or _flag_present("--cd_beta") or _flag_present("--cd_mode")) else 0.1
            tcd_stride = getattr(args, "tcd_stride", 2) if (hasattr(args, "tcd_stride") or _flag_present("--tcd_stride") or _flag_present("--cd_mode")) else 2
            tcd_shuffle_block = getattr(args, "tcd_shuffle_block", 0) if (hasattr(args, "tcd_shuffle_block") or _flag_present("--tcd_shuffle_block") or _flag_present("--cd_mode")) else 0
            # If args has yn_mode attribute, use it (for programmatic calls)
            if hasattr(args, "yn_mode"):
                yn_mode = args.yn_mode
            elif _flag_present("--yn_mode"):
                yn_mode = args.yn_mode
        
        model = Qwen3VL_Official(
            model_path=ckpt_path,
            device="cuda",
            enable_vcd=True,
            vcd_noise_step=vcd_noise_step,
            vcd_alpha=vcd_alpha,
            vcd_beta=vcd_beta,
            cd_mode=cd_mode,
            cd_alpha=cd_alpha,
            cd_beta=cd_beta,
            tcd_stride=tcd_stride,
            tcd_shuffle_block=tcd_shuffle_block,
            yn_mode=yn_mode,
        )
    elif TESTING_MODEL_KEY == "Qwen3-VL-8B-TCD":
        from .models.qwen3_official_modeling import Qwen3VL_Official
        ckpt_path = f"{CKPT_DIR}/Qwen/Qwen3-VL-8B-Instruct"
        # TCD defaults (can be overridden via CLI flags since the run script can be edited)
        cd_alpha = getattr(args, "cd_alpha", 0.5) if args is not None else 0.5
        cd_beta = getattr(args, "cd_beta", 0.1) if args is not None else 0.1
        tcd_stride = getattr(args, "tcd_stride", 2) if args is not None else 2
        tcd_shuffle_block = getattr(args, "tcd_shuffle_block", 0) if args is not None else 0
        yn_mode = getattr(args, "yn_mode", "score") if args is not None else "score"
        model = Qwen3VL_Official(
            model_path=ckpt_path,
            device="cuda",
            cd_mode="tcd",
            cd_alpha=cd_alpha,
            cd_beta=cd_beta,
            tcd_stride=tcd_stride,
            tcd_shuffle_block=tcd_shuffle_block,
            yn_mode=yn_mode,
        )
    elif TESTING_MODEL_KEY == "Qwen3-VL-8B-CTCD":
        from .models.qwen3_official_modeling import Qwen3VL_Official
        ckpt_path = f"{CKPT_DIR}/Qwen/Qwen3-VL-8B-Instruct"
        cd_alpha = getattr(args, "cd_alpha", 0.5) if args is not None else 0.5
        cd_beta = getattr(args, "cd_beta", 0.1) if args is not None else 0.1
        yn_mode = getattr(args, "yn_mode", "score") if args is not None else "score"
        model = Qwen3VL_Official(
            model_path=ckpt_path,
            device="cuda",
            cd_mode="ctcd",
            cd_alpha=cd_alpha,
            cd_beta=cd_beta,
            yn_mode=yn_mode,
        )
    elif TESTING_MODEL_KEY == "Qwen3-VL-8B-VCD":
        from .models.qwen3_official_modeling import Qwen3VL_Official
        ckpt_path = f"{CKPT_DIR}/Qwen/Qwen3-VL-8B-Instruct"
        # Optional overrides via env (only affects *-VCD model key; preserves previous behavior)
        try:
            vcd_noise_step = int(os.environ.get("VCD_NOISE_STEP", "500"))
        except Exception:
            vcd_noise_step = 500
        try:
            vcd_alpha = float(os.environ.get("VCD_ALPHA", "1.0"))
        except Exception:
            vcd_alpha = 1.0
        try:
            vcd_beta = float(os.environ.get("VCD_BETA", "0.1"))
        except Exception:
            vcd_beta = 0.1
        
        # New CD/TCD controls are *optional overrides* for the VCD model key.
        # If user doesn't explicitly pass flags, we keep current VCD behavior.
        # Support both CLI flags and args object attributes (for programmatic calls)
        # Initialize defaults first
        cd_mode = "none"
        cd_alpha = 0.5
        cd_beta = 0.1  # Changed to 0.1 to enable Adaptive Plausibility Constraint (was 0.0)
        tcd_stride = 2
        tcd_shuffle_block = 0
        yn_mode = "score"  # Changed to "score" for Yes/No tasks (was "generate" for open generation)
        
        if args is not None and (hasattr(args, "cd_mode") or hasattr(args, "yn_mode") or hasattr(args, "cd_alpha") or 
                                 hasattr(args, "cd_beta") or hasattr(args, "tcd_stride") or hasattr(args, "tcd_shuffle_block") or
                                 _flag_present("--cd_mode") or _flag_present("--yn_mode") or _flag_present("--cd_alpha") or
                                 _flag_present("--cd_beta") or _flag_present("--tcd_stride") or _flag_present("--tcd_shuffle_block")):
            cd_mode = getattr(args, "cd_mode", "none") if (hasattr(args, "cd_mode") or _flag_present("--cd_mode")) else "none"
            cd_alpha = getattr(args, "cd_alpha", 0.5) if (hasattr(args, "cd_alpha") or _flag_present("--cd_alpha") or _flag_present("--cd_mode")) else 0.5
            cd_beta = getattr(args, "cd_beta", 0.1) if (hasattr(args, "cd_beta") or _flag_present("--cd_beta") or _flag_present("--cd_mode")) else 0.1
            tcd_stride = getattr(args, "tcd_stride", 2) if (hasattr(args, "tcd_stride") or _flag_present("--tcd_stride") or _flag_present("--cd_mode")) else 2
            tcd_shuffle_block = getattr(args, "tcd_shuffle_block", 0) if (hasattr(args, "tcd_shuffle_block") or _flag_present("--tcd_shuffle_block") or _flag_present("--cd_mode")) else 0
            # If args has yn_mode attribute, use it (for programmatic calls)
            if hasattr(args, "yn_mode"):
                yn_mode = args.yn_mode
            elif _flag_present("--yn_mode"):
                yn_mode = args.yn_mode
        
        model = Qwen3VL_Official(
            model_path=ckpt_path,
            device="cuda",
            enable_vcd=True,
            vcd_noise_step=vcd_noise_step,
            vcd_alpha=vcd_alpha,
            vcd_beta=vcd_beta,
            cd_mode=cd_mode,
            cd_alpha=cd_alpha,
            cd_beta=cd_beta,
            tcd_stride=tcd_stride,
            tcd_shuffle_block=tcd_shuffle_block,
            yn_mode=yn_mode,
        )
    elif TESTING_MODEL_KEY == "Qwen3-VL-8B":
        from .models.qwen3_official_modeling import Qwen3VL_Official
        ckpt_path = f"{CKPT_DIR}/Qwen/Qwen3-VL-8B-Instruct"
        qwen3_kwargs = {"model_path": ckpt_path, "device": "cuda"}
        if args is not None and (_flag_present("--cd_mode") or _flag_present("--yn_mode") or _flag_present("--cd_alpha") or _flag_present("--cd_beta") or _flag_present("--tcd_stride") or _flag_present("--tcd_shuffle_block")):
            qwen3_kwargs.update(
                {
                    "cd_mode": args.cd_mode,
                    "cd_alpha": args.cd_alpha,
                    "cd_beta": args.cd_beta,
                    "tcd_stride": args.tcd_stride,
                    "tcd_shuffle_block": args.tcd_shuffle_block,
                    "yn_mode": args.yn_mode if _flag_present("--yn_mode") else "score",
                }
            )
        model = Qwen3VL_Official(**qwen3_kwargs)
    elif TESTING_MODEL_KEY == "VideoLLaMA3-7B":
        from .models.videollama3_modeling import VideoLLaMA3
        ckpt_path = f"{CKPT_DIR}/DAMO-NLP-SG/VideoLLaMA3-7B"
        model = VideoLLaMA3(model_path=ckpt_path, device="cuda")
    elif TESTING_MODEL_KEY == "VideoLLaMA3-2B":
        from .models.videollama3_modeling import VideoLLaMA3
        ckpt_path = f"{CKPT_DIR}/DAMO-NLP-SG/VideoLLaMA3-2B"
        model = VideoLLaMA3(model_path=ckpt_path, device="cuda")
    elif TESTING_MODEL in ("phi-4-multimodal-14B",):
        from .models.phi_modeling import PhiModel
        # Map model key to its local checkpoint directory under microsoft/
        phi_dir_map = {
            "phi-4-multimodal-14B": "phi-4-multimodal-instruct",
        }
        ckpt_path = os.path.join(CKPT_DIR, "microsoft", phi_dir_map[TESTING_MODEL])
        model = PhiModel(model_name=TESTING_MODEL, device="cuda", model_path=ckpt_path)
    else:
        raise ValueError(f"Unsupported model: {TESTING_MODEL}")
    return model

def _load_questions_for_run(args):
    rows = read_questions(args.questions)
    try:
        debug_max = int(os.environ.get("DEBUG_MAX_SAMPLES", "0"))
    except Exception:
        debug_max = 0
    if debug_max > 0:
        rows = rows[:debug_max]
    return rows


def _append_prediction(fh, qa_id, answer):
    fh.write(json.dumps({"qa_id": qa_id, "model_answer": answer}, ensure_ascii=False) + "\n")
    fh.flush()


def run_local(args, rows):
    from tqdm import tqdm

    TESTING_MODEL = args.model_name
    done = read_done_ids(args.out)
    todo = [r for r in rows if r["qa_id"] not in done]
    print(f"[Info] {len(rows)} questions, {len(done)} already answered, {len(todo)} to run.")
    if not todo:
        return
    model = load_model(TESTING_MODEL, args)
    base_model_check, _ = _extract_cd_alpha_from_model_name(TESTING_MODEL)
    root = Path(args.video_root)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "a", encoding="utf-8") as fh:
        for row in tqdm(todo, desc="Processing"):
            video_path = str(root / video_file(row, args.video_pattern))
            # Build per-sample instruction to avoid cumulative growth
            curr_instruction = build_prompt(row["question"])
            if base_model_check in CTCD_MODELS:
                # CTCD: use the paired video of the same scene as the negative branch input.
                contrastive_video_path = str(root / contrastive_video_file(row, args.video_pattern))
                pred = model.generate(
                    instruction=curr_instruction,
                    video_path=video_path,
                    contrastive_video_path=contrastive_video_path,
                )
            else:
                pred = model.generate(
                    instruction=curr_instruction,
                    video_path=video_path,
                )
            # Handle models that return dict with thinking/reasoning process
            if isinstance(pred, dict):
                answer = normalize_yesno_answer(pred.get("final_answer", ""))
            else:
                if isinstance(pred, list):
                    pred = pred[0] if len(pred) > 0 else ""
                answer = normalize_yesno_answer(str(pred).strip())
            _append_prediction(fh, row["qa_id"], answer)
    print(f"[Info] Results saved to: {args.out}")


def run_api(args, rows, api_type):
    from tqdm import tqdm
    from . import api_models

    require_api_key(api_type)
    done = read_done_ids(args.out)
    todo = [r for r in rows if r["qa_id"] not in done]
    print(f"[Info] {len(rows)} questions, {len(done)} already answered, {len(todo)} to run.")
    # One API call per video: all questions of a video are asked together.
    groups = {}
    for r in todo:
        groups.setdefault(video_file(r, args.video_pattern), []).append(r)
    root = Path(args.video_root)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "a", encoding="utf-8") as fh:
        for rel, group in tqdm(groups.items(), desc="Processing videos (batch)"):
            video_path = str(root / rel)
            questions = [r["question"] for r in group]
            if not os.path.exists(video_path):
                print(f"Warning: Video not found: {video_path}")
                answers = [""] * len(questions)
            else:
                try:
                    response_text, _ = api_models.inference_batch(
                        args.model_name, video_path, questions, api_type,
                        max_num_frames=args.max_num_frames, target_fps=args.target_fps,
                        resolution=args.resolution, max_tokens=args.max_tokens,
                        temperature=args.temperature, thinking_budget=args.thinking_budget,
                    )
                    answers = api_models.parse_batch_answers(response_text, len(questions))
                except Exception as e:
                    print(f"Error processing video {video_path}: {e}")
                    answers = [""] * len(questions)
            for r, a in zip(group, answers):
                _append_prediction(fh, r["qa_id"], str(a))
    print(f"[Info] Results saved to: {args.out}")


def build_parser():
    parser = argparse.ArgumentParser(
        description="Run a model on CCTVBench questions and write a predictions jsonl file.")
    parser.add_argument("--model", dest="model_name", required=True,
                        help="Model name, e.g. Qwen3-VL-2B, Qwen3-VL-8B-CTCD, "
                             "Qwen3-VL-2B-VCD-cd_alpha_0.25, gpt-5-mini. Supported: "
                             + ", ".join(list(LOCAL_MODELS) + list(API_MODELS)))
    parser.add_argument("--questions", required=True, help="questions.jsonl")
    parser.add_argument("--video-root", required=True, help="directory with the videos")
    parser.add_argument("--out", required=True, help="predictions jsonl to write (resumed if it exists)")
    parser.add_argument("--video-pattern", default="{scene_id}/{video}.mp4",
                        help="video path below --video-root (default: %(default)s)")
    parser.add_argument("--ckpt-dir", default=None,
                        help="checkpoint directory of the open-source models "
                             "(default: env CCTVBENCH_CKPT_DIR)")
    parser.add_argument("--seed", type=int, default=42)
    # CD / TCD controls (defaults chosen to preserve baseline unless you opt into a CD model key)
    parser.add_argument("--cd_mode", type=str, default="none", choices=["none", "vcd", "tcd", "vtcd", "ctcd"])
    parser.add_argument("--cd_alpha", type=float, default=0.5)
    parser.add_argument("--cd_beta", type=float, default=0.1)
    parser.add_argument("--tcd_stride", type=int, default=2)
    parser.add_argument("--tcd_shuffle_block", type=int, default=0)
    parser.add_argument("--yn_mode", type=str, default="score", choices=["score", "generate"])
    # API models (values used for the reported results)
    parser.add_argument("--resolution", type=int, default=448, help="API models: max image side")
    parser.add_argument("--max_num_frames", type=int, default=20, help="API models: max frames per video")
    parser.add_argument("--target_fps", type=float, default=2, help="API models: frame sampling rate")
    parser.add_argument("--max_tokens", type=int, default=9216, help="API models: max response tokens")
    parser.add_argument("--temperature", type=float, default=0.0, help="API models: temperature")
    parser.add_argument("--thinking_budget", type=int, default=8192, help="API models: accepted but not sent to the API (kept from the original scripts)")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if not is_supported_model(args.model_name):
        parser.error(f"unsupported model: {args.model_name}")
    rows = _load_questions_for_run(args)
    api_type = api_type_of(args.model_name)
    if api_type:
        run_api(args, rows, api_type)
    else:
        # Check the videos before any model code is imported or weights are loaded.
        missing = missing_videos(rows, args)
        if missing:
            listed = "\n  ".join(missing[:5])
            raise SystemExit(f"Error: {len(missing)} videos needed for these questions are missing "
                             f"below --video-root {args.video_root} (pattern {args.video_pattern}), "
                             f"for example:\n  {listed}")
        from transformers import set_seed
        set_seed(args.seed)
        run_local(args, rows)


if __name__ == "__main__":
    main()
