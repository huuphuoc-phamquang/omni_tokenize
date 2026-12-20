"""Video tokens of one video under one method's frame settings: after qwen_omni_utils' resize and after the processor.
Usage: python scripts/check_video_tokens.py <config> <method> <video file name>"""
import json, os, sys

import omni_tokenize  # noqa: F401  (patches vision_process.VIDEO_MAX_PIXELS, as in the runner)

cfg, method, video = json.load(open(sys.argv[1], encoding="utf-8")), sys.argv[2], sys.argv[3]
os.environ.setdefault("FORCE_QWENVL_VIDEO_READER", cfg["video_reader"])
from qwen_omni_utils import process_mm_info
from transformers import Qwen2_5OmniProcessor

mcfg = cfg["methods"][method]
ele = {"type": "video", "video": os.path.join(cfg["video_dir"], video), "fps": cfg["fps"],
       "max_frames": mcfg.get("max_frames", cfg["max_frames"]),
       "max_pixels": mcfg.get("video_max_pixels", cfg["video_max_pixels"]),
       **{k: mcfg[k] for k in ("total_pixels", "min_pixels") if k in mcfg}}
print("ele:", {k: v for k, v in ele.items() if k != "video"})
_, _, videos = process_mm_info([{"role": "user", "content": [ele]}], use_audio_in_video=False)
t, _, h, w = videos[0].shape
print(f"after qwen_omni_utils: {t} frames {h}x{w} -> {t // 2 * (h // 28) * (w // 28)} tokens")
proc = Qwen2_5OmniProcessor.from_pretrained(cfg["model_id"])
vp = getattr(proc, "video_processor", None) or proc.image_processor
print("processor:", type(vp).__name__, {k: getattr(vp, k, None) for k in ("min_pixels", "max_pixels", "size")})
g = proc.video_processor(videos=videos, return_tensors="pt")["video_grid_thw"][0] if hasattr(proc, "video_processor") \
    else proc.image_processor(images=None, videos=videos, return_tensors="pt")["video_grid_thw"][0]
print(f"after processor: grid {g.tolist()} -> {int(g.prod()) // 4} tokens")
