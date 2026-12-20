"""Video tokens of one video under one method's frame settings: after qwen_omni_utils' resize, and after the
processor called as the runner calls it (with and without the method's min/max pixels).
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
conv = [{"role": "user", "content": [ele, {"type": "text", "text": "?"}]}]
_, _, videos = process_mm_info(conv, use_audio_in_video=False)
t, _, h, w = videos[0].shape
print(f"after qwen_omni_utils: {t} frames {h}x{w} -> {t // 2 * (h // 28) * (w // 28)} tokens")
proc = Qwen2_5OmniProcessor.from_pretrained(cfg["model_id"])
text = proc.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
px = {"min_pixels": mcfg["min_pixels"], "max_pixels": ele["max_pixels"]} if "min_pixels" in mcfg else {}
for name, kw in (("processor defaults", {}), ("runner kwargs", px)):
    g = proc(text=text, videos=videos, return_tensors="pt", padding=True, **kw)["video_grid_thw"][0]
    print(f"after processor ({name} {kw}): grid {g.tolist()} -> {int(g.prod()) // 4} tokens")
