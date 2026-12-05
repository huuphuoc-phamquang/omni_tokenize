"""Training-free token compression for omni-modal LLMs."""


def use_paper_video_resolution():
    """Cap video frames at 128*28*28 pixels, the OmniZip paper setting and what the qwen-omni-utils copy this
    repo used to vendor hard-coded; qwen-omni-utils 0.0.8 from PyPI defaults to 768*28*28. Callers that pass
    max_pixels <= 128*28*28 per video (scripts/run_eval.py configs) get the same frames either way."""
    from qwen_omni_utils.v2_5 import vision_process
    vision_process.VIDEO_MAX_PIXELS = 128 * 28 * 28
