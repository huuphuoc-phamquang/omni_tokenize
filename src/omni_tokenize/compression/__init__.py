"""Token compression methods. A method config (one entry of "methods" in configs/*.json) names the method in
"wrapper"; build_compressor turns it into a callable TokenBatch -> (embeds, keep_mask), or None for the full model.
Adding a method = a class with that call signature plus a line in COMPRESSORS."""
from .base import SampleState, TokenBatch

__all__ = ["COMPRESSORS", "SampleState", "TokenBatch", "build_compressor"]
from .omnizip import OmniZip

COMPRESSORS = {"omnizip": OmniZip}

# Method-config keys read by the evaluation runner, not by the compressor
_RUNNER_KEYS = {"wrapper", "model_id", "video_max_pixels", "max_frames", "total_pixels", "min_pixels"}


def build_compressor(method_cfg):
    name = (method_cfg or {}).get("wrapper", "none")
    if name == "none":
        return None
    if name not in COMPRESSORS:
        raise ValueError(f"unknown method wrapper {name!r}; known: none, {', '.join(sorted(COMPRESSORS))}")
    return COMPRESSORS[name](**{k: v for k, v in method_cfg.items() if k not in _RUNNER_KEYS})
