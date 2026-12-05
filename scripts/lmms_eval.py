"""lmms-eval CLI with this repo's Qwen2.5-Omni wrapper available as --model qwen2_5_omni_tokenize."""
from lmms_eval.__main__ import cli_evaluate
from lmms_eval.models import AVAILABLE_SIMPLE_MODELS

from omni_tokenize import use_paper_video_resolution

# lmms-eval imports a model class from this dotted path when --model names it
AVAILABLE_SIMPLE_MODELS["qwen2_5_omni_tokenize"] = "omni_tokenize.eval.lmms_qwen2_5_omni.Qwen2_5_Omni"

if __name__ == "__main__":
    use_paper_video_resolution()
    cli_evaluate()
