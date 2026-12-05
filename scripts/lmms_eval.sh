#!/bin/bash
# lmms-eval benchmarks (e.g. Video-MME) with this repo's Qwen2.5-Omni wrapper. WRAPPER=None runs the full model.
cd "$(dirname "$0")/.."
export WRAPPER=${WRAPPER:-OmniZip}
OMNIZIP_RHO_AUDIO=${OMNIZIP_RHO_AUDIO:-0.3}
OMNIZIP_RHO_VIDEO=${OMNIZIP_RHO_VIDEO:-0.6}
OMNIZIP_G=${OMNIZIP_G:-3}
OMNIZIP_CONTEXTUAL_RATIO=${OMNIZIP_CONTEXTUAL_RATIO:-0.05}
TASKS=${TASKS:-videomme}
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} accelerate launch --num_processes=1 --main_process_port=12347 scripts/lmms_eval.py \
    --model qwen2_5_omni_tokenize \
    --model_args "pretrained=Qwen/Qwen2.5-Omni-7B,attn_implementation=flash_attention_2,max_num_frames=768,OMNIZIP_RHO_AUDIO=${OMNIZIP_RHO_AUDIO},OMNIZIP_RHO_VIDEO=${OMNIZIP_RHO_VIDEO},OMNIZIP_G=${OMNIZIP_G},OMNIZIP_CONTEXTUAL_RATIO=${OMNIZIP_CONTEXTUAL_RATIO}" \
    --tasks "$TASKS" \
    --batch_size 1 \
    --output_path ./logs/
