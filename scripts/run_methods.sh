#!/bin/bash
# Usage: CFG=configs/<x>.json [METHODS="m1 m2"] bash scripts/run_methods.sh <gpu> [<gpu> ...]
# Splits METHODS (default: every method in CFG) across the given GPUs; each method runs whole on one card.
cd "$(dirname "$0")/.."
CFG=${CFG:?set CFG=configs/<x>.json}
PY=${PY:-python}
[ -f "$CFG" ] || { echo "config not found: $CFG"; exit 1; }
read -r -a METHODS <<< "${METHODS:-$($PY -c "import json,sys; print(' '.join(json.load(open(sys.argv[1]))['methods']))" "$CFG")}"
GPUS=("$@")
[ ${#GPUS[@]} -eq 0 ] && { echo "give at least one GPU id"; exit 1; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True  # long videos: less fragmentation OOM
mkdir -p logs
TAG=$(basename "$CFG" .json)
for g in "${!GPUS[@]}"; do
  mine=()
  for i in "${!METHODS[@]}"; do (( i % ${#GPUS[@]} == g )) && mine+=("${METHODS[$i]}"); done
  [ ${#mine[@]} -eq 0 ] && continue  # an empty --methods would run every method of the config
  CUDA_VISIBLE_DEVICES=${GPUS[$g]} nohup $PY scripts/run_eval.py --config "$CFG" \
    --methods "${mine[@]}" --shard 0 --num-shards 1 > logs/${TAG}_gpu${GPUS[$g]}.log 2>&1 &
  echo "GPU ${GPUS[$g]}: ${mine[*]}  -> logs/${TAG}_gpu${GPUS[$g]}.log"
done
