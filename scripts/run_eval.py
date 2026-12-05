"""Run the evaluation worker for the methods of one config (one process per GPU)."""
import argparse
import json

from omni_tokenize.eval.runner import run_worker

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--methods", nargs="*", default=None)
    a = ap.parse_args()
    with open(a.config, encoding="utf-8") as f:
        cfg = json.load(f)
    run_worker(cfg, a.shard, a.num_shards, a.methods or list(cfg["methods"]))
