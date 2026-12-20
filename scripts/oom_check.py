"""Compare OOM samples of one method with the same questions in another: tokens, frames, peak memory.
Usage: python scripts/oom_check.py <results_dir> <run_tag> <method> [<ref_method>]"""
import glob, json, os, sys

root, tag, method = sys.argv[1:4]
ref = sys.argv[4] if len(sys.argv) > 4 else "full"


def recs(m):
    out = {}
    for p in glob.glob(os.path.join(root, "**", f"{tag}__{m}__shard*.jsonl"), recursive=True):
        for line in open(p, encoding="utf-8"):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            out.setdefault(r["qid"], []).append(r)
    return out


a, b = recs(method), recs(ref)
ok = [rs[-1] for rs in a.values() if not rs[-1].get("error")]
bad = [rs[-1] for rs in a.values() if rs[-1].get("error")]
print(f"{method}: {len(a)} questions, {len(ok)} ok, {len(bad)} still failing")
if ok:
    print(f"max peak_mem_gb of ok samples: {max(r.get('peak_mem_gb') or 0 for r in ok):.1f}")
print(f"{'qid':10} {'frames':>6} {'vtok':>6} {'atok':>6} {'peak':>6} | {ref}: {'frames':>6} {'vtok':>6} {'peak':>6}  error")
for r in sorted(bad, key=lambda r: r["qid"]):
    o = (b.get(r["qid"]) or [{}])[-1]
    print(f"{r['qid']:10} {r.get('n_frames', '-'):>6} {r.get('n_video_tokens', '-'):>6} {r.get('n_audio_tokens', '-'):>6} "
          f"{r.get('peak_mem_gb') or 0:6.1f} | {o.get('n_frames', '-'):>6} {o.get('n_video_tokens', '-'):>6} "
          f"{o.get('peak_mem_gb') or 0:6.1f}  {r['error'][:60]}")
