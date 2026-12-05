"""Reading result jsonl files and comparing methods. No torch import, so notebooks can use it on CPU."""
import glob
import json
import math
import os
import random


def qid(r):
    """Question id: WorldSense has several questions per video; ShortVid-Bench one, keyed by the video."""
    return r.get("qid") or r["video"]


def load_records(result_roots, run_tag):
    """All records of run_tag, one per (method, qid): first non-error record wins."""
    best = {}
    for root in result_roots:
        for p in sorted(glob.glob(os.path.join(root, "**", f"{run_tag}__*__shard*.jsonl"), recursive=True)):
            with open(p, encoding="utf-8") as f:
                for line in f:
                    try:
                        r = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    key = (r["method"], qid(r))
                    if key not in best or (best[key]["error"] and not r["error"]):
                        best[key] = r
    return list(best.values())


def mcnemar_exact_p(b, c):
    """Two-sided exact McNemar p-value from the discordant counts b, c."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def paired_compare(recs, base, other, n_boot=2000, seed=0):
    """Accuracy difference other - base on the questions both methods scored, with McNemar p and bootstrap CI."""
    a = {qid(r): bool(r["correct"]) for r in recs if r["method"] == base}
    o = {qid(r): bool(r["correct"]) for r in recs if r["method"] == other}
    vids = sorted(a.keys() & o.keys())
    if not vids:
        return None
    x = [a[v] for v in vids]; y = [o[v] for v in vids]
    b = sum(1 for p, q in zip(x, y) if p and not q)   # base right, other wrong
    c = sum(1 for p, q in zip(x, y) if q and not p)   # other right, base wrong
    diff = (sum(y) - sum(x)) / len(vids)
    rng = random.Random(seed)
    n = len(vids)
    boots = sorted(sum(y[j] - x[j] for j in (rng.randrange(n) for _ in range(n))) / n for _ in range(n_boot))
    return {"base": base, "other": other, "n_paired": n, "acc_base": sum(x) / n, "acc_other": sum(y) / n,
            "diff": diff, "ci95_low": boots[int(0.025 * n_boot)], "ci95_high": boots[int(0.975 * n_boot) - 1],
            "base_only_correct": b, "other_only_correct": c, "mcnemar_p": mcnemar_exact_p(b, c),
            "answer_agreement": sum(1 for v in vids if a[v] == o[v]) / n}


def summarize(recs):
    """Per-method accuracy and efficiency rows (plain dicts, so the notebook can build DataFrames)."""
    rows, by_type = [], []
    for m in sorted({r["method"] for r in recs}):
        rs = [r for r in recs if r["method"] == m]
        ok = [r for r in rs if not r["error"]]
        mean = lambda k: sum(r[k] for r in ok) / len(ok) if ok else float("nan")
        gen = sorted(r["gen_seconds"] for r in ok)
        rows.append({"method": m, "n": len(rs), "n_errors": len(rs) - len(ok),
                     "accuracy": sum(r["correct"] for r in rs) / len(rs),
                     "accuracy_no_errors": sum(r["correct"] for r in ok) / len(ok) if ok else float("nan"),
                     "retained_av_ratio": mean("retained_av_ratio"), "n_input_tokens": mean("n_input_tokens"),
                     "gen_seconds_mean": mean("gen_seconds"), "gen_seconds_median": gen[len(gen) // 2] if gen else float("nan"),
                     "peak_mem_gb_mean": mean("peak_mem_gb"), "no_audio_videos": sum(1 for r in ok if not r["has_audio"])})
        for t in sorted({r["problem_type"] for r in rs}):
            tr = [r for r in rs if r["problem_type"] == t]
            by_type.append({"method": m, "problem_type": t, "n": len(tr), "accuracy": sum(r["correct"] for r in tr) / len(tr)})
    return rows, by_type
