"""Evaluation worker: full-token Qwen2.5-Omni vs token-compression methods, one process per GPU.

Run through scripts/run_eval.py:
    python scripts/run_eval.py --config configs/<name>.json --shard 0 --num-shards 2

Every finished sample is appended to <results_dir>/<run_tag>__<method>__shard<k>.jsonl, so a
restarted run skips what is already there. Result reading and comparison live in results.py.
"""
import glob
import json
import os
import random
import sys
import time
import traceback

from omni_tokenize.compression import build_compressor
from omni_tokenize.compression.omnizip import _AV_ALIGNERS
from omni_tokenize.eval.attention_probe import question_attention, runs, window_scores
from omni_tokenize.eval.results import qid

OPTION_LETTERS = ["A", "B", "C", "D", "E", "F"]


def extract_answer(resp_text):
    """Same rule as eval/eval_shortvideobench.py, so scores stay comparable with the repo script."""
    resp_text = (resp_text or "").strip()
    for opt in OPTION_LETTERS:
        if resp_text.upper().startswith(opt):
            return opt
    return resp_text[0].upper() if resp_text else None


def result_path(results_dir, run_tag, method, shard):
    return os.path.join(results_dir, f"{run_tag}__{method}__shard{shard}.jsonl")


def done_videos(result_roots, run_tag, method):
    """Question ids (qid) already scored for (run_tag, method) in this session or in restored inputs."""
    done = set()
    for root in result_roots:
        for p in glob.glob(os.path.join(root, "**", f"{run_tag}__{method}__shard*.jsonl"), recursive=True):
            with open(p, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            r = json.loads(line)
                        except json.JSONDecodeError:
                            continue  # a line cut off by a killed session; the sample is simply redone
                        if not r.get("error"):  # failed samples are retried on the next start
                            done.add(r.get("qid", r["video"]))
    return done


def select_samples(samples, mini_test_num, shard, num_shards, videos=None):
    if videos:  # explicit list (e.g. re-running failed videos); idx stays the sample's index in the 1k set
        want = set(videos)
        picked = [(i, s) for i, s in enumerate(samples) if s["video"] in want]
    else:
        picked = list(enumerate(samples[:mini_test_num] if mini_test_num else samples))
    return [p for j, p in enumerate(picked) if j % num_shards == shard]


# ----------------------------------------------------------------------------- T4 workarounds

def segment_sdpa(q, k, v, cu_seqlens):
    """Attention restricted to each [cu[i-1], cu[i]) segment; q, k, v: (S, H, D) -> (S, H, D).

    Same result as SDPA with the dense block-diagonal (1, S, S) mask the vision encoder builds,
    without that mask: on T4 (no FlashAttention) the masked call falls back to a kernel that
    materialises H x S x S scores and runs out of memory at ~32k patches (128 frames). Segments of
    equal length are batched into one call.
    """
    import torch
    import torch.nn.functional as F
    out = torch.empty_like(q)
    cu = cu_seqlens.tolist() if hasattr(cu_seqlens, "tolist") else list(cu_seqlens)
    by_len = {}
    for a, b in zip(cu[:-1], cu[1:]):
        if b > a:
            by_len.setdefault(b - a, []).append(a)
    for length, starts in by_len.items():
        idx = torch.tensor(starts, device=q.device)[:, None] + torch.arange(length, device=q.device)  # (n, L)
        o = F.scaled_dot_product_attention(q[idx].transpose(1, 2), k[idx].transpose(1, 2), v[idx].transpose(1, 2))
        out[idx] = o.transpose(1, 2)
    return out


def patch_vision_sdpa(module):
    """Swap Qwen2_5OmniVisionSdpaAttention.forward in `module` for the segment-wise version (same math)."""
    rope = module.apply_rotary_pos_emb_vision

    def forward(self, hidden_states, cu_seqlens, rotary_pos_emb=None):
        seq_length = hidden_states.shape[0]
        q = self.q(hidden_states).reshape(seq_length, self.num_heads, -1)
        k = self.k(hidden_states).reshape(seq_length, self.num_heads, -1)
        v = self.v(hidden_states).reshape(seq_length, self.num_heads, -1)
        q = rope(q.unsqueeze(0), rotary_pos_emb).squeeze(0)
        k = rope(k.unsqueeze(0), rotary_pos_emb).squeeze(0)
        attn_output = segment_sdpa(q, k, v, cu_seqlens).reshape(seq_length, -1)
        return self.proj(attn_output)

    module.Qwen2_5OmniVisionSdpaAttention.forward = forward


def patch_audio_sdpa(module):
    """Same segment-wise attention for the audio encoder, whose sdpa path also builds a dense (1, S, S) mask
    and ran out of memory on long audio (~4k audio tokens). The OmniZip copy also returns its audio scores,
    computed exactly as before (whole sequence, unmasked); the transformers copy returns only the output."""
    import inspect
    cls = module.Qwen2_5OmniAudioSdpaAttention
    returns_scores = "return_logits" in inspect.signature(cls.forward).parameters

    def forward(self, hidden_states, cu_seqlens=None, return_logits=False, **kwargs):
        seq_length = hidden_states.shape[0]
        q = self.q_proj(hidden_states).reshape(seq_length, self.num_heads, -1)
        k = self.k_proj(hidden_states).reshape(seq_length, self.num_heads, -1)
        v = self.v_proj(hidden_states).reshape(seq_length, self.num_heads, -1)
        out = self.out_proj(segment_sdpa(q, k, v, cu_seqlens).reshape(seq_length, self.embed_dim))
        if not returns_scores:
            return out
        if not return_logits:
            return out, None, None
        q, k = q.transpose(0, 1), k.transpose(0, 1)  # [H, T, D], as the original sdpa path
        return out, module._audio_token_importance(q, k), k

    cls.forward = forward


def make_last_token_head(head):
    """lm_head that only projects the last position. Prefill otherwise builds logits for the whole sequence
    (11k tokens x 152k vocab x fp16 = 3.2 GB, the OOM of long videos in `full`); greedy generate() reads only
    logits[:, -1], so answers are unchanged."""
    import torch

    class LastTokenHead(torch.nn.Module):
        def __init__(self, head):
            super().__init__()
            self.head = head

        def forward(self, hidden_states):
            return self.head(hidden_states[:, -1:, :])

    return LastTokenHead(head)


class StageTimer:
    """CUDA-synchronised wall time and peak memory per stage of one sample (vision, audio, omnizip, LLM...).

    Hooks synchronise before and after each stage, so stages do not overlap; the peak memory of the gaps
    between stages is folded into `peak_gb` before each reset."""

    def __init__(self, torch):
        self.torch = torch
        self.reset()

    def reset(self):
        self.t, self.peak, self.n, self.peak_gb, self.llm_tokens, self.ttft_at = {}, {}, {}, 0.0, None, None

    def begin(self):
        tc = self.torch.cuda
        tc.synchronize()
        self.peak_gb = max(self.peak_gb, tc.max_memory_allocated() / 2**30)
        tc.reset_peak_memory_stats()
        return time.perf_counter()

    def end(self, name, t0):
        tc = self.torch.cuda
        tc.synchronize()
        p = tc.max_memory_allocated() / 2**30
        self.t[name] = self.t.get(name, 0.0) + time.perf_counter() - t0
        self.peak[name] = max(self.peak.get(name, 0.0), p)
        self.n[name] = self.n.get(name, 0) + 1
        self.peak_gb = max(self.peak_gb, p)

    def hook(self, module, name, llm=False):
        state = {}

        def pre(m, args, kwargs):
            if llm and self.llm_tokens is None:  # first decoder call of the sample = prefill
                x = kwargs.get("inputs_embeds")
                self.llm_tokens = int(x.shape[1]) if x is not None else None
            state["t0"] = self.begin()

        def post(m, args, kwargs, out):
            stage = ("llm_prefill" if "llm_prefill" not in self.t else "llm_decode") if llm else name
            self.end(stage, state["t0"])
            if name == "lm_head" and self.ttft_at is None:
                self.ttft_at = time.perf_counter()

        module.register_forward_pre_hook(pre, with_kwargs=True)
        module.register_forward_hook(post, with_kwargs=True)

    def record(self):
        r = {f"t_{k}": v for k, v in self.t.items()}
        r.update({f"peak_{k}_gb": v for k, v in self.peak.items()})
        r["n_decode_steps"] = self.n.get("llm_decode", 0)
        r["n_llm_tokens"] = self.llm_tokens
        return r


def read_video_pyav(ele):
    """PyAV reader with qwen-omni-utils' sampling; stands in for its torchvision fallback,
    whose torchvision.io.read_video no longer exists in the torchvision Kaggle ships."""
    import av
    import numpy as np
    import torch
    from qwen_omni_utils.v2_5 import vision_process as vp
    path = ele["video"]
    with av.open(path) as c:
        s = c.streams.video[0]
        fps = float(s.average_rate or s.guessed_rate or 30)
        total = sum(1 for p in c.demux(s) if p.size > 0)
    nframes = vp.smart_nframes(ele, total_frames=total, video_fps=fps)
    idx = torch.linspace(0, total - 1, nframes).round().long().tolist()
    want, got = set(idx), {}
    with av.open(path) as c:
        for i, f in enumerate(c.decode(video=0)):
            if i in want:
                got[i] = f.to_ndarray(format="rgb24")
            if i >= idx[-1]:
                break
    assert got, f"PyAV decoded no frames from {path}"
    have = sorted(got)
    frames = [got[j] if j in got else got[min(have, key=lambda h: abs(h - j))] for j in idx]
    video = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2)  # TCHW, like the other readers
    return video, nframes / max(total, 1e-6) * fps


def rss_gb():
    """Resident memory of this process (Linux); nan elsewhere."""
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 2**20
    except OSError:
        pass
    return float("nan")


def trim_memory():
    # Decoding 128 full-HD frames per sample leaves freed GB in glibc arenas; hand them back to the OS
    import gc
    gc.collect()
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except OSError:
        pass


def dump_mask(dump_dir, method, q, video, video_feature, video_mask, P):
    """Kept-token mask of one sample, plus the input video tokens once per video, for the redundancy analysis."""
    import re
    import torch
    safe = lambda x: re.sub(r"[^\w.-]", "_", str(x))
    os.makedirs(os.path.join(dump_dir, method), exist_ok=True)
    torch.save({"mask": video_mask.cpu(), "P": P, "video": video}, os.path.join(dump_dir, method, f"{safe(q)}.pt"))
    fp = os.path.join(dump_dir, "feat", f"{safe(video)}.pt")
    if not os.path.exists(fp):
        os.makedirs(os.path.dirname(fp), exist_ok=True)
        tmp = f"{fp}.{os.getpid()}.tmp"  # methods run in parallel on other GPUs; replace is atomic
        torch.save(video_feature.detach().cpu(), tmp)
        os.replace(tmp, fp)


def save_viz(results_dir, method, video, frames, grid_thw, video_keep, n_show=4):
    """4 frames + the kept-video-token mask (t, h/2, w/2), for the notebook's overlay plot."""
    import numpy as np
    t, h, w = (int(x) for x in grid_thw.tolist())
    keep = (np.ones(t * (h // 2) * (w // 2), bool) if video_keep is None else video_keep).reshape(t, h // 2, w // 2)
    tp = np.linspace(0, t - 1, n_show).round().astype(int)  # temporal patch index; it covers frames 2tp, 2tp+1
    imgs = frames[[min(2 * i, frames.shape[0] - 1) for i in tp]].float().clamp(0, 255).byte().permute(0, 2, 3, 1).cpu().numpy()
    os.makedirs(os.path.join(results_dir, "viz"), exist_ok=True)
    np.savez_compressed(os.path.join(results_dir, "viz", f"{method}__{video}.npz"),
                        frames=imgs, tp=tp, keep=keep[tp], grid=np.array([t, h, w]))


EXIT_HIGH_RSS = 75  # worker stopped itself between samples; the notebook restarts it and resume skips done samples


# ----------------------------------------------------------------------------- worker

def run_worker(cfg, shard, num_shards, methods):
    os.environ.setdefault("FORCE_QWENVL_VIDEO_READER", cfg["video_reader"])

    import numpy as np
    import torch
    from transformers import Qwen2_5OmniProcessor
    import transformers.models.qwen2_5_omni.modeling_qwen2_5_omni as hf_modeling
    import omni_tokenize.models.qwen2_5_omni as oz_modeling
    from qwen_omni_utils import process_mm_info
    from qwen_omni_utils.v2_5 import vision_process
    from qwen_omni_utils.v2_5.audio_process import _check_if_video_has_audio

    # Both methods get the same vision-encoder fix, so the comparison stays like for like
    for m in (hf_modeling, oz_modeling):
        patch_vision_sdpa(m)
        if cfg.get("fix_audio_sdpa"):
            patch_audio_sdpa(m)
    vision_process.VIDEO_READER_BACKENDS["torchvision"] = read_video_pyav

    random.seed(cfg["seed"]); np.random.seed(cfg["seed"]); torch.manual_seed(cfg["seed"])
    torch.cuda.manual_seed_all(cfg["seed"])

    with open(cfg["data_json"], encoding="utf-8") as f:
        samples = json.load(f)
    todo_all = select_samples(samples, cfg["mini_test_num"], shard, num_shards, cfg.get("videos"))
    viz_videos = set(cfg.get("viz_videos") or [])
    os.makedirs(cfg["results_dir"], exist_ok=True)
    processor = Qwen2_5OmniProcessor.from_pretrained(cfg["model_id"])
    dtype = "auto" if cfg["dtype"] == "auto" else getattr(torch, cfg["dtype"])  # "auto" = checkpoint dtype, as the original repo

    for method in methods:
        mcfg = cfg["methods"][method]
        done = done_videos(cfg["result_roots"], cfg["run_tag"], method)
        todo = [(i, s) for i, s in todo_all if qid(s) not in done]
        print(f"[shard{shard}] {method}: {len(todo_all) - len(todo)} done, {len(todo)} to go", flush=True)
        if not todo:
            continue

        compressor = build_compressor(mcfg)
        if compressor is not None:
            from omni_tokenize.models.qwen2_5_omni import Qwen2_5OmniForConditionalGeneration
        else:
            from transformers import Qwen2_5OmniForConditionalGeneration
        model = Qwen2_5OmniForConditionalGeneration.from_pretrained(  # a method may set its own model_id (3B / 7B in one run)
            mcfg.get("model_id", cfg["model_id"]), torch_dtype=dtype, device_map="cuda:0", attn_implementation=cfg["attn_implementation"],
        )
        if not cfg.get("keep_talker"):  # the original repo keeps the talker loaded
            model.disable_talker()  # text answers only; frees the talker/token2wav weights
        model.eval()

        if cfg.get("fix_lm_head"):
            model.thinker.lm_head = make_last_token_head(model.thinker.lm_head)
        timer = StageTimer(torch) if cfg.get("profile") else None
        if timer:
            th = model.thinker
            for mod, name in ((th.visual, "vision"), (th.audio_tower, "audio"), (th.lm_head, "lm_head")):
                timer.hook(mod, name)
            timer.hook(th.model, "llm", llm=True)

        tcfg = model.config.thinker_config
        audio_id = getattr(tcfg, "audio_token_index", None) or getattr(tcfg, "audio_token_id")
        video_id = getattr(tcfg, "video_token_index", None) or getattr(tcfg, "video_token_id")

        # Record what the compressor kept; the thinker calls it once per sample (prefill)
        last = {}
        if compressor is not None:
            def recorded(batch):
                t_oz = timer.begin() if timer else None
                embeds, mask = compressor(batch)
                if timer:
                    timer.end("omnizip", t_oz)  # stage name kept: notebooks read t_omnizip / peak_omnizip_gb
                video_mask = mask[batch.video_idx]
                last.update(kept_audio=int(mask[batch.audio_idx].sum()), kept_video=int(video_mask.sum()),
                            n_audio_scores=int(batch.audio_scores.numel()), stats=compressor.stats)
                if last.get("viz"):
                    last["video_keep"] = video_mask.cpu().numpy()
                if last.get("dump"):  # the compressor only rewrites audio rows, so these are the input video tokens
                    dump_mask(*last["dump"], batch.embeds[batch.video_idx], video_mask, batch.tokens_per_frame)
                if probe_layers:  # positions in the compressed sequence, read by the layer hooks below
                    kept = batch.input_ids[mask]
                    media = ((kept == batch.audio_token_id) | (kept == batch.video_token_id)).nonzero().flatten()
                    video = (kept == batch.video_token_id).nonzero().flatten()
                    window = runs(video)
                    last["probe"] = dict(query_idx=torch.arange(int(media.max()) + 1, len(kept), device=kept.device),
                                         video_idx=video, window=window, n_windows=int(window.max()) + 1)
                return embeds, mask
            model.thinker.token_compressor = recorded

        # Question-to-video attention per 2 s window at chosen layers (diagnostic only, outputs unchanged)
        probe_layers = cfg.get("attn_probe_layers") if compressor is not None else None
        for layer_idx in probe_layers or []:
            def probe(module, args, kwargs, layer_idx=layer_idx):
                p = last.get("probe")
                if p is None or args[0].shape[1] == 1:  # decode steps see one token
                    return
                with torch.no_grad():
                    att = question_attention(module, args[0], kwargs["position_embeddings"], p["query_idx"],
                                             oz_modeling.apply_multimodal_rotary_pos_emb, oz_modeling.repeat_kv)
                    # all question tokens (mean over heads); the last prompt token, which has read the whole question
                    # and the options, overall and per head (most heads are sink/local, a few may retrieve)
                    w, mass = window_scores(att.mean((0, 1)), p["video_idx"], p["window"], p["n_windows"])
                    heads, head_mass = window_scores(att[:, -1], p["video_idx"], p["window"], p["n_windows"])
                last.setdefault("attn_probe", {})[str(layer_idx)] = {
                    "windows": [round(x, 7) for x in w.tolist()], "video_mass": round(float(mass), 4),
                    "windows_last": [round(x, 7) for x in heads.mean(0).tolist()],
                    "video_mass_last": round(float(head_mass.mean()), 4),
                    "windows_last_heads": [[round(x, 7) for x in h] for h in heads.tolist()],
                    "video_mass_last_heads": [round(x, 4) for x in head_mass.tolist()]}
            model.thinker.model.layers[layer_idx].register_forward_pre_hook(probe, with_kwargs=True)

        out_path = result_path(cfg["results_dir"], cfg["run_tag"], method, shard)
        with open(out_path, "a", encoding="utf-8") as out:
            for n_done, (idx, s) in enumerate(todo, 1):
                last.clear()
                last["viz"] = s["video"] in viz_videos
                if cfg.get("dump_dir"):
                    last["dump"] = (cfg["dump_dir"], method, qid(s), s["video"])
                if timer:
                    timer.reset()
                rec = {"run_tag": cfg["run_tag"], "method": method, "idx": idx, "qid": qid(s), "video": s["video"],
                       "problem_type": s.get("problem_type"), "answer": s.get("answer"), "error": None}
                video_path = os.path.join(cfg["video_dir"], s["video"])
                mcq = "candidates" in s  # no candidates = open-ended (captioning): the question is the prompt, not scored here
                prompt = (f"{s['question']}\nOptions:\n" + "\n".join(s["candidates"]) +
                          "\nAnswer with the option's letter from the given choices directly.") if mcq else s["question"]
                conversation = [
                    {"role": "system", "content": [{"type": "text", "text": cfg["system_prompt"]}]},
                    {"role": "user", "content": [
                        {"type": "video", "video": video_path, "fps": cfg["fps"],
                         "max_frames": mcfg.get("max_frames", cfg["max_frames"]),
                         "max_pixels": mcfg.get("video_max_pixels", cfg["video_max_pixels"]),
                         # total_pixels caps the whole video (~/784 tokens): past it qwen_omni_utils shrinks every
                         # frame, down to min_pixels, whose default equals our max_pixels and would block that
                         **{k: mcfg[k] for k in ("total_pixels", "min_pixels") if k in mcfg}},
                        {"type": "text", "text": prompt},
                    ]},
                ]
                try:
                    t0 = time.time()
                    use_audio = _check_if_video_has_audio(video_path)
                    text = processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
                    audios, images, videos = process_mm_info(conversation, use_audio_in_video=use_audio)
                    t_read = time.time()
                    # The Omni processor upscales every frame to >= 128*28*28 px (its default min_pixels): that is how
                    # 300-frame runs reach 144 tokens per frame pair. Keep it while the upscaled video still fits
                    # total_pixels, so those videos get the same input; turn it off past that, or the budget is undone.
                    h, w = vision_process.smart_resize(*videos[0].shape[-2:], min_pixels=128 * 28 * 28, max_pixels=768 * 28 * 28)
                    over = "total_pixels" in mcfg and len(videos[0]) // 2 * (h // 28) * (w // 28) > mcfg["total_pixels"] / 784
                    px = {"min_pixels": mcfg["min_pixels"], "max_pixels": mcfg.get("video_max_pixels", cfg["video_max_pixels"])} \
                        if over and "min_pixels" in mcfg else {}
                    inputs = processor(text=text, audio=audios, images=images, videos=videos, return_tensors="pt",
                                       padding=True, use_audio_in_video=use_audio, **px)
                    t_proc = time.time()
                    inputs = inputs.to(model.device).to(model.dtype)
                    torch.cuda.synchronize()
                    rec.update(t_read_decode=t_read - t0, t_processor=t_proc - t_read, t_to_gpu=time.time() - t_proc)
                    ids = inputs["input_ids"]
                    n_audio = int((ids == audio_id).sum()); n_video = int((ids == video_id).sum())
                    # recorded before generate() so a failed sample still says what it was
                    rec.update(has_audio=use_audio, n_frames=int(videos[0].shape[0]), n_input_tokens=int(ids.shape[1]),
                               n_audio_tokens=n_audio, n_video_tokens=n_video)
                    # a missing min_pixels or a stale config/process silently keeps full-size frames
                    if "total_pixels" in mcfg and n_video > mcfg["total_pixels"] / 784 * 1.05:
                        raise RuntimeError(f"{n_video} video tokens exceed total_pixels {mcfg['total_pixels']} (~{mcfg['total_pixels'] // 784})")
                    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
                    t1 = time.time()
                    g0 = time.perf_counter()  # same clock as StageTimer.ttft_at
                    with torch.no_grad():
                        out_ids = model.generate(
                            **inputs, use_audio_in_video=use_audio, return_audio=False,
                            thinker_do_sample=False, thinker_max_new_tokens=cfg["max_new_tokens"],
                            eos_token_id=processor.tokenizer.eos_token_id, pad_token_id=processor.tokenizer.pad_token_id,
                        )
                    torch.cuda.synchronize()
                    t2 = time.time()
                    resp = processor.batch_decode(out_ids[:, ids.shape[1]:], skip_special_tokens=True,
                                                  clean_up_tokenization_spaces=False)[0].strip()
                    pred = extract_answer(resp) if mcq else None
                    kept_a = last.get("kept_audio", n_audio); kept_v = last.get("kept_video", n_video)
                    rec.update(
                        pred=pred, correct=pred == s["answer"] if mcq else None, response=resp, kept_audio=kept_a, kept_video=kept_v,
                        retained_av_ratio=(kept_a + kept_v) / max(n_audio + n_video, 1),
                        n_audio_scores=last.get("n_audio_scores"), **last.get("stats", {}),
                        attn_probe=last.get("attn_probe"),
                        n_new_tokens=int(out_ids.shape[1] - ids.shape[1]),
                        prep_seconds=t1 - t0, gen_seconds=t2 - t1,
                        peak_mem_gb=max(torch.cuda.max_memory_allocated() / 2**30, timer.peak_gb if timer else 0),
                    )
                    if timer:
                        rec.update(timer.record(), ttft_seconds=timer.ttft_at - g0 if timer.ttft_at else None)
                    if last["viz"]:
                        save_viz(cfg["results_dir"], method, s["video"], videos[0], inputs["video_grid_thw"][0],
                                 last.get("video_keep"))
                except Exception as e:  # one bad video must not stop the shard; it is scored as wrong
                    rec.update(pred=None, correct=False, response=None,
                               error=f"{type(e).__name__}: {e}".splitlines()[0][:500],
                               traceback=traceback.format_exc()[-4000:],
                               peak_mem_gb=max(torch.cuda.max_memory_allocated() / 2**30, timer.peak_gb if timer else 0))
                    if timer:
                        rec.update(timer.record())  # stages reached before the failure
                    traceback.print_exc()
                    torch.cuda.empty_cache()
                inputs = out_ids = audios = images = videos = None
                trim_memory()
                rec["rss_gb"] = rss_gb()
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                out.flush(); os.fsync(out.fileno())
                if n_done % 10 == 0 or n_done == len(todo):
                    print(f"[shard{shard}] {method}: {n_done}/{len(todo)} rss={rec['rss_gb']:.1f}GB", flush=True)
                if rec["rss_gb"] > cfg.get("max_rss_gb", float("inf")):
                    print(f"[shard{shard}] rss {rec['rss_gb']:.1f}GB > {cfg['max_rss_gb']}GB, exiting for a restart", flush=True)
                    sys.exit(EXIT_HIGH_RSS)

        # Free this model before the next method loads one: `th`/`mod` (profiling hooks), the last `ids`, and the cached
        # AV_Aligner (it shares layer-0 modules) would otherwise keep ~7 GB of it on the GPU
        model = th = mod = ids = None
        _AV_ALIGNERS.clear()
        import gc
        gc.collect()
        torch.cuda.empty_cache()
        print(f"[shard{shard}] {method}: done, GPU still allocated {torch.cuda.memory_allocated() / 2**30:.2f} GB",
              flush=True)
