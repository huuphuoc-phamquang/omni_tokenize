"""Per-window video token selectors for OmniZip.

Every selector has the signature
    select(video_feature [T*P, D], audio_feature [n, D], num_tokens_per_frame, merging_ratio, aligner, state, **params)
    -> bool mask [T*P]
where merging_ratio is the share of each frame to drop, aligner the AV_Aligner sharing a frozen LLM layer and
state the SampleState of the current compression call. **params are the method's config keys.
"""
import torch

from omni_tokenize.compression.av_aligner import SoftKMeansClustering


def av_aligner_select(video_feature, audio_feature, num_tokens_per_frame, merging_ratio, aligner, state):
    """Per-frame top-k of the AV_Aligner score (audio-to-patch attention through a frozen LLM layer's q/k)."""
    num_frames = video_feature.shape[0] // num_tokens_per_frame
    mask = torch.zeros(video_feature.shape[0], dtype=torch.bool, device=video_feature.device)
    num_keep = int(num_tokens_per_frame * (1.0 - merging_ratio))

    if num_frames == 0 or num_keep >= num_tokens_per_frame:
        mask[: num_frames * num_tokens_per_frame] = True
        return mask

    frames = video_feature[: num_frames * num_tokens_per_frame].reshape(num_frames, num_tokens_per_frame, -1)
    aud = audio_feature.to(frames.dtype).unsqueeze(0).expand(num_frames, -1, -1)

    with torch.no_grad():
        scores = aligner.token_scores(aud, frames)  # [T, tokens_per_frame]

    keep_idx = scores.topk(num_keep, dim=1).indices
    offsets = torch.arange(num_frames, device=mask.device).unsqueeze(1) * num_tokens_per_frame
    mask[(keep_idx + offsets).reshape(-1)] = True
    return mask


def omnizip_istm(video_feature: torch.Tensor, num_tokens_per_frame: int, merging_ratio: float):
    """OmniZip paper's ISTC: DPC-KNN on even frames, least-similar-to-previous-frame tokens on odd frames."""
    num_frames = video_feature.shape[0] // num_tokens_per_frame
    mask = torch.zeros(video_feature.shape[0], dtype=torch.bool, device=video_feature.device)

    def dpcknn(tokens, keep_rate=0.5, k=5):
        N = tokens.shape[0]
        num_keep = int(N * keep_rate)
        if num_keep >= N:
            return torch.arange(N, device=tokens.device)
        k = min(k, N - 1)
        with torch.no_grad():
            normed = torch.nn.functional.normalize(tokens, dim=1)
            dist = 1 - torch.mm(normed, normed.T)
            dist.fill_diagonal_(float('inf'))

            # ρ: local density via KNN
            knn_dist, _ = torch.topk(dist, k, dim=1, largest=False)
            rho = torch.exp(-knn_dist.mean(dim=1))

            # δ: distance to nearest higher-density point
            higher_mask = rho.unsqueeze(0) > rho.unsqueeze(1)  # [i,j]: rho[j] > rho[i]
            delta_dist = dist.clone()
            delta_dist[~higher_mask] = float('inf')
            delta = delta_dist.min(dim=1).values

            # Highest density point: δ = max distance to any other point
            is_peak = delta.isinf()
            if is_peak.any():
                finite_dist = dist.clone()
                finite_dist.fill_diagonal_(0)
                delta[is_peak] = finite_dist[is_peak].max(dim=1).values

            score = delta * rho
            selected = torch.topk(score, num_keep).indices
        return selected

    keep_ratio = 1.0 - merging_ratio

    for t in range(num_frames):
        start_idx = t * num_tokens_per_frame
        end_idx = (t + 1) * num_tokens_per_frame
        tokens = video_feature[start_idx:end_idx]

        if t % 2 == 0:
            spatial_keep_rate = keep_ratio
            num_keep = int(num_tokens_per_frame * spatial_keep_rate)
            if num_keep < num_tokens_per_frame:
                keep_idx = dpcknn(tokens, keep_rate=spatial_keep_rate, k=5)
            else:
                keep_idx = torch.arange(num_tokens_per_frame, device=tokens.device)
            mask[start_idx + keep_idx] = True
        else:
            prev_tokens = video_feature[(t - 1) * num_tokens_per_frame : t * num_tokens_per_frame]
            prev_norm = torch.nn.functional.normalize(prev_tokens, p=2, dim=1)
            curr_norm = torch.nn.functional.normalize(tokens, p=2, dim=1)
            
            similarity = torch.nn.functional.cosine_similarity(curr_norm, prev_norm, dim=1)
            num_keep = int(num_tokens_per_frame * keep_ratio)
            
            if num_keep < num_tokens_per_frame:
                keep_idx = similarity.topk(num_keep, largest=False).indices
            else:
                keep_idx = torch.arange(num_tokens_per_frame, device=tokens.device)
            mask[start_idx + keep_idx] = True

    return mask

def mmr_select(scores, feats, k, lam):
    """Greedy MMR in every frame at once: scores [T, P], feats [T, P, D] -> kept indices [T, k].

    i* = argmax_{i not in S} lam * s_i - (1 - lam) * max_{j in S} cos(x_i, x_j), with s min-max normalised per frame
    (scores and cosines on one scale). lam = 1 is the plain per-frame top-k of the score.
    """
    s = scores.float()
    lo, hi = s.amin(1, keepdim=True), s.amax(1, keepdim=True)
    s = (s - lo) / (hi - lo).clamp_min(1e-6)
    x = torch.nn.functional.normalize(feats.float(), dim=-1)
    sim = x @ x.transpose(1, 2)                      # [T, P, P]
    T = s.shape[0]
    rows = torch.arange(T, device=s.device)
    maxsim = torch.full_like(s, -1.0)               # empty S: same penalty for every token, so step 1 = argmax s
    picked = torch.zeros_like(s, dtype=torch.bool)
    out = torch.empty(T, k, dtype=torch.long, device=s.device)
    for step in range(k):
        gain = (lam * s - (1 - lam) * maxsim).masked_fill(picked, float("-inf"))
        i = gain.argmax(1)
        out[:, step] = i
        picked[rows, i] = True
        maxsim = torch.maximum(maxsim, sim[rows, :, i])
    return out


def av_align_mmr_select(video_feature, audio_feature, num_tokens_per_frame, merging_ratio, aligner, state, mmr_lambda=0.5):
    """av_aligner_select with its per-frame top-k replaced by MMR over the same AV_Aligner scores."""
    P = num_tokens_per_frame
    T = video_feature.shape[0] // P
    mask = torch.zeros(video_feature.shape[0], dtype=torch.bool, device=video_feature.device)
    k = int(P * (1.0 - merging_ratio))
    if T == 0 or k >= P:
        mask[: T * P] = True
        return mask
    frames = video_feature[: T * P].reshape(T, P, -1)
    aud = audio_feature.to(frames.dtype).unsqueeze(0).expand(T, -1, -1)
    with torch.no_grad():
        scores = aligner.token_scores(aud, frames)  # [T, P]
        keep = mmr_select(scores, frames, k, mmr_lambda)
    mask[(keep + torch.arange(T, device=mask.device)[:, None] * P).reshape(-1)] = True
    return mask


def dpc_scores(frames, k=5):
    """DPC-KNN score rho * delta [T, P] (ISTM's even-frame rule, batched over frames): high = a density peak, a token
    that stands for its neighbourhood and is far from any denser token, so a cluster's top tokens are spread out."""
    x = torch.nn.functional.normalize(frames.float(), dim=-1)
    dist = 1 - x @ x.transpose(1, 2)                                        # [T, P, P]
    dist.diagonal(dim1=1, dim2=2).fill_(float("inf"))
    rho = torch.exp(-dist.topk(min(k, dist.shape[1] - 1), dim=2, largest=False).values.mean(2))
    delta = dist.masked_fill(rho[:, None, :] <= rho[:, :, None], float("inf")).amin(2)  # to the nearest denser token
    top = dist.masked_fill(dist.isinf(), 0).amax(2)                         # densest token: its farthest distance
    return rho * torch.where(delta.isinf(), top, delta)


def frame_scores(aligner, aud, frames, mode):
    """Token scores [T, P]: AV_Aligner (None), uniform noise seeded by the run's torch seed ("random", the ablation
    that checks whether the audio guidance matters at all) or DPC-KNN density peaks ("dpc", video only)."""
    if mode == "random":
        return torch.rand(frames.shape[:2], device=frames.device)
    if mode == "dpc":
        return dpc_scores(frames)
    if mode is None:
        return aligner.token_scores(aud, frames).float()
    raise ValueError(f"unknown scores {mode!r}: use None, 'random' or 'dpc'")


def av_temporal_select(video_feature, audio_feature, num_tokens_per_frame, merging_ratio, aligner, state,
                       pool_factor=2.0, scores=None):
    """AV_Aligner top-k, but in frame t>0 only among the pool_factor*k tokens least similar to the same position in
    frame t-1 (ISTM's temporal rule). pool_factor = 1: that rule alone; >= P/k: plain AV_Aligner top-k."""
    P = num_tokens_per_frame
    T = video_feature.shape[0] // P
    mask = torch.zeros(video_feature.shape[0], dtype=torch.bool, device=video_feature.device)
    k = int(P * (1.0 - merging_ratio))
    if T == 0 or k >= P:
        mask[: T * P] = True
        return mask
    frames = video_feature[: T * P].reshape(T, P, -1)
    aud = audio_feature.to(frames.dtype).unsqueeze(0).expand(T, -1, -1)
    with torch.no_grad():
        scores = frame_scores(aligner, aud, frames, scores)  # [T, P]
        m = min(P, max(k, round(pool_factor * k)))
        if T > 1 and m < P:
            x = torch.nn.functional.normalize(frames.float(), dim=-1)
            sim = (x[1:] * x[:-1]).sum(-1)  # [T-1, P]: cos with the same position one frame earlier
            pool = sim.topk(m, dim=1, largest=False).indices
            scores[1:] += torch.full_like(sim, float("-inf")).scatter(1, pool, 0.0)
        keep = scores.topk(k, dim=1).indices
    mask[(keep + torch.arange(T, device=mask.device)[:, None] * P).reshape(-1)] = True
    return mask


def cluster_quota_topk(scores, labels, k, K):
    """Per row: split k over clusters in proportion to each cluster's eligible (finite-score) tokens, largest
    remainder rounding, then keep each cluster's top-scored tokens. scores [T, P] (-inf = not eligible), labels [T, P]
    -> kept indices [T, k]. Needs >= k eligible tokens per row."""
    F = torch.nn.functional
    order = scores.argsort(dim=1, descending=True)                       # ineligible (-inf) tokens sort last
    lab = labels.gather(1, order)
    elig = scores.gather(1, order) > float("-inf")
    oh = F.one_hot(lab, K)                                               # [T, P, K]
    rank = (oh.cumsum(1) * oh).sum(-1) - 1                               # rank of each token inside its cluster
    n = (oh * elig[..., None]).sum(1).float()                            # [T, K] eligible tokens per cluster
    exact = k * n / n.sum(1, keepdim=True)
    q = exact.floor()
    rem = k - q.sum(1, keepdim=True)
    q = q + ((exact - q).argsort(1, descending=True).argsort(1) < rem).float()
    keep = elig & (rank < q.gather(1, lab).long())
    return order[keep].reshape(scores.shape[0], k)


def av_temporal_cluster_select(video_feature, audio_feature, num_tokens_per_frame, merging_ratio, aligner, state,
                               pool_factor=1.5, quota_clusters=5, scores=None):
    """av_temporal_select, but the per-frame top-k is split over quota_clusters soft k-means clusters of the frame
    (quota by cluster size), so the kept tokens cover every region instead of piling on the best-matching one."""
    P = num_tokens_per_frame
    T = video_feature.shape[0] // P
    mask = torch.zeros(video_feature.shape[0], dtype=torch.bool, device=video_feature.device)
    k = int(P * (1.0 - merging_ratio))
    if T == 0 or k >= P:
        mask[: T * P] = True
        return mask
    frames = video_feature[: T * P].reshape(T, P, -1)
    aud = audio_feature.to(frames.dtype).unsqueeze(0).expand(T, -1, -1)
    with torch.no_grad():
        scores = frame_scores(aligner, aud, frames, scores)  # [T, P]
        m = min(P, max(k, round(pool_factor * k)))
        if T > 1 and m < P:
            x = torch.nn.functional.normalize(frames.float(), dim=-1)
            sim = (x[1:] * x[:-1]).sum(-1)
            pool = sim.topk(m, dim=1, largest=False).indices
            scores[1:] += torch.full_like(sim, float("-inf")).scatter(1, pool, 0.0)
        K = min(quota_clusters, P)
        labels = SoftKMeansClustering(K)(frames)[1].argmax(-1)  # [T, P]
        keep = cluster_quota_topk(scores, labels, k, K)
    mask[(keep + torch.arange(T, device=mask.device)[:, None] * P).reshape(-1)] = True
    return mask


def gcs_gate(frames, audio_feature, s, tau, slope, hist, window=3, temp=0.1):
    """Gate g in [0, 1] for one group: sigmoid((sync - tau) / slope) * (1 - normalized entropy of the AV map).
    sync = CKA(V, A) minus its mean over time-rolled A: with few frames in a 3584-d space raw CKA is ~1 even for
    unrelated audio, so only the excess over misaligned audio says audio and video move together.
    V: frame-mean video, A: the group's audio split into T equal time chunks (chunk means), stacked over this group and
    the previous window-1 groups of the sample (hist, mutated): one OmniZip group is a 2 s chunk, only ~2 frames.
    s: min-max scores [T, P]."""
    T, P = s.shape
    if audio_feature.shape[0] >= T:
        # shortcut: audio split evenly over the group's frames, assumes kept audio tokens are spread evenly in time
        hist.append((frames.float().mean(1), torch.stack([c.float().mean(0) for c in audio_feature.tensor_split(T)])))
    del hist[:-window]
    if sum(v.shape[0] for v, _ in hist) < 3:
        return 0.0
    V = torch.cat([v for v, _ in hist]); A = torch.cat([a for _, a in hist])
    KV = (lambda X: X @ X.T)(V - V.mean(0))  # sample-space Gram: CKA = <KV, KA> / (|KV| |KA|)
    cka = lambda A_: (lambda X: (KV * (X @ X.T)).sum() / (KV.norm() * (X @ X.T).norm()).clamp_min(1e-12))(A_ - A_.mean(0))
    sync = cka(A) - torch.stack([cka(A.roll(r, 0)) for r in range(1, V.shape[0])]).mean()
    p = (s / temp).softmax(1)
    h = (-(p * p.clamp_min(1e-12).log()).sum(1) / torch.log(torch.tensor(float(P)))).mean()
    return float(torch.sigmoid((sync - tau) / slope) * (1 - h))


def gcs_select(video_feature, audio_feature, num_tokens_per_frame, merging_ratio, aligner, state,
               pool_factor=1.5, quota_clusters=10, gate="auto", tau=0.2, slope=0.05, prior="random"):
    """Gated Complement Selection: av_temporal_cluster's pool + cluster quota, ranked inside each cluster by
    -g * AV score + (1 - g) * u. g = 0 ignores audio (u alone), g = 1 keeps the patches audio explains least.
    gate: "auto" (gcs_gate) or a fixed number. prior u: "random" or "grid" (golden-ratio order, evenly spread).
    The gate history spans the groups of one sample (state.cache); each group's g goes to state.stats["gcs_g"]."""
    P = num_tokens_per_frame
    T = video_feature.shape[0] // P
    mask = torch.zeros(video_feature.shape[0], dtype=torch.bool, device=video_feature.device)
    k = int(P * (1.0 - merging_ratio))
    if T == 0 or k >= P:
        mask[: T * P] = True
        return mask
    frames = video_feature[: T * P].reshape(T, P, -1)
    with torch.no_grad():
        u = (torch.rand(T, P, device=frames.device) if prior == "random" else
             (1 - (torch.arange(P, device=frames.device) * 0.6180339887) % 1).expand(T, P))
        g = 0.0 if gate != "auto" and float(gate) == 0 else None
        if g is None:  # AV scores only when audio can matter, so gate 0 costs nothing extra
            aud = audio_feature.to(frames.dtype).unsqueeze(0).expand(T, -1, -1)
            s = aligner.token_scores(aud, frames).float()
            lo, hi = s.amin(1, keepdim=True), s.amax(1, keepdim=True)
            s = (s - lo) / (hi - lo).clamp_min(1e-6)
            g = gcs_gate(frames, audio_feature, s, tau, slope, state.cache.setdefault("gcs_hist", [])) if gate == "auto" else float(gate)
        scores = (1 - g) * u + (-g * s if g else 0)
        m = min(P, max(k, round(pool_factor * k)))
        if T > 1 and m < P:
            x = torch.nn.functional.normalize(frames.float(), dim=-1)
            sim = (x[1:] * x[:-1]).sum(-1)
            pool = sim.topk(m, dim=1, largest=False).indices
            scores[1:] += torch.full_like(sim, float("-inf")).scatter(1, pool, 0.0)
        K = min(quota_clusters, P)
        labels = SoftKMeansClustering(K)(frames)[1].argmax(-1)
        keep = cluster_quota_topk(scores, labels, k, K)
    mask[(keep + torch.arange(T, device=mask.device)[:, None] * P).reshape(-1)] = True
    state.stats.setdefault("gcs_g", []).append(round(g, 4))  # per-group gate, to check it actually varies
    return mask


def istm_select(video_feature, audio_feature, num_tokens_per_frame, merging_ratio, aligner, state):
    return omnizip_istm(video_feature, num_tokens_per_frame, merging_ratio)


# "video_compressor" in a method config -> selector
SELECTORS = {
    "av_aligner": av_aligner_select,
    "istm": istm_select,
    "av_aligner_mmr": av_align_mmr_select,
    "av_temporal": av_temporal_select,
    "av_temporal_cluster": av_temporal_cluster_select,
    "gcs": gcs_select,
}
