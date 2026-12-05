import inspect
import torch
from typing import Dict, List, Tuple, Optional

from .av_aligner import AV_Aligner
from .base import SampleState, TokenBatch
from .video_selectors import SELECTORS, omnizip_istm

def omnizip_audio_attn(
    audio_feature: torch.Tensor,
    video_feature: Optional[torch.Tensor],
    attn_logits: torch.Tensor,
    merging_ratio: float = 0.5,
    contextual_ratio: float = 0.03,
    g: int = 3,
) -> Tuple[torch.Tensor, Dict[int, List[int]]]:
    device = attn_logits.device
    def to_seq(x):
        if x is None:
            return None
        return x.mean(0) if x.dim() == 3 else x

    a = to_seq(audio_feature).to(device)
    v = to_seq(video_feature).to(device) if video_feature is not None else None
    N = a.size(0)
    if N == 0:
        return torch.zeros(0, dtype=torch.bool, device=device), {}

    keep_mask = torch.zeros(N, dtype=torch.bool, device=device)
    dominant_num = int(max(0, min(N, round((1.0 - merging_ratio) * N))))
    if dominant_num > 0:
        _, topk = torch.topk(attn_logits, dominant_num)
        keep_mask[topk] = True

    all_idx = torch.arange(N, device=device)
    remaining = all_idx[~keep_mask]
    contextual_num = int(max(0, round(contextual_ratio * N)))
    merge_plan: Dict[int, List[int]] = {}

    if remaining.numel() > 0 and contextual_num > 0 and g > 0:
        contextual_num = min(contextual_num, remaining.numel())
        step = max(1, remaining.numel() // contextual_num)
        init_pos = torch.arange(0, remaining.numel(), step, device=device)[:contextual_num]
        anchors = remaining[init_pos]
        keep_mask[anchors] = True

        rem_local_mask = torch.ones(remaining.numel(), dtype=torch.bool, device=device)
        rem_local_mask[init_pos] = False
        pool_global = remaining[torch.arange(remaining.numel(), device=device)[rem_local_mask]]

        if pool_global.numel() > 0 and g > 0:
            a_norm = a / (a.norm(dim=-1, keepdim=True) + 1e-6)
            sim_aa = a_norm[pool_global] @ a_norm[anchors].T
            assign = sim_aa.argmax(dim=1)
            
            if v is not None and v.numel() > 0:
                v_norm = v / (v.norm(dim=-1, keepdim=True) + 1e-6)
                sim_av = a_norm[pool_global] @ v_norm.T
                scores = sim_av.max(dim=1).values
            else:
                scores = sim_aa.max(dim=1).values
                
            C = anchors.numel()
            for c in range(C):
                mask_c = (assign == c)
                cand = pool_global[mask_c]
                if cand.numel() == 0:
                    merge_plan[int(anchors[c].item())] = []
                    continue
                scores_c = scores[mask_c]
                topg = min(g, cand.numel())
                _, sel = torch.topk(scores_c, topg, largest=True)
                chosen = cand[sel].tolist()
                merge_plan[int(anchors[c].item())] = chosen

    return keep_mask, merge_plan


_AV_ALIGNERS: Dict[Tuple, AV_Aligner] = {}


def get_av_aligner(
    dim: int, device, dtype, num_heads: int = 1, num_clusters: int = 5, attn_layer: Optional[torch.nn.Module] = None
) -> AV_Aligner:
    key = (dim, str(device), dtype, num_heads, num_clusters, id(attn_layer))
    if key not in _AV_ALIGNERS:
        aligner = AV_Aligner(dim, num_heads=num_heads, num_clusters=num_clusters).to(device=device, dtype=dtype).eval()
        if attn_layer is not None:
            # Share the LLM layer's frozen q/k/v instead of the randomly initialised ones
            aligner.load_attention(attn_layer)
        _AV_ALIGNERS[key] = aligner
    return _AV_ALIGNERS[key]


class OmniZip:
    """OmniZip (arXiv 2511.14582): keep salient audio tokens (+ anchors that absorb similar dropped ones), give
    each 2 s window a video drop ratio from how much of its audio survived, then pick video tokens per window
    with a pluggable selector ("video_compressor" in the method config; see video_selectors.SELECTORS).

    rho_audio / rho_video: share of audio / video tokens to drop. video_drop_range: (min, max) drop ratio of one
    window's video; the paper's (0.35, 0.75) caps the drop at 75%, so deeper budgets need a higher max.
    aligner_layer: decoder layer whose frozen
    q/k the AV_Aligner borrows. **selector_params: extra config keys of the chosen selector.
    """

    def __init__(self, rho_audio=0.3, rho_video=0.6, g=3, contextual_ratio=0.05, aligner_layer=0, video_drop_range=(0.35, 0.75),
                 video_compressor="av_aligner", **selector_params):
        self.rho_audio, self.rho_video, self.g, self.contextual_ratio = rho_audio, rho_video, g, contextual_ratio
        self.aligner_layer = aligner_layer
        self.video_drop_range = tuple(video_drop_range)
        if video_compressor not in SELECTORS:
            raise ValueError(f"unknown video_compressor {video_compressor!r}; known: {sorted(SELECTORS)}")
        self.select = SELECTORS[video_compressor]
        inspect.signature(self.select).bind_partial(**selector_params)  # a misspelt config key fails here, not mid-run
        self.selector_params = selector_params
        self.stats = {}  # of the last call (one call per prefill = per sample)

    def __call__(self, batch: TokenBatch):
        state = SampleState()
        embeds, mask = self._compress(batch, state)
        self.stats = state.stats
        return embeds, mask

    def _compress(self, batch: TokenBatch, state: SampleState):
        merging_ratio_audio, merging_ratio_v, contextual_ratio, g = self.rho_audio, self.rho_video, self.contextual_ratio, self.g
        flat_embeds = batch.embeds
        device = flat_embeds.device
        D = flat_embeds.shape[-1]
        video_indices = batch.video_idx
        audio_indices = batch.audio_idx
        video_feature = flat_embeds[video_indices]
        audio_feature = flat_embeds[audio_indices]
        video_token_per_frame = batch.tokens_per_frame
        num_video_tokens = video_feature.shape[0]
        attn_logits = batch.audio_scores

        audio_mask, merge_plan = omnizip_audio_attn(
            audio_feature=audio_feature,
            video_feature=video_feature,
            attn_logits=attn_logits,
            merging_ratio=merging_ratio_audio,
            contextual_ratio=contextual_ratio,
            g=g,
        )

        if g > 0 and len(merge_plan) > 0:
            a_norm = audio_feature / (audio_feature.norm(dim=-1, keepdim=True) + 1e-6)
            v_norm = (
                video_feature / (video_feature.norm(dim=-1, keepdim=True) + 1e-6)
                if video_feature.numel() > 0 else None
            )
            for anchor_rel_idx, merge_rel_list in merge_plan.items():
                if not merge_rel_list:
                    continue
                merge_rel = torch.tensor(merge_rel_list, device=device, dtype=torch.long)
                if v_norm is not None:
                    scores = (a_norm[merge_rel] @ v_norm.T).max(dim=1).values
                else:
                    scores = (a_norm[merge_rel] @ a_norm[anchor_rel_idx].unsqueeze(-1)).squeeze(-1)
                w = torch.softmax(scores, dim=0)
                anchor_vec = audio_feature[anchor_rel_idx]
                merged_vec = (audio_feature[merge_rel] * w.unsqueeze(-1)).sum(dim=0)
                new_anchor = (anchor_vec + merged_vec) / (1.0 + w.sum())
                anchor_global_idx = audio_indices[anchor_rel_idx]
                flat_embeds[anchor_global_idx] = new_anchor

        # Detect time chunks from input_ids interleaving pattern
        def detect_token_chunks(indices):
            """Split sorted token indices into consecutive runs (time chunks)."""
            if indices.numel() == 0:
                return []
            diffs = indices[1:] - indices[:-1]
            boundaries = (diffs > 1).nonzero(as_tuple=True)[0] + 1
            chunks = []
            prev = 0
            for b in boundaries.cpu().tolist():
                chunks.append((prev, b))
                prev = b
            chunks.append((prev, indices.numel()))
            return chunks

        video_chunks = detect_token_chunks(video_indices)
        audio_chunks = detect_token_chunks(audio_indices)

        num_video_chunks = len(video_chunks)
        num_audio_chunks = len(audio_chunks)
        num_guided = min(num_video_chunks, num_audio_chunks)

        # Audio retention for guided groups (where audio exists)
        audio_group_retention = []
        for i in range(num_guided):
            a_start, a_end = audio_chunks[i]
            group_mask = audio_mask[a_start:a_end]
            ratio = group_mask.float().mean().item() if group_mask.numel() > 0 else 0.0
            audio_group_retention.append(ratio)

        min_ratio, max_ratio = self.video_drop_range
        base_vs_guided = [
            max(min_ratio, min(max_ratio, max_ratio + (min_ratio - max_ratio) * ret))
            for ret in audio_group_retention
        ]

        # Budget normalization: guided groups share the guided portion of the budget
        guided_video_tokens = sum(video_chunks[i][1] - video_chunks[i][0] for i in range(num_guided))
        unguided_video_tokens = sum(
            video_chunks[i][1] - video_chunks[i][0] for i in range(num_guided, num_video_chunks)
        )
        target_discard_tokens = merging_ratio_v * num_video_tokens
        unguided_discard = merging_ratio_v * unguided_video_tokens
        guided_target_discard = target_discard_tokens - unguided_discard

        adjusted_vs_guided = base_vs_guided.copy()
        if num_guided > 2 and guided_video_tokens > 0:
            guided_group_sizes = [video_chunks[i][1] - video_chunks[i][0] for i in range(num_guided)]
            base_guided_discard = sum(
                base_vs_guided[i] * guided_group_sizes[i] for i in range(num_guided)
            )

            if abs(base_guided_discard - guided_target_discard) > 1e-3 and base_guided_discard > 0:
                min_idx = base_vs_guided.index(min(base_vs_guided))
                max_idx = base_vs_guided.index(max(base_vs_guided))
                min_val, max_val = base_vs_guided[min_idx], base_vs_guided[max_idx]
                other_indices = [i for i in range(num_guided) if i != min_idx and i != max_idx]
                other_discard = sum(base_vs_guided[i] * guided_group_sizes[i] for i in other_indices)

                if other_indices and other_discard > 0:
                    fixed_discard = min_val * guided_group_sizes[min_idx] + max_val * guided_group_sizes[max_idx]
                    remain_target = guided_target_discard - fixed_discard
                    scaling = remain_target / other_discard
                    for i in other_indices:
                        v_new = base_vs_guided[i] * scaling
                        adjusted_vs_guided[i] = max(min_ratio, min(max_ratio, v_new))

                    actual_discard = sum(
                        adjusted_vs_guided[i] * guided_group_sizes[i] for i in range(num_guided)
                    )
                    diff = guided_target_discard - actual_discard
                    if abs(diff) > 1e-3:
                        total_other_size = sum(guided_group_sizes[i] for i in other_indices)
                        if total_other_size > 0:
                            adj_per_token = diff / total_other_size
                            for i in other_indices:
                                adjusted_vs_guided[i] = max(
                                    min_ratio, min(max_ratio, adjusted_vs_guided[i] + adj_per_token)
                                )

        # Pick each chunk's video tokens with the configured selector
        aligner = get_av_aligner(D, device, flat_embeds.dtype, attn_layer=batch.llm_layers[self.aligner_layer])
        video_group_masks = []
        for i in range(num_video_chunks):
            v_start, v_end = video_chunks[i]
            group_feat = video_feature[v_start:v_end]

            num_frames_in_group = group_feat.shape[0] // video_token_per_frame
            if num_frames_in_group == 0:
                video_group_masks.append(torch.ones(group_feat.shape[0], dtype=torch.bool, device=device))
                continue

            if i < num_guided:
                ratio = adjusted_vs_guided[i]
                # Guide with the audio tokens kept in the aligned chunk (all of them if none were kept)
                a_start, a_end = audio_chunks[i]
                group_audio = audio_feature[a_start:a_end]
                kept_audio = group_audio[audio_mask[a_start:a_end]]
                group_audio = kept_audio if kept_audio.shape[0] > 0 else group_audio
            else:
                ratio = merging_ratio_v
                group_audio = audio_feature

            if group_audio.shape[0] == 0:
                group_mask = omnizip_istm(
                    group_feat,
                    num_tokens_per_frame=video_token_per_frame,
                    merging_ratio=ratio,
                )
            else:
                group_mask = self.select(group_feat, group_audio, video_token_per_frame, ratio, aligner, state,
                                         **self.selector_params)
            video_group_masks.append(group_mask)

        video_mask = torch.cat(video_group_masks, dim=0) if video_group_masks else torch.ones(0, dtype=torch.bool, device=device)

        global_mask = torch.ones(flat_embeds.size(0), dtype=torch.bool, device=device)

        assert video_mask.shape[0] == video_indices.shape[0]
        assert audio_mask.shape[0] == audio_indices.shape[0]

        global_mask[video_indices] = video_mask
        global_mask[audio_indices] = audio_mask

        return flat_embeds, global_mask
