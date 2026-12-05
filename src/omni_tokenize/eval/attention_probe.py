"""Read-only probe: how much attention the question puts on each video window, at chosen decoder layers.

FlashAttention returns no weights, so the question rows are recomputed from the layer input: only
[heads, n_question, L] logits, never L x L.
"""
import torch


def question_attention(layer, hidden, position_embeddings, query_idx, rope_fn, repeat_kv):
    """Softmax attention of the query positions over all keys at one decoder layer.

    hidden [1, L, D] (layer input), position_embeddings (cos, sin) as the layer gets them, query_idx [nq] sorted
    positions. rope_fn / repeat_kv: the model file's apply_multimodal_rotary_pos_emb / repeat_kv.
    Returns [H, nq, L] (causal: keys after a query get 0)."""
    attn = layer.self_attn
    x = layer.input_layernorm(hidden)
    q = attn.q_proj(x[:, query_idx]).view(1, len(query_idx), -1, attn.head_dim).transpose(1, 2)
    k = attn.k_proj(x).view(1, x.shape[1], -1, attn.head_dim).transpose(1, 2)
    cos, sin = position_embeddings
    q, _ = rope_fn(q, q, cos[..., query_idx, :], sin[..., query_idx, :], attn.rope_scaling["mrope_section"])
    _, k = rope_fn(k, k, cos, sin, attn.rope_scaling["mrope_section"])
    k = repeat_kv(k, attn.num_key_value_groups)
    logits = (q.float() @ k.float().transpose(-1, -2)) / attn.head_dim ** 0.5  # [1, H, nq, L]
    future = torch.arange(x.shape[1], device=x.device)[None, :] > query_idx[:, None]
    return logits.masked_fill(future, float("-inf")).softmax(-1)[0]


def window_scores(att, video_idx, window_of_video, n_windows):
    """Mean attention per kept video token of each window (so windows keeping more tokens get no extra credit),
    plus the total attention mass on video. att [..., L] -> ([..., n_windows], [...])."""
    per_token = att[..., video_idx]  # [..., n_video]
    sums = torch.zeros(*per_token.shape[:-1], n_windows, device=att.device).index_add_(-1, window_of_video, per_token)
    counts = torch.zeros(n_windows, device=att.device).index_add_(0, window_of_video, torch.ones_like(window_of_video, dtype=per_token.dtype))
    return sums / counts.clamp_min(1), per_token.sum(-1)


def runs(idx):
    """Window id of each position in sorted idx: a new window starts wherever the positions stop being consecutive."""
    return torch.cat([idx.new_zeros(1), (idx[1:] - idx[:-1] > 1).long().cumsum(0)]) if len(idx) else idx
