import types

import torch

from omni_tokenize.eval.attention_probe import question_attention, runs, window_scores

H, KV, HD, D, L = 4, 2, 8, 32, 12


def fake_layer():
    torch.manual_seed(0)
    attn = types.SimpleNamespace(q_proj=torch.nn.Linear(D, H * HD), k_proj=torch.nn.Linear(D, KV * HD), head_dim=HD,
                                 num_key_value_groups=H // KV, rope_scaling={"mrope_section": [2, 1, 1]})
    return types.SimpleNamespace(self_attn=attn, input_layernorm=torch.nn.Identity())


no_rope = lambda q, k, cos, sin, section: (q, k)
repeat = lambda x, n: x.repeat_interleave(n, dim=1)


def test_matches_direct_causal_softmax():
    layer, x = fake_layer(), torch.randn(1, L, D)
    query = torch.tensor([7, 11])
    cos_sin = (torch.zeros(3, 1, L, HD), torch.zeros(3, 1, L, HD))  # M-RoPE layout [3, batch, L, head_dim]
    att = question_attention(layer, x, cos_sin, query, no_rope, repeat)
    q = layer.self_attn.q_proj(x).view(L, H, HD).transpose(0, 1)
    k = repeat(layer.self_attn.k_proj(x).view(1, L, KV, HD).transpose(1, 2), H // KV)[0]
    full = (q @ k.transpose(-1, -2) / HD ** 0.5).masked_fill(torch.ones(L, L).triu(1).bool(), float("-inf")).softmax(-1)
    assert torch.allclose(att, full[:, query], atol=1e-5)  # [H, nq, L]
    assert att[:, 0, 8:].abs().max() == 0 and torch.allclose(att.sum(-1), torch.ones(H, 2))


def test_window_scores_average_per_window():
    att = torch.zeros(2, 10)  # e.g. two heads
    att[0, [2, 3, 6]] = torch.tensor([0.2, 0.4, 0.3])
    att[1, [2, 3, 6]] = torch.tensor([0.1, 0.1, 0.5])
    video = torch.tensor([2, 3, 6])
    scores, mass = window_scores(att, video, runs(video), 2)
    assert torch.allclose(scores, torch.tensor([[0.3, 0.3], [0.1, 0.5]])) and torch.allclose(mass, torch.tensor([0.9, 0.7]))


def test_runs_split_on_gaps():
    assert runs(torch.tensor([4, 5, 6, 9, 10, 15])).tolist() == [0, 0, 0, 1, 1, 2]
