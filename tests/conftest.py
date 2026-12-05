import types

import pytest
import torch

from omni_tokenize.compression import TokenBatch

D, HEADS, KV_HEADS, HEAD_DIM = 64, 4, 2, 16
VIDEO_ID, AUDIO_ID = 7, 9


def fake_decoder_layer(seed):
    """Just the parts AV_Aligner.load_attention reads from a decoder layer (GQA: fewer k/v heads than q)."""
    g = torch.Generator().manual_seed(seed)
    attn = types.SimpleNamespace(q_proj=torch.nn.Linear(D, HEADS * HEAD_DIM), k_proj=torch.nn.Linear(D, KV_HEADS * HEAD_DIM),
                                 v_proj=torch.nn.Linear(D, KV_HEADS * HEAD_DIM), head_dim=HEAD_DIM)
    for m in (attn.q_proj, attn.k_proj, attn.v_proj):
        torch.nn.init.normal_(m.weight, generator=g)
    return types.SimpleNamespace(self_attn=attn, input_layernorm=torch.nn.Identity())


@pytest.fixture(scope="session")
def llm_layers():
    return [fake_decoder_layer(i) for i in range(2)]


def make_batch(llm_layers, n_windows=6, frames_per_window=2, n_audio=50, side=4, seed=0):
    """Qwen-Omni-like sequence: text, then per 2 s window its video tokens followed by its audio tokens, then text."""
    g = torch.Generator().manual_seed(seed)
    P = side * side
    ids = [1] * 5
    for _ in range(n_windows):
        ids += [VIDEO_ID] * (frames_per_window * P) + [AUDIO_ID] * n_audio
    ids = torch.tensor(ids + [2] * 6)
    embeds = torch.randn(len(ids), D, generator=g)
    audio_scores = torch.rand(int((ids == AUDIO_ID).sum()), generator=g)
    grid = torch.tensor([[n_windows * frames_per_window, 2 * side, 2 * side]])
    return TokenBatch.from_qwen_omni(embeds, ids, AUDIO_ID, VIDEO_ID, grid, audio_scores, llm_layers)
