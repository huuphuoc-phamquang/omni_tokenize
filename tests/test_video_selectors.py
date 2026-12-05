import pytest
import torch

from omni_tokenize.compression import SampleState
from omni_tokenize.compression.video_selectors import SELECTORS, gcs_select, cluster_quota_topk


class FeatureAligner:
    """Stand-in for AV_Aligner: a patch's audio score is its first feature."""
    def token_scores(self, aud, frames):
        return torch.sigmoid(3 * frames[..., 0])


T, P, D = 6, 64, 16
RATIO = 0.7
K = int(P * (1 - RATIO))


@pytest.fixture
def window():
    g = torch.Generator().manual_seed(0)
    return torch.randn(T * P, D, generator=g), torch.randn(40, D, generator=g)


@pytest.mark.parametrize("name", sorted(SELECTORS))
def test_keeps_k_tokens_per_frame(window, name):
    video, audio = window
    torch.manual_seed(0)
    mask = SELECTORS[name](video, audio, P, RATIO, FeatureAligner(), SampleState())
    assert (mask.reshape(T, P).sum(1) == K).all()


def test_gate_zero_with_random_prior_equals_random_cluster_quota(window):
    video, audio = window
    torch.manual_seed(0)
    a = gcs_select(video, audio, P, RATIO, FeatureAligner(), SampleState(), gate=0)
    torch.manual_seed(0)
    b = SELECTORS["av_temporal_cluster"](video, audio, P, RATIO, FeatureAligner(), SampleState(),
                                         quota_clusters=10, scores="random")
    assert torch.equal(a, b)


def test_gate_one_keeps_least_audio_like_patches(window):
    video, audio = window
    # one cluster and a pool as large as the frame: only the -AV-score ranking is left
    mask = gcs_select(video, audio, P, RATIO, FeatureAligner(), SampleState(), gate=1, pool_factor=100, quota_clusters=1)
    lowest = video[:P, 0].topk(K, largest=False).indices
    assert set(mask[:P].nonzero().flatten().tolist()) == set(lowest.tolist())


def test_gate_opens_only_when_audio_tracks_video():
    """6 two-frame windows whose scene changes every window; audio either changes with it or stays the same."""
    g = torch.Generator().manual_seed(0)
    d = 512
    scenes, sounds = torch.randn(6, d, generator=g), torch.randn(6, d, generator=g)
    gates = {}
    for name, sound_of in (("aligned", lambda i: sounds[i]), ("flat", lambda i: sounds[0])):
        state = SampleState()
        for i in range(6):
            video = (scenes[i] + 0.3 * torch.randn(2, P, d, generator=g)).reshape(2 * P, d)
            audio = sound_of(i) + 0.3 * torch.randn(10, d, generator=g)
            gcs_select(video, audio, P, RATIO, FeatureAligner(), state, gate="auto")
        gates[name] = state.stats["gcs_g"]
    assert gates["aligned"][0] == gates["flat"][0] == 0.0  # first window: too few frames for the gate
    assert min(gates["aligned"][1:4]) > 0.1 and max(gates["flat"]) < 0.05


def test_cluster_quota_is_proportional_and_exact():
    scores = torch.tensor([[5., 4., 3., 2., 1., 0.]])
    labels = torch.tensor([[0, 0, 0, 0, 1, 1]])
    keep = cluster_quota_topk(scores, labels, 3, 2)
    assert sorted(keep[0].tolist()) == [0, 1, 4]  # 4:2 split of 3 slots -> 2 + 1, best of each cluster
