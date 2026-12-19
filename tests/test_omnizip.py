import pytest
import torch

from conftest import make_batch
from omni_tokenize.compression import build_compressor
from omni_tokenize.compression.video_selectors import SELECTORS, dpc_scores

OMNIZIP = {"wrapper": "omnizip", "rho_audio": 0.4, "rho_video": 0.7, "g": 3, "contextual_ratio": 0.05}


def test_full_model_has_no_compressor():
    assert build_compressor({"wrapper": "none"}) is None
    assert build_compressor(None) is None


def test_config_errors_fail_at_build_time():
    with pytest.raises(ValueError):
        build_compressor({"wrapper": "nope"})
    with pytest.raises(ValueError):
        build_compressor({**OMNIZIP, "video_compressor": "nope"})
    with pytest.raises(TypeError):
        build_compressor({**OMNIZIP, "video_compressor": "gcs", "taus": 0.2})  # misspelt selector key


def test_runner_only_keys_are_ignored():
    assert build_compressor({**OMNIZIP, "model_id": "Qwen/Qwen2.5-Omni-3B", "video_max_pixels": 200704,
                             "max_frames": 480, "total_pixels": 15052800, "min_pixels": 25088}) is not None


@pytest.mark.parametrize("selector", sorted(SELECTORS))
def test_mask_covers_sequence_and_keeps_text(llm_layers, selector):
    batch = make_batch(llm_layers)
    embeds, mask = build_compressor({**OMNIZIP, "video_compressor": selector})(batch)
    assert mask.shape == batch.input_ids.shape and mask.dtype == torch.bool
    assert embeds.shape == batch.embeds.shape
    text = (batch.input_ids != batch.audio_token_id) & (batch.input_ids != batch.video_token_id)
    assert mask[text].all()


def test_budgets_follow_rho(llm_layers):
    batch = make_batch(llm_layers, n_windows=8)
    _, mask = build_compressor({**OMNIZIP, "video_compressor": "istm"})(batch)
    kept_video = mask[batch.video_idx].float().mean().item()
    kept_audio = mask[batch.audio_idx].float().mean().item()
    assert abs(kept_video - 0.3) < 0.03  # per-window ratios are rescaled so the video total stays at 1 - rho_video
    assert 0.6 <= kept_audio <= 0.66  # 1 - rho_audio salient tokens + contextual anchors


def test_only_audio_rows_are_rewritten(llm_layers):
    batch = make_batch(llm_layers)
    before = batch.embeds.clone()
    embeds, _ = build_compressor({**OMNIZIP, "video_compressor": "istm"})(batch)
    changed = (embeds != before).any(-1)
    assert changed.any() and (batch.input_ids[changed] == batch.audio_token_id).all()


def test_stats_are_per_call(llm_layers):
    comp = build_compressor({**OMNIZIP, "video_compressor": "gcs", "gate": "auto"})
    comp(make_batch(llm_layers, n_windows=6))
    first = comp.stats["gcs_g"]
    comp(make_batch(llm_layers, n_windows=3, seed=1))
    assert len(first) == 6 and len(comp.stats["gcs_g"]) == 3


def test_dpc_scores_put_one_peak_per_blob_on_top():
    torch.manual_seed(0)
    c = torch.nn.functional.normalize(torch.randn(2, 16), dim=-1)
    x = torch.cat([c[0] + 0.05 * torch.randn(10, 16), c[1] + 0.05 * torch.randn(10, 16)])[None]
    assert {int(i) // 10 for i in dpc_scores(x).topk(2, dim=1).indices[0]} == {0, 1}


@pytest.mark.parametrize("scores", ["random", "dpc"])
def test_tpc_scores_keep_the_budget(llm_layers, scores):
    batch = make_batch(llm_layers, n_windows=8)
    cfg = {**OMNIZIP, "video_compressor": "av_temporal_cluster", "scores": scores, "quota_clusters": 10}
    _, mask = build_compressor(cfg)(batch)
    assert abs(mask[batch.video_idx].float().mean().item() - 0.3) < 0.03


def test_video_drop_range_allows_deeper_budgets(llm_layers):
    batch = make_batch(llm_layers, n_windows=8)
    cfg = {**OMNIZIP, "rho_video": 0.9, "video_compressor": "istm"}
    _, capped = build_compressor(cfg)(batch)
    _, deep = build_compressor({**cfg, "video_drop_range": [0.55, 0.95]})(batch)
    assert capped[batch.video_idx].float().mean() >= 0.25 - 1e-6  # default range: at most 75% dropped per window
    assert abs(deep[batch.video_idx].float().mean().item() - 0.1) < 0.03
