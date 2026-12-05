"""What a model hands a compression method, so methods never touch model-specific code."""
from dataclasses import dataclass, field
from typing import Optional

import torch


@dataclass
class TokenBatch:
    """One prefill sequence, flattened to [L, D] (batch size 1).

    A compressor returns (embeds, keep_mask): embeds [L, D] (it may rewrite kept tokens, e.g. merge into
    anchors) and a bool keep_mask [L]. The model then drops the masked-out positions from embeds, attention
    mask and position ids, so kept tokens keep their original (M-)RoPE positions.
    """
    embeds: torch.Tensor                  # [L, D] input embeddings of the whole sequence
    input_ids: torch.Tensor               # [L]
    audio_token_id: int
    video_token_id: int
    tokens_per_frame: int                 # video tokens per temporal patch, after the vision merger
    audio_scores: Optional[torch.Tensor]  # [n_audio] per-token saliency from the audio encoder, if the model gives it
    llm_layers: torch.nn.ModuleList       # frozen decoder layers, for methods that borrow their q/k projections

    @property
    def audio_idx(self):
        return (self.input_ids == self.audio_token_id).nonzero(as_tuple=True)[0]

    @property
    def video_idx(self):
        return (self.input_ids == self.video_token_id).nonzero(as_tuple=True)[0]

    @classmethod
    def from_qwen_omni(cls, inputs_embeds, input_ids, audio_token_id, video_token_id, video_grid_thw, audio_scores,
                       llm_layers):
        """Qwen2.5-Omni / Qwen3-Omni: the vision merger pools 2x2 patches, so a frame has (h/2)*(w/2) tokens."""
        assert inputs_embeds.dim() == 2 or inputs_embeds.shape[0] == 1, "token compression supports batch size 1"
        _, h, w = video_grid_thw[0].tolist()
        return cls(inputs_embeds.reshape(-1, inputs_embeds.shape[-1]), input_ids.reshape(-1), audio_token_id,
                   video_token_id, (h // 2) * (w // 2), audio_scores, llm_layers)


@dataclass
class SampleState:
    """Scratch space shared by the per-window selector calls of one compression call."""
    stats: dict = field(default_factory=dict)  # JSON-serialisable, copied into the result record
    cache: dict = field(default_factory=dict)  # anything else (e.g. the GCS gate history)
