"""Adapter between Track 1 models and Track 2's eval harness (flexdp_eval in RayanAlim/PET-Project).

Track 2's contract (flexdp_eval/score.py): `model(input_ids, attention_mask).logits`, and for MoE models
`model.last_routing_probs` = list with one [B, T, n_experts] tensor per MoE layer after each forward pass.
Their driver loads models with `--model module:function`, calling `function(device=...)` and nothing else,
so everything else comes from environment variables:

    FLEXDP_BASE_MODEL      HF id of the base model
    FLEXDP_PUBLIC_ROUTER   path to the shared public router file
    FLEXDP_RELEASES        comma-separated release dirs, in expert order (expert 0 is always "public")
    FLEXDP_DTYPE           float32 (default) or bfloat16
    FLEXDP_TOP_K           merge-time top-k, default -1 (all experts)

    FLEXDP_BASE_MODEL=... FLEXDP_PUBLIC_ROUTER=... FLEXDP_RELEASES=releases/a,releases/b \\
    PYTHONPATH=external/PET-Project python -m flexdp_eval.run_eval \\
        --model flexdp.eval.track2_adapter:load --ref <base model> --expert-map public=0,resp=1,gen=2 ...

The routing probabilities are the gate weights the model actually used (softmax over all experts with the
default gating), not a separate readout.
"""
import os

import torch
from torch import nn

from flexdp.model.upcycle import moe_modules


class Track2Model(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.expert_names = list(getattr(model, "flexdp_expert_names", []))
        self.last_routing_probs = None
        for m in moe_modules(model):
            m.capture = True

    def forward(self, input_ids, attention_mask=None, **kw):
        out = self.model(input_ids=input_ids, attention_mask=attention_mask, **kw)
        self.last_routing_probs = [m.gate_weights(m.last_router_logits.float()) for m in moe_modules(self.model)]
        return out


def expert_map(model: Track2Model) -> str:
    """The `--expert-map` string for this model, e.g. 'public=0,resp=1,gen=2'."""
    return ",".join(f"{n}={i}" for i, n in enumerate(model.expert_names))


def load(device="cpu"):
    from transformers import AutoTokenizer
    from flexdp.merge.load import load_merged
    base = os.environ["FLEXDP_BASE_MODEL"]
    releases = [r for r in os.environ["FLEXDP_RELEASES"].split(",") if r]
    dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16}[os.environ.get("FLEXDP_DTYPE", "float32")]
    model = load_merged(base, os.environ["FLEXDP_PUBLIC_ROUTER"], releases,
                        top_k=int(os.environ.get("FLEXDP_TOP_K", "-1")), dtype=dtype, device=device)
    return Track2Model(model).eval(), AutoTokenizer.from_pretrained(base)
