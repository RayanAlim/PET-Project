"""Router-logit capture for Track 2's score(): per-layer pre-softmax logits incl. bias."""
from contextlib import contextmanager
import torch

from flexdp.model.upcycle import moe_modules


class RouterCapture:
    def __init__(self, mods):
        self.mods = mods

    def logits(self) -> torch.Tensor:
        """FloatTensor[L, B, T, E] from the most recent forward pass."""
        return torch.stack([m.last_router_logits for m in self.mods], 0)

    @property
    def expert_names(self):
        return self.mods[0].expert_names


@contextmanager
def capture_router_logits(model):
    mods = moe_modules(model)
    for m in mods:
        m.capture = True
    try:
        yield RouterCapture(mods)
    finally:
        for m in mods:
            m.capture = False
            m.last_router_logits = None
