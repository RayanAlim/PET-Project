"""Router-row initialisation from mean MLP-input hidden states (the paper's "Public" init, per layer).

The router sees exactly what `layer.mlp` receives, so we hook the MLP input:
 - Llama/SmolLM2: post_attention_layernorm(h)  (pre-norm)
 - OLMo-2:        the raw residual stream h     (post-norm / "reordered norm", like FlexOlmo)

Scaling: softmax is invariant to adding the same vector to every row, so only differences
(r_i - r_pub).x matter. We therefore DO NOT normalise rows individually (that would distort the
differences); we scale every row in layer l by the same PUBLIC constant
    s_l = router_init_scale / E_public[ ||x_l||^2 ]
which is shipped in the public-router artifact so each owner can apply it without seeing others' data.
"""
from contextlib import contextmanager
from typing import Iterable, Optional, Sequence, Tuple
import torch

from flexdp.model.upcycle import decoder_layers, moe_modules


@contextmanager
def _mlp_input_hooks(model, layers: Sequence[int], fn):
    L = decoder_layers(model)
    hs = [L[l].mlp.register_forward_pre_hook(lambda mod, args, l=l: fn(l, args[0])) for l in layers]
    try:
        yield
    finally:
        for h in hs:
            h.remove()


@torch.no_grad()
def _per_doc_means(model, batches, layers):
    """Yields (doc_means [B, L, h] fp32, sqnorm_sum [L], token_count) per batch."""
    store = {}
    with _mlp_input_hooks(model, layers, lambda l, x: store.__setitem__(l, x.float())):
        for input_ids, attn in batches:
            dev = next(model.parameters()).device
            input_ids, attn = input_ids.to(dev), attn.to(dev)
            model(input_ids=input_ids, attention_mask=attn)
            m = attn.float().unsqueeze(-1)  # [B,T,1]
            cnt = m.sum(1).clamp(min=1)  # [B,1]
            means = torch.stack([(store[l] * m).sum(1) / cnt for l in layers], 1)  # [B,L,h]
            sq = torch.stack([((store[l] ** 2).sum(-1) * m.squeeze(-1)).sum() for l in layers])
            yield means.cpu(), sq.cpu(), m.sum().item()


def all_layers(model):
    return list(range(len(decoder_layers(model))))


@torch.no_grad()
def compute_router_vectors(base_model, docs, layers=None, return_stats=False):
    """docs: iterable of (input_ids, attention_mask) batches. Returns Tensor[L, h] = mean over docs of
    (mean over a doc's tokens of the MLP input). NON-PRIVATE. With return_stats, also returns
    E_tokens ||x_l||^2 [L] (used only for the public scale constant)."""
    layers = layers or all_layers(base_model)
    tot, n, sq, ntok = None, 0, None, 0.0
    for means, s, c in _per_doc_means(base_model, docs, layers):
        tot = means.sum(0) if tot is None else tot + means.sum(0)
        sq = s if sq is None else sq + s
        n += means.shape[0]
        ntok += c
    vecs = tot / n
    if return_stats:
        return vecs, sq / ntok
    return vecs


@torch.no_grad()
def per_doc_stacked(model, docs, layers=None):
    """[n_docs, L, h] per-doc mean MLP inputs."""
    layers = layers or all_layers(model)
    return torch.cat([m for m, _, _ in _per_doc_means(model, docs, layers)], 0)


@torch.no_grad()
def dp_router_vectors_reference(per_doc: torch.Tensor, center: torch.Tensor, clip: float, sigma: float, m: float,
                                generator: Optional[torch.Generator] = None) -> Tuple[torch.Tensor, dict]:
    """REFERENCE ONLY (Track 3 owns the real `dp_router_vectors` and its calibration).
    Gaussian mechanism on the SUM over (already Poisson-subsampled) docs of the stacked [L*h] vector
    (v_d - center), each clipped JOINTLY across layers to norm `clip`; divided by public constant m; center added
    back. `center` must be public (we use mu_pub). Add/remove sensitivity of the sum = clip."""
    flat = (per_doc - center.unsqueeze(0)).reshape(per_doc.shape[0], -1)
    scale = (clip / flat.norm(dim=1).clamp(min=1e-12)).clamp(max=1.0)
    tot = (flat * scale.unsqueeze(1)).sum(0)
    noise = torch.randn(tot.shape, generator=generator) * sigma * clip
    vec = ((tot + noise) / m).reshape(center.shape) + center
    return vec, {"method": "dp_ref_centered_gaussian_mean", "private": True, "clip": clip, "sigma": sigma, "m": m,
                 "n_sampled": int(per_doc.shape[0]), "frac_clipped": float((scale < 1).float().mean())}


def layer_scales(public_sqnorm: torch.Tensor, router_init_scale: float) -> torch.Tensor:
    return router_init_scale / public_sqnorm


@torch.no_grad()
def set_router_rows(model, r_pub_scaled: Optional[torch.Tensor], owner_rows: dict, scales: torch.Tensor):
    """r_pub_scaled: [L,h] router_pub rows EXACTLY as stored in the public-router artifact (already scaled);
    owner_rows: {slot(1-based): raw mean vectors [L,h]} -> multiplied by the public scales [L] here."""
    for l, m in enumerate(moe_modules(model)):
        if r_pub_scaled is not None:
            m.router_pub.weight.copy_(r_pub_scaled[l].unsqueeze(0))
        for slot, rows in owner_rows.items():
            m.routers[slot - 1].weight.copy_((rows[l] * scales[l]).unsqueeze(0))


@torch.no_grad()
def midpoint_bias(r_pub_scaled: torch.Tensor, r_i_scaled: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """b_l = -(||r_i||^2 - ||r_pub||^2) / (2 s_l): puts the binary decision boundary r_i.x + b = r_pub.x halfway
    between the two domain means (identity-covariance LDA). Rows are already scaled by s_l, so
    ||r||^2 = s_l^2 ||mu||^2 and the midpoint bias is s_l(||mu_pub||^2 - ||mu_i||^2)/2 = (||r_pub||^2 - ||r_i||^2)/(2 s_l).
    Pure post-processing of (released r_i, public r_pub) => no extra privacy cost."""
    return (r_pub_scaled.pow(2).sum(-1) - r_i_scaled.pow(2).sum(-1)) / (2 * scales)
