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


@torch.no_grad()
def public_token_moments(model, batches, layers=None, keep_every: int = 4):
    """Token-level statistics of the MLP inputs on PUBLIC text: mean [L,h], covariance [L,h,h] (float64, cpu) and a
    subsample of the token states [L,n,h] (float32, cpu; every keep_every-th token) for quantiles of router gaps.
    Public data only: no privacy cost."""
    layers = layers or all_layers(model)
    store = {}
    S1 = S2 = None
    N, keep = 0, []
    with _mlp_input_hooks(model, layers, lambda l, x: store.__setitem__(l, x)):
        for input_ids, attn in batches:
            dev = next(model.parameters()).device
            input_ids, attn = input_ids.to(dev), attn.to(dev)
            model(input_ids=input_ids, attention_mask=attn)
            X = torch.stack([store[l][attn.bool()].double() for l in layers])  # [L,tokens,h]
            S1 = X.sum(1) if S1 is None else S1 + X.sum(1)
            xx = torch.einsum("lth,ltk->lhk", X, X)
            S2 = xx if S2 is None else S2 + xx
            N += X.shape[1]
            keep.append(X[:, ::keep_every].float().cpu())
    mu = S1 / N
    Sigma = S2 / N - torch.einsum("lh,lk->lhk", mu, mu)
    return mu.cpu(), Sigma.cpu(), torch.cat(keep, 1)


@torch.no_grad()
def whitened_direction(d: torch.Tensor, Sigma: torch.Tensor, shrink: float) -> torch.Tensor:
    """LDA direction per layer: (Sigma_l + shrink * tr(Sigma_l)/h * I)^-1 d_l for d [L,h] (an estimate of
    mu_owner - mu_public) and the PUBLIC token covariance Sigma [L,h,h]. Post-processing of d: if d came out of a DP
    mechanism, so does the result. The shrinkage bounds how much noise in low-variance directions is amplified."""
    h = d.shape[-1]
    tr = Sigma.diagonal(dim1=1, dim2=2).mean(1)
    Sg = Sigma.double() + shrink * tr[:, None, None] * torch.eye(h, dtype=torch.float64)
    return torch.linalg.solve(Sg, d.double().unsqueeze(-1)).squeeze(-1)


@torch.no_grad()
def public_quantile_bias(w: torch.Tensor, pub_tokens: torch.Tensor, q: float, bias_max: float = 0.0) -> torch.Tensor:
    """b_l = min(bias_max, -quantile_q(w_l . x)) over public tokens: a fraction q of public tokens has a
    non-positive gap to the public row. Public data and the row direction only."""
    gap = torch.einsum("lth,lh->lt", pub_tokens.double(), w.double())
    return torch.clamp(-torch.quantile(gap, q, dim=1), max=bias_max).float()


@torch.no_grad()
def standardized_gap(w: torch.Tensor, pub_tokens: torch.Tensor, q: float, kappa: float, bias_max: float = 0.0):
    """Scale-free version of a router direction w [L,h]: returns (row_delta [L,h], bias [L]) such that on PUBLIC tokens
    the gap row_delta_l . x + b_l has standard deviation kappa and its q-quantile at 0 (lower if that would need a
    bias above bias_max). The natural LDA scale of w depends on ||d||^2, which a noisy (DP) estimate of d inflates;
    standardising on public tokens removes that dependence. Public data and the direction only."""
    sd, qq = [], []
    for l in range(w.shape[0]):  # layer by layer: the token sample is large for wide models
        gap = pub_tokens[l].double() @ w[l].double()
        sd.append(gap.std()); qq.append(torch.quantile(gap, q))
    k = kappa / torch.stack(sd).clamp(min=1e-12)
    bias = torch.clamp(-k * torch.stack(qq), max=bias_max).float()
    return w.double() * k[:, None], bias


@torch.no_grad()
def set_router_rows_and_bias(model, slot: int, rows: torch.Tensor, bias: torch.Tensor):
    """Write rows [L,h] and bias [L] of expert `slot` (1-based) exactly as given (no scaling)."""
    for l, m in enumerate(moe_modules(model)):
        r = m.routers[slot - 1]
        r.weight.copy_(rows[l].to(r.weight.dtype).unsqueeze(0))
        r.bias.fill_(float(bias[l]))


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
