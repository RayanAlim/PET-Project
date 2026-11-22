"""Membership attacks and their metrics. All functions work on score() tables.

Convention: higher attack score = "more likely a member".
"""
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def tpr_at_fpr(labels, scores, fpr_target):
    """Largest TPR achievable with FPR <= fpr_target (no interpolation)."""
    fpr, tpr, _ = roc_curve(labels, scores)
    ok = fpr <= fpr_target
    return float(tpr[ok].max()) if ok.any() else 0.0


def mia_metrics(member_scores, nonmember_scores, fprs=(0.01, 0.001), n_boot=200, seed=0):
    """AUC and TPR@FPR, with bootstrap 95% CIs (members and non-members resampled separately)."""
    m, n = np.asarray(member_scores, float), np.asarray(nonmember_scores, float)
    def stats(m, n):
        y = np.r_[np.ones(len(m)), np.zeros(len(n))]
        s = np.r_[m, n]
        return [roc_auc_score(y, s)] + [tpr_at_fpr(y, s, f) for f in fprs]
    names = ["auc"] + [f"tpr@{f:g}" for f in fprs]
    point = stats(m, n)
    rng = np.random.default_rng(seed)
    boots = np.array([stats(rng.choice(m, len(m)), rng.choice(n, len(n))) for _ in range(n_boot)])
    out = {"n_members": len(m), "n_nonmembers": len(n)}
    for j, k in enumerate(names):
        out[k] = point[j]
        if n_boot:  # n_boot=0: point estimates only (boots is empty)
            out[k + "_ci"] = (float(np.percentile(boots[:, j], 2.5)), float(np.percentile(boots[:, j], 97.5)))
    return out


def _align(target, ref):
    r = ref.set_index("doc_id").loc[target.doc_id]
    return target.reset_index(drop=True), r.reset_index()


def calibrated_loss_score(target, ref):
    """Reference-calibrated loss attack: nll_ref - nll_target (mean per token).

    `ref` = the public model scored on the same docs. Calibration removes how
    intrinsically easy a doc is, which matters a lot for templated records.
    """
    t, r = _align(target, ref)
    return (r.nll_mean.values - t.nll_mean.values)


def loss_score(target):
    """Uncalibrated baseline: -nll_target."""
    return -target.nll_mean.values


def routing_score(target, expert, layers=None):
    """Routing-score attack: mean router probability the doc's tokens give to
    the owner's expert, averaged over (selected) MoE layers."""
    R = np.array(target.routing_mean.tolist())  # [docs, L, E]
    if layers is not None:
        R = R[:, layers]
    return R[:, :, expert].mean(axis=1)


def router_vector_score(doc_embeddings, router_vector):
    """Router-vector attack: cosine(doc embedding, released router vector).

    FlexOlmo initializes an owner's router row from the mean embedding of
    owner docs, so members pull the vector toward themselves. Pass the same
    embedder Track 1 used for init; router_vector may be [d] or [L, d] (then
    scores are averaged over layers)."""
    X = np.asarray(doc_embeddings, float)
    X = X / np.linalg.norm(X, axis=-1, keepdims=True)
    V = np.atleast_2d(np.asarray(router_vector, float))
    V = V / np.linalg.norm(V, axis=-1, keepdims=True)
    with np.errstate(all="ignore"):  # numpy 2.0 + macOS Accelerate emits spurious matmul warnings
        return (X @ V.T).mean(axis=1)


def routing_accuracy(target, expert):
    """Per-layer fraction of tokens routed (top-1) to `expert`, pooled over docs
    weighted by token count. Returns list [L]."""
    T = np.array(target.routing_top1.tolist())  # [docs, L, E]
    w = target.n_tokens.values[:, None]
    return ((T[:, :, expert] * w).sum(0) / w.sum()).tolist()


def perplexity(target):
    return float(np.exp(target.nll_sum.sum() / (target.n_tokens - 1).sum()))
