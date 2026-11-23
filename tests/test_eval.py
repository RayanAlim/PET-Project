"""Unit tests for the Track 2 harness, using synthetic scores and a tiny random LM."""
import numpy as np
import pandas as pd
import pytest
import torch

from flexdp_eval import attacks
from flexdp_eval.audit import audit, eps_lower_bound, p_value
from flexdp_eval.score import continuation_logprob, score


# ---------- audit ----------
def test_pvalue_monotone_in_eps():
    ps = [p_value(e, 1000, 200, 150, delta=1e-5) for e in np.linspace(0, 5, 20)]
    assert all(a <= b + 1e-12 for a, b in zip(ps, ps[1:]))


def test_delta_term_only_loosens():
    assert p_value(1.0, 1000, 200, 150, 1e-5) >= p_value(1.0, 1000, 200, 150, 0.0)


def test_no_signal_gives_zero_eps():
    rng = np.random.default_rng(0)
    inc = rng.random(1000) < 0.5
    res = audit(rng.normal(size=1000), inc, delta=1e-5)
    assert res["eps_lb"] < 0.3


def test_perfect_attack_matches_binomial_limit():
    # all r guesses correct: eps_lb solves q^r = beta  =>  eps = logit(beta^(1/r))
    r, beta = 100, 0.05
    q = beta ** (1 / r)
    assert eps_lower_bound(1000, r, r, 0.0, beta) == pytest.approx(np.log(q / (1 - q)), abs=1e-6)


def test_randomized_response_recovers_eps():
    # each canary's score is its true bit flipped w.p. 1/(1+e^eps): an eps-DP mechanism.
    rng = np.random.default_rng(1)
    eps, m = 2.0, 10000
    s = rng.random(m) < 0.5
    keep = rng.random(m) < 1 / (1 + np.exp(-eps))
    scores = np.where(keep, s, ~s).astype(float) + 1e-3 * rng.normal(size=m)
    lb = audit(scores, s, delta=0.0)["eps_lb"]
    assert 1.5 < lb <= eps + 0.05  # valid (below the truth) and reasonably tight


# ---------- MIA metrics ----------
def test_mia_metrics_separable_and_random():
    rng = np.random.default_rng(0)
    perfect = attacks.mia_metrics(rng.normal(5, 1, 1000), rng.normal(0, 1, 1000), n_boot=10)
    assert perfect["auc"] > 0.99 and perfect["tpr@0.01"] > 0.9
    rand = attacks.mia_metrics(rng.normal(size=1000), rng.normal(size=1000), n_boot=10)
    assert abs(rand["auc"] - 0.5) < 0.05 and rand["tpr@0.001"] < 0.02


def test_router_vector_attack():
    rng = np.random.default_rng(0)
    mem, non = rng.normal(size=(50, 16)) + 1.0, rng.normal(size=(50, 16))
    v = mem.mean(0)
    s = attacks.router_vector_score(np.r_[mem, non], v)
    assert s[:50].mean() > s[50:].mean()


def test_routing_metrics_shapes():
    df = pd.DataFrame(dict(n_tokens=[10, 30], routing_mean=[[[0.2, 0.8]] * 3, [[0.6, 0.4]] * 3],
                           routing_top1=[[[0.0, 1.0]] * 3, [[1.0, 0.0]] * 3]))
    assert attacks.routing_accuracy(df, 1) == pytest.approx([0.25] * 3)
    assert attacks.routing_score(df, 1) == pytest.approx([0.8, 0.4])


# ---------- score() on a tiny random LM ----------
class TinyTok:
    bos_token_id, eos_token_id, pad_token_id = 0, 1, 1
    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [2 + (ord(c) % 50) for c in text]}


class TinyLM(torch.nn.Module):
    """Bigram LM; optionally fakes MoE routing to test the routing contract."""
    def __init__(self, moe=False):
        super().__init__()
        torch.manual_seed(0)
        self.emb = torch.nn.Embedding(64, 64)
        self.moe = moe
    def forward(self, input_ids, attention_mask=None):
        logits = self.emb(input_ids)
        if self.moe:
            p = torch.softmax(logits[..., :3], -1)
            self.last_routing_probs = [p, p]
        return type("O", (), {"logits": logits})()


def test_score_matches_manual_nll_and_is_batch_invariant():
    model, tok = TinyLM(), TinyTok()
    docs = [dict(doc_id=f"d{i}", text="hello world"[: 3 + i]) for i in range(8)]
    a = score(model, tok, docs, batch_size=3)
    b = score(model, tok, docs, batch_size=8)
    assert np.allclose(a.nll_sum, b.nll_sum, atol=1e-4)
    ids = torch.tensor([[0] + tok(docs[5]["text"])["input_ids"]])
    lp = torch.log_softmax(model(ids).logits[0, :-1], -1)
    manual = -lp.gather(-1, ids[0, 1:, None]).sum().item()
    assert a.nll_sum[5] == pytest.approx(manual, abs=1e-4)
    assert list(a.doc_id) == [d["doc_id"] for d in docs]


def test_continuation_logprob_consistent_with_score():
    model, tok = TinyLM(), TinyTok()
    full = score(model, tok, [dict(doc_id="x", text="abc def")])
    pre = score(model, tok, [dict(doc_id="y", text="abc")])
    lp = continuation_logprob(model, tok, [("abc", " def")])[0]
    assert -lp == pytest.approx(full.nll_sum[0] - pre.nll_sum[0], abs=1e-4)


def test_score_routing_columns():
    df = score(TinyLM(moe=True), TinyTok(), [dict(doc_id="a", text="abcd"), dict(doc_id="b", text="ab")])
    assert np.array(df.routing_mean[0]).shape == (2, 3)
    assert np.allclose(np.array(df.routing_top1[1]).sum(-1), 1.0)


def test_mia_metrics_without_bootstrap():
    rng = np.random.default_rng(0)
    out = attacks.mia_metrics(rng.normal(1, 1, 200), rng.normal(0, 1, 200), n_boot=0)
    assert 0.5 < out["auc"] < 1 and not any(k.endswith("_ci") for k in out)
