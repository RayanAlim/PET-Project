"""DP router tuning after the merge (flexdp/train/router_tune.py): per-sample gradients, clipping, noise, accounting,
and that nothing but the owners' router rows moves."""
import copy
import pytest, torch
from opacus import GradSampleModule

from flexdp.data.loaders import DocDataset, make_collate
from flexdp.merge.load import load_merged
from flexdp.merge.release import release_expert
from flexdp.model.upcycle import moe_modules
from flexdp.train.dp import rdp_eps
from flexdp.train.losses import per_sequence_loss
from flexdp.train.router_tune import clipped_sum, noisy_mean, router_rows, set_only_rows_trainable, tune_routers
from tests.conftest import make_model
from tests.test_exactness import dump_public_router, train_few_steps, two_expert


def docs(n, seed, vocab=512):
    g = torch.Generator().manual_seed(seed)
    ids = [torch.randint(1, vocab, (int(torch.randint(6, 22, (1,), generator=g)),), generator=g).tolist() for _ in range(n)]
    return DocDataset(ids, [f"d{seed}-{i}" for i in range(n)], {})


@pytest.fixture
def merged(tmp_path):
    base = make_model("tiny-olmo2")
    m = train_few_steps(two_expert(base, "resp", 0), slot=1, steps=3)
    pub = str(tmp_path / "pub.safetensors"); dump_public_router(m, pub)
    rels = [release_expert(train_few_steps(two_expert(copy.deepcopy(base), o, s), slot=1, steps=3), 1,
                           str(tmp_path / o), {"owner": o, "lora": {"rank": 8, "alpha": 16}}) for s, o in enumerate(["resp", "gen"])]
    return load_merged(None, pub, rels, base_model=copy.deepcopy(base))


def reference(model, ds, idx, col):
    """Per-sample gradients of each doc's own mean token loss w.r.t. the router rows, one doc at a time."""
    params, out = router_rows(model), []
    for j in idx:
        ids, attn = col([ds[j]])
        model.zero_grad(set_to_none=True)
        per_sequence_loss(model(input_ids=ids, attention_mask=attn).logits, ids, attn).mean().backward()
        out.append([p.grad.detach().clone() for p in params])
    model.zero_grad(set_to_none=True)
    return out


def test_only_router_rows_are_trainable(merged):
    rows = set_only_rows_trainable(merged)
    names = [n for n, p in merged.named_parameters() if p.requires_grad]
    assert len(names) == len(rows) == 2 * len(moe_modules(merged))
    assert all(".routers." in n and n.endswith(".weight") for n in names)


def test_per_sample_grads_and_clipped_sum_match_reference(merged):
    ds, col = docs(7, 3), make_collate(0)
    idx = list(range(7))
    params = set_only_rows_trainable(merged)
    ref = reference(merged, ds, idx, col)
    norms = torch.tensor([torch.sqrt(sum(g.pow(2).sum() for g in gj)) for gj in ref])
    assert float(norms.min()) > 0
    merged.train()
    gsm = GradSampleModule(merged, loss_reduction="mean")
    # raw per-sample gradients, one ragged batch
    ids, attn = col([ds[j] for j in idx])
    per_sequence_loss(gsm(input_ids=ids, attention_mask=attn).logits, ids, attn).mean().backward()
    for k, p in enumerate(params):
        for j in idx:
            assert torch.allclose(p.grad_sample[j], ref[j][k], rtol=1e-3, atol=1e-7)
    # clipped sum over chunks of 3, with a clip that bites for about half the docs
    C = float(norms.median())
    acc, got_norms, _ = clipped_sum(gsm, params, ds, idx, col, C, 3, "cpu", False)
    assert torch.allclose(torch.tensor(got_norms), norms, rtol=1e-3)
    assert 0 < sum(1 for v in got_norms if v > C) < len(idx)
    for k in range(len(params)):
        want = sum(min(1.0, C / float(norms[j])) * ref[j][k] for j in idx)
        assert torch.allclose(acc[k], want, rtol=1e-3, atol=1e-7)
    # no clip => plain sum
    acc, _, _ = clipped_sum(gsm, params, ds, idx, col, None, 4, "cpu", False)
    for k in range(len(params)):
        assert torch.allclose(acc[k], sum(ref[j][k] for j in idx), rtol=1e-3, atol=1e-7)


def test_noise_scale():
    g = torch.Generator().manual_seed(0)
    out = noisy_mean([torch.zeros(40000)], 5, clip=0.5, sigma=2.0, expected_bs=8, gen=g)[0]
    assert float(out.std()) == pytest.approx(2.0 * 0.5 / 8, rel=0.03)
    assert torch.equal(noisy_mean([torch.full((3,), 6.0)], 3, None, None, None, None)[0], torch.full((3,), 2.0))


def test_tuning_moves_only_rows_and_accounts_per_owner(merged):
    before = {k: v.clone() for k, v in merged.state_dict().items()}
    owner_ds = {"resp": docs(40, 1), "gen": docs(50, 2)}
    rt = {"steps": 3, "logical_batch": 8, "physical_batch": 4, "public_batch": 4, "noise_multiplier": 1.1, "max_grad_norm": 0.05,
          "lr": 1e-2, "seed": 0, "delta": 1e-5}
    prior = {"resp": [(1.3, 0.02, 50)]}
    info = tune_routers(merged, owner_ds, docs(16, 9), 0, rt, prior_history=prior, log=lambda *_: None)
    after = merged.state_dict()
    moved = [k for k in before if not torch.equal(before[k], after[k])]
    assert moved and all(".routers." in k and k.endswith(".weight") for k in moved)
    assert len(moved) == 2 * len(moe_modules(merged))
    assert not any(p.requires_grad for p in merged.parameters()) and not merged.training
    assert not any(hasattr(p, "grad_sample") and p.grad_sample is not None for p in merged.parameters())
    for o, n in (("resp", 40), ("gen", 50)):
        d = info["per_owner"][o]
        assert d["sample_rate"] == pytest.approx(8 / n) and d["noise_multiplier"] == 1.1
        assert d["eps_router_tuning"] == pytest.approx(rdp_eps([(1.1, 8 / n, 3)], 1e-5))
    r = info["per_owner"]["resp"]
    assert r["eps_total"] == pytest.approx(rdp_eps([(1.3, 0.02, 50), (1.1, 0.2, 3)], 1e-5)) and r["eps_total"] > r["eps_router_tuning"]
    assert info["per_owner"]["gen"]["eps_total"] is None      # its expert has no accounted history => no finite total claimed


def test_target_eps_and_public_clip(merged):
    owner_ds = {"resp": docs(40, 1), "gen": docs(50, 2)}
    rt = {"steps": 2, "logical_batch": 8, "physical_batch": 4, "public_batch": 4, "target_eps": 4.0, "delta": 1e-5, "seed": 1,
          "clip_calibration_docs": 8}
    info = tune_routers(merged, owner_ds, docs(16, 9), 0, rt, log=lambda *_: None)
    assert info["max_grad_norm"] > 0 and "public" in info["max_grad_norm_source"]
    for o in ("resp", "gen"):
        assert info["per_owner"][o]["eps_router_tuning"] <= 4.0 + 1e-6
        assert info["per_owner"][o]["eps_router_tuning"] > 3.5     # sigma is calibrated to the target, not far below it


def test_non_private_mode_is_labelled(merged):
    info = tune_routers(merged, {"resp": docs(20, 1), "gen": docs(20, 2)}, docs(8, 9), 0,
                        {"steps": 2, "logical_batch": 6, "physical_batch": 3, "public_batch": 2}, log=lambda *_: None)
    assert info["private"] is False
    assert all(d["eps_router_tuning"] == float("inf") and d["noise_multiplier"] is None for d in info["per_owner"].values())


def test_hash_split_is_deterministic_and_keeps_canaries_out():
    from flexdp.data.loaders import hash_subset, in_hash_split
    ids = [f"resp-m-{i:06d}" for i in range(4000)] + [f"resp-can-{i:04d}-r000" for i in range(200)]
    ds = DocDataset([[1, 2, 3]] * len(ids), ids, {})
    a, b = hash_subset(ds, 11, 0, "-m-"), hash_subset(ds, 11, 0, "-m-")
    assert a.doc_ids == b.doc_ids and 250 < len(a) < 480                      # about 1/11 of the ordinary notes
    assert all("-m-" in d for d in a.doc_ids)
    rest = hash_subset(ds, 11, 0, "-m-", invert=True)
    assert len(rest) + len(a) == len(ds) and not set(rest.doc_ids) & set(a.doc_ids)
    assert sum("-can-" in d for d in rest.doc_ids) == 200                     # every canary stays in the training part
    assert in_hash_split("resp-m-000001", 11, 0) == in_hash_split("resp-m-000001", 11, 0)
