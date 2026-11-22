"""Exactness tests 1-4 (docs/03 Phase B). Run on CPU in fp32."""
import copy, os, json
import pytest, torch

from tests.conftest import make_model, rand_batch
from flexdp.model.moe import GatingCfg, LoraCfg
from flexdp.model.upcycle import upcycle, set_trainable, moe_modules, trainable_named_parameters
from flexdp.merge.release import release_expert, save_public_router, expert_state
from flexdp.merge.load import load_merged, attach_releases
from flexdp.train.losses import per_sequence_loss
from safetensors.torch import load_file

LORA = LoraCfg(rank=8, alpha=16)


def randomize_routers(model, seed=1, scale=0.5):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for m in moe_modules(model):
            m.router_pub.weight.copy_(torch.randn(m.router_pub.weight.shape, generator=g) * scale)
            for r in m.routers:
                r.weight.copy_(torch.randn(r.weight.shape, generator=g) * scale)
                r.bias.copy_(-torch.rand(r.bias.shape, generator=g))


def logits_of(model, ids, attn):
    with torch.no_grad():
        return model(input_ids=ids, attention_mask=attn).logits


def masked_close(a, b, attn, atol):
    m = attn.bool()
    return torch.allclose(a[m], b[m], atol=atol, rtol=1e-4), (a[m] - b[m]).abs().max().item()


# ---- Test 1: identity --------------------------------------------------------------------------
@pytest.mark.parametrize("gating", [
    GatingCfg(top_k=-1, softmax_mode="all_then_topk"),
    GatingCfg(top_k=1, softmax_mode="topk_then_softmax"),
    GatingCfg(top_k=2, softmax_mode="all_then_topk", renorm=True),
], ids=["all_softmax", "top1_then_softmax", "top2_renorm"])
def test_identity(model_kind, gating):
    base = make_model(model_kind)
    ids, attn = rand_batch(base.config.vocab_size)
    ref = logits_of(base, ids, attn)
    moe = upcycle(copy.deepcopy(base), ["public", "a", "b"], LORA, gating)
    randomize_routers(moe)
    out = logits_of(moe, ids, attn)
    ok, err = masked_close(ref, out, attn, atol=1e-4)
    assert ok, f"max abs err {err}"


def test_identity_not_applicable_without_renorm(model_kind):
    """Documented: all_then_topk with k<n and no renorm does NOT preserve identity (weights sum<1)."""
    base = make_model(model_kind)
    ids, attn = rand_batch(base.config.vocab_size)
    moe = upcycle(copy.deepcopy(base), ["public", "a", "b"], LORA, GatingCfg(top_k=1))
    randomize_routers(moe)
    ok, _ = masked_close(logits_of(base, ids, attn), logits_of(moe, ids, attn), attn, atol=1e-4)
    assert not ok


# ---- helpers for 2-4 -------------------------------------------------------------------------
def train_few_steps(model, slot, steps=3, seed=0, lr=1e-2):
    set_trainable(model, slot)
    params = [p for _, p in trainable_named_parameters(model)]
    opt = torch.optim.AdamW(params, lr=lr)
    for s in range(steps):
        ids, attn = rand_batch(model.config.vocab_size, B=2, T=16, seed=100 + seed * 10 + s)
        model.train()
        loss = per_sequence_loss(model(input_ids=ids, attention_mask=attn).logits, ids, attn).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        for m in moe_modules(model):
            m.project_bias()
    model.eval()
    return model


def two_expert(base, owner, seed):
    torch.manual_seed(seed)
    m = upcycle(copy.deepcopy(base), ["public", owner], LORA, GatingCfg(top_k=-1, bias_init=-0.5))
    randomize_routers(m, seed=7)  # same r_pub for all owners (seed 7 => identical pub rows)
    return m


def dump_public_router(m, path):
    rp = torch.cat([mm.router_pub.weight.detach() for mm in moe_modules(m)], 0)
    save_public_router(rp, torch.ones(rp.shape[0]), path, {"test": True})


# ---- Test 2: merge consistency ------------------------------------------------------------------
def test_merge_consistency(model_kind, tmp_path):
    base = make_model(model_kind)
    m = train_few_steps(two_expert(base, "math", 0), slot=1)
    # make sure training actually changed LoRA B (otherwise the test is vacuous)
    assert any(mm.experts[1].down_proj.lora_B.weight.abs().sum() > 0 for mm in moe_modules(m))
    pub = str(tmp_path / "pub.safetensors"); dump_public_router(m, pub)
    rel = release_expert(m, 1, str(tmp_path / "rel_math"), {"owner": "math", "lora": {"rank": 8, "alpha": 16}})
    merged = load_merged(None, pub, [rel], base_model=copy.deepcopy(base))
    ids, attn = rand_batch(base.config.vocab_size, seed=5)
    a, b = logits_of(m, ids, attn), logits_of(merged, ids, attn)
    assert torch.equal(a[attn.bool()], b[attn.bool()]) or masked_close(a, b, attn, 1e-5)[0]


# ---- Test 3: multi-expert merge slotting --------------------------------------------------------
def test_multi_merge_slotting(model_kind, tmp_path):
    base = make_model(model_kind)
    rels = []
    for i, owner in enumerate(["math", "code"]):
        m = train_few_steps(two_expert(base, owner, i), slot=1, seed=i)
        if i == 0:
            pub = str(tmp_path / "pub.safetensors"); dump_public_router(m, pub)
        rels.append(release_expert(m, 1, str(tmp_path / f"rel_{owner}"),
                                   {"owner": owner, "lora": {"rank": 8, "alpha": 16}}))
    merged = load_merged(None, pub, rels, base_model=copy.deepcopy(base))
    assert merged.flexdp_expert_names == ["public", "math", "code"]
    for slot, rel in enumerate(rels, start=1):
        lora_ref = load_file(os.path.join(rel, "lora.safetensors"))
        router_ref = load_file(os.path.join(rel, "router.safetensors"))
        lora_got, router_got = expert_state(merged, slot)
        assert lora_ref.keys() == lora_got.keys() and router_ref.keys() == router_got.keys()
        for k in lora_ref:
            assert torch.equal(lora_ref[k], lora_got[k]), k
        for k in router_ref:
            assert torch.equal(router_ref[k], router_got[k]), k
    # releases differ from each other => slots are genuinely distinct
    a, b = expert_state(merged, 1)[0], expert_state(merged, 2)[0]
    assert any(not torch.equal(a[k], b[k]) for k in a if "lora_B" in k)
    # public expert / router_pub untouched by merge
    for l, mm in enumerate(moe_modules(merged)):
        assert torch.equal(mm.experts[0].down_proj.weight, base.model.layers[l].mlp.down_proj.weight)


# ---- Test 4: freezing -------------------------------------------------------------------------
def test_freezing(model_kind):
    base = make_model(model_kind)
    m = two_expert(base, "math", 0)
    set_trainable(m, 1)
    frozen = {n: p.detach().clone() for n, p in m.named_parameters() if not p.requires_grad}
    trainable = {n for n, p in m.named_parameters() if p.requires_grad}
    # exactly LoRA A/B + router_i weight/bias are trainable
    assert trainable and all(("lora_" in n) or (".routers." in n) for n in trainable), trainable
    assert not any("router_pub" in n for n in trainable)
    train_few_steps(m, 1, steps=1)
    for n, p in m.named_parameters():
        if n in frozen:
            assert torch.equal(p, frozen[n]), f"frozen param changed: {n}"
    # no nn.Parameter mixes frozen and trainable rows: router_pub and routers are distinct tensors
    for mm in moe_modules(m):
        ptrs = {mm.router_pub.weight.data_ptr()}
        for r in mm.routers:
            assert r.weight.data_ptr() not in ptrs


# ---- router init scaling (regression: r_pub must not be scaled twice) ---------------------------
def test_router_init_scaling():
    from flexdp.model.router_init import set_router_rows, midpoint_bias
    base = make_model("tiny-olmo2")
    m = upcycle(copy.deepcopy(base), ["public", "a"], LORA, GatingCfg(top_k=-1, bias_mode="fixed"))
    L, h = len(moe_modules(m)), base.config.hidden_size
    g = torch.Generator().manual_seed(0)
    mu_pub, mu_i = torch.randn(L, h, generator=g), torch.randn(L, h, generator=g)
    scales = torch.rand(L, generator=g) + 0.5
    r_pub_scaled = mu_pub * scales.unsqueeze(1)
    set_router_rows(m, r_pub_scaled, {1: mu_i}, scales)
    b = midpoint_bias(r_pub_scaled, mu_i * scales.unsqueeze(1), scales)
    for l, mm in enumerate(moe_modules(m)):
        assert torch.allclose(mm.router_pub.weight[0], mu_pub[l] * scales[l])
        assert torch.allclose(mm.routers[0].weight[0], mu_i[l] * scales[l])
        # midpoint: gap(mu_pub) = -gap(mu_i)  (boundary halfway between the means)
        gp = (mm.routers[0].weight[0] - mm.router_pub.weight[0]) @ mu_pub[l] + b[l]
        gi = (mm.routers[0].weight[0] - mm.router_pub.weight[0]) @ mu_i[l] + b[l]
        assert torch.allclose(gp, -gi, atol=1e-4) and gi > 0


@pytest.mark.parametrize("full_ffn", [False, True])
def test_bf16_base_forward(full_ffn):
    """bf16 base weights + fp32 trainable params, no autocast (router-init path) must run (regression)."""
    base = make_model("tiny-olmo2").to(torch.bfloat16)
    m = upcycle(base, ["public", "a"], LoraCfg(rank=4, alpha=8, full_ffn=full_ffn), GatingCfg(top_k=-1))
    ids, attn = rand_batch(base.config.vocab_size)
    with torch.no_grad():
        out = m(input_ids=ids, attention_mask=attn).logits
    assert torch.isfinite(out.float()).all()


def test_merge_refuses_mismatched_public_router(tmp_path):
    base = make_model("tiny-olmo2")
    m = train_few_steps(two_expert(base, "math", 0), slot=1, steps=1)
    pub = str(tmp_path / "pub.safetensors"); dump_public_router(m, pub)
    rel = release_expert(m, 1, str(tmp_path / "rel"), {"owner": "math", "lora": {"rank": 8, "alpha": 16},
                                                       "router_init": {"public_router_sha256": "0" * 64}})
    with pytest.raises(ValueError, match="public router"):
        load_merged(None, pub, [rel], base_model=copy.deepcopy(base))
    from flexdp.data.loaders import file_sha256
    rel2 = release_expert(m, 1, str(tmp_path / "rel2"), {"owner": "math", "lora": {"rank": 8, "alpha": 16},
                                                         "router_init": {"public_router_sha256": file_sha256(pub)}})
    load_merged(None, pub, [rel2], base_model=copy.deepcopy(base))  # matching hash: fine
