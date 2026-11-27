"""Public-data bias calibration of a release (flexdp/merge/calibrate.py)."""
import copy, hashlib, json, os
import pytest, torch
from safetensors.torch import load_file

from flexdp.data.loaders import DocDataset
from flexdp.eval.quick_eval import eval_domain
from flexdp.merge.calibrate import calibrate_release, public_gaps, quantile_bias
from flexdp.merge.load import load_merged
from flexdp.merge.release import release_expert
from flexdp.model.upcycle import moe_modules
from tests.conftest import make_model, rand_batch
from tests.test_exactness import dump_public_router, train_few_steps, two_expert


def docs(n, seed, vocab=512):
    g = torch.Generator().manual_seed(seed)
    ids = [torch.randint(1, vocab, (int(torch.randint(10, 24, (1,), generator=g)),), generator=g).tolist() for _ in range(n)]
    return DocDataset(ids, [f"pub-{seed}-{i}" for i in range(n)], {})


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


@pytest.fixture
def setup(tmp_path):
    base = make_model("tiny-olmo2")
    m = train_few_steps(two_expert(base, "resp", 0), slot=1, steps=3)
    with torch.no_grad():  # a positive trained bias and large rows, so calibration has something to do
        for mm in moe_modules(m):
            mm.routers[0].weight.mul_(20.0); mm.routers[0].bias.fill_(0.0)
    pub = str(tmp_path / "pub.safetensors"); dump_public_router(m, pub)
    rel = release_expert(m, 1, str(tmp_path / "resp"), {"owner": "resp", "lora": {"rank": 8, "alpha": 16}})
    return base, pub, rel


def test_switched_off_expert_equals_base(setup):
    base, pub, rel = setup
    model = load_merged(None, pub, [rel], base_model=copy.deepcopy(base))
    public_gaps(model, docs(6, 0), 0, batch_size=3)            # leaves the expert switched off
    ids, attn = rand_batch(512, B=3, T=16)
    with torch.no_grad():
        a = model(input_ids=ids, attention_mask=attn).logits
        b = base(input_ids=ids, attention_mask=attn).logits
    assert torch.allclose(a, b, atol=1e-4)


def test_calibration_bounds_public_routing_and_only_touches_bias(setup):
    base, pub, rel = setup
    lora_sha = sha(os.path.join(rel, "lora.safetensors"))
    before = load_file(os.path.join(rel, "router.safetensors"))
    cal, val = docs(24, 1), docs(12, 2)
    model = load_merged(None, pub, [rel], base_model=copy.deepcopy(base))
    info = calibrate_release(model, rel, cal, val, 0, q_grid=(0.5, 0.9), tol_pct=-100.0, batch_size=4)  # impossible tolerance
    assert info["q"] == 0.9 and info["met_tolerance"] is False and len(info["tried"]) == 2
    after = load_file(os.path.join(rel, "router.safetensors"))
    kept = load_file(os.path.join(rel, "router_trained.safetensors"))
    assert sha(os.path.join(rel, "lora.safetensors")) == lora_sha
    L = len(moe_modules(model))
    for l in range(L):
        assert torch.equal(after[f"layers.{l}.router.weight"], before[f"layers.{l}.router.weight"])
        assert torch.equal(kept[f"layers.{l}.router.bias"], before[f"layers.{l}.router.bias"])
        assert float(after[f"layers.{l}.router.bias"]) <= 0.0
    # at every layer at most ~(1-q) of the public calibration tokens prefer the expert
    fresh = load_merged(None, pub, [rel], base_model=copy.deepcopy(base))
    bias = torch.stack([after[f"layers.{l}.router.bias"] for l in range(L)])         # [L,1]
    gaps = public_gaps(load_merged(None, pub, [rel], base_model=copy.deepcopy(base)), cal, 0, batch_size=4)
    frac = ((gaps + bias[:, None, :]) > 0).float().mean(1)
    assert float(frac.max()) <= 0.1 + 0.02
    assert torch.allclose(quantile_bias(gaps, 0.9), bias, atol=1e-5)
    # the rewritten release reproduces the recorded public perplexity, and meta.json records the choice
    assert eval_domain(fresh, val, 0, batch_size=4)["ppl"] == pytest.approx(info["public_ppl_calibrated"], rel=1e-4)
    meta = json.load(open(os.path.join(rel, "meta.json")))
    assert meta["bias_calibration"]["q"] == 0.9 and meta["owner"] == "resp"


def test_picks_smallest_q_within_tolerance(setup):
    base, pub, rel = setup
    model = load_merged(None, pub, [rel], base_model=copy.deepcopy(base))
    info = calibrate_release(model, rel, docs(24, 1), docs(12, 2), 0, q_grid=(0.9, 0.5), tol_pct=1e9, batch_size=4)
    assert info["q"] == 0.5 and info["met_tolerance"] is True and len(info["tried"]) == 1


def test_half_precision_path(setup):
    """On GPU the model runs under bf16 autocast; the gaps must come out fp32 and quantile must accept them
    (regression: job flexdp-t2-dev-v2-epochs-1122 crashed in torch.quantile on a bf16 tensor)."""
    base, pub, rel = setup
    g16 = torch.randn(2, 50, 1, generator=torch.Generator().manual_seed(0)).to(torch.bfloat16)
    assert torch.equal(quantile_bias(g16, 0.9), quantile_bias(g16.float(), 0.9))
    model = load_merged(None, pub, [rel], base_model=copy.deepcopy(base))
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        gaps = public_gaps(model, docs(6, 0), 0, batch_size=3)
    assert gaps.dtype == torch.float32 and torch.isfinite(gaps).all()
    ref = public_gaps(load_merged(None, pub, [rel], base_model=copy.deepcopy(base)), docs(6, 0), 0, batch_size=3)
    # bf16 activations, fp32 router arithmetic: same values up to half-precision noise
    assert torch.corrcoef(torch.stack([gaps.flatten(), ref.flatten()]))[0, 1] > 0.999
    assert float((gaps - ref).abs().max()) < 0.05 * float(ref.abs().max())


def test_merge_calibration_uses_one_q_for_all_owners(tmp_path):
    """calibrate_merge: both owners get the public-quantile bias at the SAME q (chosen on the merged model); rows and
    LoRA are untouched, the previous router file is kept, and the choice is recorded in each release's meta.json."""
    from flexdp.merge.calibrate import calibrate_merge
    base = make_model("tiny-olmo2")
    rels, pub = [], str(tmp_path / "pub.safetensors")
    for o, s, scale in (("resp", 0, 20.0), ("gen", 1, 5.0)):
        m = train_few_steps(two_expert(copy.deepcopy(base), o, s), slot=1, steps=3)
        with torch.no_grad():
            for mm in moe_modules(m):
                mm.routers[0].weight.mul_(scale); mm.routers[0].bias.fill_(-0.1 * (s + 1))
        if not rels:
            dump_public_router(m, pub)
        rels.append(release_expert(m, 1, str(tmp_path / o), {"owner": o, "lora": {"rank": 8, "alpha": 16}}))
    before = [load_file(os.path.join(r, "router.safetensors")) for r in rels]
    lora = [sha(os.path.join(r, "lora.safetensors")) for r in rels]
    cal, val = docs(24, 1), docs(12, 2)
    model = load_merged(None, pub, rels, base_model=copy.deepcopy(base))
    info = calibrate_merge(model, rels, cal, val, 0, q_grid=(0.5, 0.9), tol_pct=-100.0, batch_size=4)   # impossible tolerance
    assert info["q"] == 0.9 and info["met_tolerance"] is False and info["n_owners"] == 2 and len(info["tried"]) == 2
    L = len(moe_modules(model))
    gaps = public_gaps(load_merged(None, pub, rels, base_model=copy.deepcopy(base)), cal, 0, batch_size=4)   # [L,tokens,2]
    want = quantile_bias(gaps, 0.9)
    for i, r in enumerate(rels):
        after = load_file(os.path.join(r, "router.safetensors"))
        kept = load_file(os.path.join(r, "router_pre_merge_cal.safetensors"))
        assert sha(os.path.join(r, "lora.safetensors")) == lora[i]
        for l in range(L):
            assert torch.equal(after[f"layers.{l}.router.weight"], before[i][f"layers.{l}.router.weight"])
            assert torch.equal(kept[f"layers.{l}.router.bias"], before[i][f"layers.{l}.router.bias"])
        got = torch.stack([after[f"layers.{l}.router.bias"] for l in range(L)])[:, 0]
        assert torch.allclose(got, want[:, i], atol=1e-5)
        meta = json.load(open(os.path.join(r, "meta.json")))
        assert meta["bias_calibration_merge"]["q"] == 0.9 and meta["owner"] == ("resp", "gen")[i]
    # the rewritten releases reproduce the recorded merged public perplexity
    fresh = load_merged(None, pub, rels, base_model=copy.deepcopy(base))
    assert eval_domain(fresh, val, 0, batch_size=4)["ppl"] == pytest.approx(info["public_ppl_merged_calibrated"], rel=1e-4)
    # a reachable tolerance stops at the first q that meets it
    info2 = calibrate_merge(load_merged(None, pub, rels, base_model=copy.deepcopy(base)), rels, cal, val, 0, q_grid=(0.5, 0.9), tol_pct=1e9, batch_size=4)
    assert info2["q"] == 0.5 and info2["met_tolerance"] is True


def test_tighten_only_never_loosens_the_trained_bias(setup):
    """tighten_only: per layer the calibrated bias is min(trained bias, public-quantile bias). Layers trained under a
    tighter gate than the quantile keep it; a re-calibration of the calibrated release still refers to the trained bias
    (router_trained.safetensors), not to the bias of the first calibration."""
    base, pub, rel = setup
    from safetensors.torch import save_file
    rp = os.path.join(rel, "router.safetensors")
    t = load_file(rp)
    L = sum(k.endswith("router.bias") for k in t)
    for l in range(0, L, 2):                                   # every other layer was trained under a very tight gate
        t[f"layers.{l}.router.bias"] = torch.full((1,), -50.0)
    save_file(t, rp)
    trained = torch.stack([t[f"layers.{l}.router.bias"] for l in range(L)])[:, 0]
    cal, val = docs(24, 1), docs(12, 2)
    want = quantile_bias(public_gaps(load_merged(None, pub, [rel], base_model=copy.deepcopy(base)), cal, 0, batch_size=4), 0.5)[:, 0]
    assert (want[0::2] > -50.0).all() and (want[1::2] < trained[1::2]).any()        # the quantile would loosen the even layers
    info = calibrate_release(load_merged(None, pub, [rel], base_model=copy.deepcopy(base)), rel, cal, val, 0,
                             q_grid=(0.5,), tol_pct=1e9, batch_size=4, tighten_only=True)
    got = torch.stack([load_file(rp)[f"layers.{l}.router.bias"] for l in range(L)])[:, 0]
    assert torch.allclose(got, torch.minimum(trained, want), atol=1e-5) and (got <= trained + 1e-6).all()
    assert torch.equal(got[0::2], trained[0::2])
    assert info["tighten_only"] is True and info["tighten_reference"] == "bias in the release"
    assert info["n_layers_kept_at_reference"] == int((trained <= want).sum())
    # second calibration at a looser quantile: the reference is still the trained bias, so nothing gets looser than it,
    # and layers the first calibration tightened may relax back, but only as far as min(trained, new quantile)
    want2 = quantile_bias(public_gaps(load_merged(None, pub, [rel], base_model=copy.deepcopy(base)), cal, 0, batch_size=4), 0.1)[:, 0]
    info2 = calibrate_release(load_merged(None, pub, [rel], base_model=copy.deepcopy(base)), rel, cal, val, 0,
                              q_grid=(0.1,), tol_pct=1e9, batch_size=4, tighten_only=True)
    got2 = torch.stack([load_file(rp)[f"layers.{l}.router.bias"] for l in range(L)])[:, 0]
    assert info2["tighten_reference"] == "router_trained.safetensors"
    assert torch.allclose(got2, torch.minimum(trained, want2), atol=1e-5)
    # without the option the quantile replaces the trained bias, tighter or not (the behaviour of every earlier run)
    calibrate_release(load_merged(None, pub, [rel], base_model=copy.deepcopy(base)), rel, cal, val, 0, q_grid=(0.5,), tol_pct=1e9, batch_size=4)
    got3 = torch.stack([load_file(rp)[f"layers.{l}.router.bias"] for l in range(L)])[:, 0]
    assert torch.allclose(got3, want, atol=1e-5) and (got3[0::2] > trained[0::2]).all()


def test_merge_calibration_tighten_only(tmp_path):
    """calibrate_merge(tighten_only=True): no owner's bias gets looser than the one in the release it came with."""
    from flexdp.merge.calibrate import calibrate_merge
    base = make_model("tiny-olmo2")
    rels, pub = [], str(tmp_path / "pub.safetensors")
    for o, s, b in (("resp", 0, -50.0), ("gen", 1, 0.0)):       # resp arrives with a very tight gate, gen with an open one
        m = train_few_steps(two_expert(copy.deepcopy(base), o, s), slot=1, steps=3)
        with torch.no_grad():
            for mm in moe_modules(m):
                mm.routers[0].weight.mul_(20.0); mm.routers[0].bias.fill_(b)
        if not rels:
            dump_public_router(m, pub)
        rels.append(release_expert(m, 1, str(tmp_path / o), {"owner": o, "lora": {"rank": 8, "alpha": 16}}))
    cal, val = docs(24, 1), docs(12, 2)
    model = load_merged(None, pub, rels, base_model=copy.deepcopy(base))
    L = len(moe_modules(model))
    want = quantile_bias(public_gaps(load_merged(None, pub, rels, base_model=copy.deepcopy(base)), cal, 0, batch_size=4), 0.5)
    info = calibrate_merge(model, rels, cal, val, 0, q_grid=(0.5,), tol_pct=1e9, batch_size=4, tighten_only=True)
    got = [torch.stack([load_file(os.path.join(r, "router.safetensors"))[f"layers.{l}.router.bias"] for l in range(L)])[:, 0] for r in rels]
    assert torch.equal(got[0], torch.full((L,), -50.0))                               # kept: the quantile would have loosened it
    assert torch.allclose(got[1], torch.minimum(torch.zeros(L), want[:, 1]), atol=1e-5)
    metas = [json.load(open(os.path.join(r, "meta.json")))["bias_calibration_merge"] for r in rels]
    assert info["tighten_only"] is True and metas[0]["n_layers_kept_at_reference"] == L
