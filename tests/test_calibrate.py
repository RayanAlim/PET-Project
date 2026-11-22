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
