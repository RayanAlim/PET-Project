"""Per-sample gradient verification (docs/03 Phase D). A mismatch silently invalidates the DP guarantee."""
import copy
import pytest, torch
from opacus import GradSampleModule
from opacus.optimizers import DPOptimizer

from tests.conftest import make_model
from flexdp.model.moe import GatingCfg, LoraCfg
from flexdp.model.upcycle import upcycle, set_trainable, moe_modules, trainable_named_parameters
from flexdp.train.losses import per_sequence_loss


def setup_model(kind, seed=0):
    base = make_model(kind)
    m = upcycle(copy.deepcopy(base), ["public", "math"], LoraCfg(rank=4, alpha=8), GatingCfg(top_k=-1, bias_init=-0.3))
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for mm in moe_modules(m):
            mm.router_pub.weight.copy_(torch.randn(mm.router_pub.weight.shape, generator=g) * 0.3)
            mm.routers[0].weight.copy_(torch.randn(mm.routers[0].weight.shape, generator=g) * 0.3)
            for proj in ("gate_proj", "up_proj", "down_proj"):  # nonzero B so dL/dA != 0
                lb = getattr(mm.experts[1], proj).lora_B.weight
                lb.copy_(torch.randn(lb.shape, generator=g) * 0.02)
    set_trainable(m, 1)
    return m.train()


def ragged_batch(vocab, B=6, T=20, seed=3):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, vocab, (B, T), generator=g)
    lens = [T, T - 3, T - 7, 5, T - 1, 9][:B]
    attn = torch.zeros(B, T, dtype=torch.long)
    for i, L in enumerate(lens):
        attn[i, :L] = 1
    return ids, attn


def reference_grads(model, ids, attn):
    named = trainable_named_parameters(model)
    out = []
    for j in range(ids.shape[0]):
        model.zero_grad(set_to_none=True)
        loss = per_sequence_loss(model(input_ids=ids[j:j + 1], attention_mask=attn[j:j + 1]).logits,
                                 ids[j:j + 1], attn[j:j + 1]).mean()
        loss.backward()
        out.append({n: p.grad.detach().clone() for n, p in named})
    model.zero_grad(set_to_none=True)
    return out


@pytest.mark.parametrize("kind", ["tiny-olmo2", "smollm2-135m"])
def test_opacus_per_sample_grads_match(kind):
    torch.manual_seed(0)
    m = setup_model(kind)
    ids, attn = ragged_batch(m.config.vocab_size)
    ref = reference_grads(m, ids, attn)
    gsm = GradSampleModule(m, loss_reduction="mean")
    loss = per_sequence_loss(gsm(input_ids=ids, attention_mask=attn).logits, ids, attn).mean()
    loss.backward()
    named = trainable_named_parameters(m)
    assert len(named) > 0
    for n, p in named:
        assert getattr(p, "grad_sample", None) is not None, f"no grad_sample for trainable {n}"
        assert p.grad_sample.shape[0] == ids.shape[0]
        for j in range(ids.shape[0]):
            r, gsj = ref[j][n], p.grad_sample[j]
            assert torch.allclose(gsj, r, rtol=1e-3, atol=1e-6 + 1e-3 * r.abs().max().item()), \
                f"{n}[{j}] max err {(gsj - r).abs().max().item():.3e} (ref max {r.abs().max().item():.3e})"
    # coverage: frozen params (incl. router_pub) have no grad / grad_sample
    for n, p in m.named_parameters():
        if not p.requires_grad:
            assert p.grad is None and getattr(p, "grad_sample", None) is None, n
    gsm._close()


def test_clipped_aggregate_noise0():
    torch.manual_seed(0)
    m = setup_model("tiny-olmo2")
    ids, attn = ragged_batch(m.config.vocab_size)
    B = ids.shape[0]
    ref = reference_grads(m, ids, attn)
    named = trainable_named_parameters(m)
    norms = torch.stack([torch.sqrt(sum((ref[j][n] ** 2).sum() for n, _ in named)) for j in range(B)])
    C = float(norms.median())  # ensure some samples are clipped, some not
    expected = {n: sum(ref[j][n] * min(1.0, C / (norms[j].item() + 1e-6)) for j in range(B)) / B for n, _ in named}
    gsm = GradSampleModule(m, loss_reduction="mean")
    opt = DPOptimizer(torch.optim.SGD([p for _, p in named], lr=1.0), noise_multiplier=0.0, max_grad_norm=C,
                      expected_batch_size=B)
    before = {n: p.detach().clone() for n, p in named}
    loss = per_sequence_loss(gsm(input_ids=ids, attention_mask=attn).logits, ids, attn).mean()
    loss.backward()
    opt.step()
    for n, p in named:
        upd = before[n] - p.detach()
        assert torch.allclose(upd, expected[n], rtol=1e-3, atol=1e-7 + 1e-3 * expected[n].abs().max().item()), n
    gsm._close()


def test_r1_router_not_clipped():
    """R1: only LoRA in the DP optimizer; router p.grad must be the ordinary (unclipped, noiseless) mean grad."""
    torch.manual_seed(0)
    m = setup_model("tiny-olmo2")
    ids, attn = ragged_batch(m.config.vocab_size)
    B = ids.shape[0]
    ref = reference_grads(m, ids, attn)
    named = trainable_named_parameters(m)
    lora = [(n, p) for n, p in named if ".routers." not in n]
    router = [(n, p) for n, p in named if ".routers." in n]
    gsm = GradSampleModule(m, loss_reduction="mean")
    opt = DPOptimizer(torch.optim.SGD([p for _, p in lora], lr=0.0), noise_multiplier=5.0, max_grad_norm=1e-4,
                      expected_batch_size=B)
    loss = per_sequence_loss(gsm(input_ids=ids, attention_mask=attn).logits, ids, attn).mean()
    loss.backward()
    opt.pre_step()  # clip + noise applied to LoRA grads only
    for n, p in router:
        mean_ref = sum(ref[j][n] for j in range(B)) / B
        assert torch.allclose(p.grad, mean_ref, rtol=1e-3, atol=1e-7 + 1e-3 * mean_ref.abs().max().item()), n
    gsm._close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="bf16 drift check needs CUDA")
def test_bf16_grad_sample_drift():
    torch.manual_seed(0)
    m32 = setup_model("smollm2-135m").cuda()
    ids, attn = ragged_batch(m32.config.vocab_size)
    ids, attn = ids.cuda(), attn.cuda()
    res = {}
    for amp in (False, True):
        m = copy.deepcopy(m32)
        gsm = GradSampleModule(m, loss_reduction="mean")
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            logits = gsm(input_ids=ids, attention_mask=attn).logits
        per_sequence_loss(logits, ids, attn).mean().backward()
        res[amp] = {n: p.grad_sample.float().clone() for n, p in trainable_named_parameters(m)}
        gsm._close()
    names = list(res[False])
    B = ids.shape[0]
    # what DP clipping sees: the JOINT per-sample gradient over all private params
    J = {amp: torch.cat([res[amp][n].reshape(B, -1) for n in names], 1) for amp in (False, True)}
    joint_rel = ((J[True] - J[False]).norm(dim=1) / J[False].norm(dim=1)).tolist()
    joint_cos = torch.nn.functional.cosine_similarity(J[True], J[False], dim=1).tolist()
    norm_ratio = (J[True].norm(dim=1) / J[False].norm(dim=1)).tolist()
    per_param = {n: ((res[True][n] - res[False][n]).norm() / res[False][n].norm().clamp(min=1e-12)).item() for n in names}
    groups = {}
    for n, v in per_param.items():
        k = "router.bias" if n.endswith("bias") else ("router.weight" if ".routers." in n else n.split(".")[-2] + "." + n.split(".")[-3])
        groups.setdefault(k, []).append(v)
    diag = {"joint_rel_drift": joint_rel, "joint_cos": joint_cos, "norm_ratio_bf16_over_fp32": norm_ratio,
            "per_group_median_rel_drift": {k: sorted(v)[len(v) // 2] for k, v in groups.items()},
            "per_group_max_rel_drift": {k: max(v) for k, v in groups.items()}}
    import json, os
    os.makedirs("results", exist_ok=True)
    json.dump(diag, open("results/bf16_drift.json", "w"), indent=1)
    print("BF16DIAG", json.dumps({k: (v if not isinstance(v, list) else [round(x, 4) for x in v]) for k, v in diag.items()}))
    # Criterion (what DP clipping sees): direction of the joint per-sample grad and its norm (=> clip factor).
    # Router-only grads drift ~25% (median) in bf16 because they depend on M_i(x)-M_pub(x), a small difference of
    # bf16 outputs; documented in NOTES.md as a utility (not privacy) limitation.
    assert min(joint_cos) > 0.99 and max(abs(r - 1) for r in norm_ratio) < 0.1, f"bf16 per-sample grads drift: {diag}"




@pytest.mark.xfail(strict=True, reason="Opacus hooks + HF gradient checkpointing: grad_sample is None. DP mode forbids checkpointing.")
@pytest.mark.parametrize("kind", ["tiny-olmo2"])
def test_per_sample_grads_with_grad_checkpointing(kind):
    """Gradient checkpointing recomputes forwards; Opacus grad_samples are NOT produced (verified: xfail strict)."""
    torch.manual_seed(0)
    m = setup_model(kind)
    ids, attn = ragged_batch(m.config.vocab_size)
    ref = reference_grads(m, ids, attn)
    m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    m.train()
    gsm = GradSampleModule(m, loss_reduction="mean")
    loss = per_sequence_loss(gsm(input_ids=ids, attention_mask=attn).logits, ids, attn).mean()
    loss.backward()
    for n, p in trainable_named_parameters(m):
        gs = p.grad_sample
        assert gs is not None and gs.shape[0] == ids.shape[0], f"{n}: {None if gs is None else gs.shape}"
        for j in range(ids.shape[0]):
            r = ref[j][n]
            assert torch.allclose(gs[j], r, rtol=1e-3, atol=1e-6 + 1e-3 * r.abs().max().item()), n
    gsm._close()


def test_dp_refuses_grad_checkpointing():
    from flexdp.train.dp import train_dp
    with pytest.raises(ValueError, match="checkpointing"):
        train_dp({"dp": {"logical_batch": 4, "noise_multiplier": 1.0}, "train": {"lr": 1e-3, "grad_checkpointing": True}},
                 None, [0] * 8, 0, [], [], None, None, {}, "cpu", False, 0.0)
