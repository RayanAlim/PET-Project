"""Perplexity and expert gate weight of standalone releases on own held-out text, C4 and PubMed, with the released
bias and with the bias the expert was trained under (router_trained.safetensors). (CPU, exploratory; no training, no
privacy cost; held-out owner text is used for measurement only, nothing here is a tuned setting of a DP run.)

Why: the PubMed-aware recipe (v4p) and recipe v4 were released at different calibration quantiles (0.999 and 0.99), so
the job's own tables confound the router direction with the tightness of the gate. Release names ending in "released"
are also scored with the bias as built. Values are (perplexity, mean gate weight of the owner's expert over layers and
tokens); sequences are [BOS] + ids + [EOS], truncated to seq_len; the first n docs of each file.
"""
import argparse, json, math, os, torch
import torch.nn.functional as F
from safetensors.torch import load_file
from flexdp.eval.hooks import capture_router_logits
from flexdp.merge.load import load_base, load_standalone, read_meta
from flexdp.model.upcycle import moe_modules
from flexdp.train.trainer import tokenizer_for
ap = argparse.ArgumentParser()
ap.add_argument("--base", default="HuggingFaceTB/SmolLM2-135M"); ap.add_argument("--public_router", required=True)
ap.add_argument("--release", action="append", required=True); ap.add_argument("--data", default="data/track2_v2")
ap.add_argument("--n", type=int, default=50); ap.add_argument("--seq_len", type=int, default=256); ap.add_argument("--out")
a = ap.parse_args(); tok, _ = tokenizer_for(a.base)
jl = lambda p, n: [json.loads(l)["text"] for i, l in enumerate(open(p)) if i < n]
pub = {"c4": jl(f"{a.data}/public/c4.jsonl", a.n), "pubmed": jl(f"{a.data}/public/pubmed.jsonl", a.n)}
@torch.no_grad()
def stats(model, texts):
    nll = n = 0.0; w = []
    with capture_router_logits(model) as cap:
        for t in texts:
            ids = torch.tensor([[tok.bos_token_id] + tok(t, add_special_tokens=False)["input_ids"][: a.seq_len - 2] + [tok.eos_token_id]])
            lg = model(input_ids=ids).logits[0, :-1].float()
            nll += float(F.cross_entropy(lg, ids[0, 1:], reduction="sum")); n += ids.shape[1] - 1
            w.append(float(torch.softmax(cap.logits().float(), -1)[..., 1].mean()))
    return round(math.exp(nll / n), 3), round(sum(w) / len(w), 3)
@torch.no_grad()
def base_ppl(model, texts):
    nll = n = 0.0
    for t in texts:
        ids = torch.tensor([[tok.bos_token_id] + tok(t, add_special_tokens=False)["input_ids"][: a.seq_len - 2] + [tok.eos_token_id]])
        nll += float(F.cross_entropy(model(input_ids=ids).logits[0, :-1].float(), ids[0, 1:], reduction="sum")); n += ids.shape[1] - 1
    return round(math.exp(nll / n), 3)
base = load_base(a.base, device="cpu").eval()
out = {"base": {g: base_ppl(base, t) for g, t in pub.items()}}; print("base", out["base"], flush=True)
del base
for spec in a.release:
    name, d = spec.split("=", 1); owner = read_meta(d)["owner"]
    model = load_standalone(a.base, a.public_router, d, device="cpu").eval()
    groups = {"own": jl(f"{a.data}/{owner}/heldout.jsonl", a.n), **pub}
    out[name] = {g: stats(model, t) for g, t in groups.items()}; print(name, out[name], flush=True)
    if name.endswith("released") and os.path.exists(f"{d}/router_trained.safetensors"):
        tr = load_file(f"{d}/router_trained.safetensors")
        with torch.no_grad():
            for l, m in enumerate(moe_modules(model)): m.routers[0].bias.copy_(tr[f"layers.{l}.router.bias"])
        k = name.replace("released", "as built"); out[k] = {g: stats(model, t) for g, t in groups.items()}; print(k, out[k], flush=True)
    del model
if a.out: json.dump({"args": vars(a), "ppl_and_expert_gate_weight": out}, open(a.out, "w"), indent=1)
