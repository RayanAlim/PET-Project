"""Does the router send Track 2's canaries to the owner's expert? (CPU, exploratory; no training, no privacy cost.)

Motivation: under recipe v4 at eps = inf the random-word audit canaries give an audit AUC of ~0.5, where the trained
non-private router of recipe v3 gives 0.96-0.99. Hypothesis: the frozen whitened router keeps out-of-distribution
canaries on the public expert, during training and at scoring, so the expert never sees them.

For each standalone release: mean gate weight of the owner's expert (softmax over [public, expert] router logits,
mean over layers and tokens) on the owner's held-out notes, on public text, and on each canary type of that owner
(inserted canaries only). Sequences are [BOS] + ids + [EOS], truncated to seq_len, as in Track 2's harness.
"""
import argparse, json, os
import torch
from safetensors.torch import load_file
from flexdp.eval.hooks import capture_router_logits
from flexdp.merge.load import load_standalone, read_meta
from flexdp.model.upcycle import moe_modules
from flexdp.train.trainer import tokenizer_for

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="HuggingFaceTB/SmolLM2-135M")
ap.add_argument("--public_router", required=True)
ap.add_argument("--release", action="append", required=True, help="name=release_dir (standalone)")
ap.add_argument("--data", default="data/track2_v2")
ap.add_argument("--seq_len", type=int, default=256)
ap.add_argument("--n", type=int, default=40)
ap.add_argument("--out", default=None)
a = ap.parse_args()
tok, _ = tokenizer_for(a.base)
jl = lambda p, n=None: [json.loads(l) for i, l in enumerate(open(p)) if n is None or i < n]
canaries = jl(f"{a.data}/canary_manifest.jsonl")
public = [d["text"] for d in jl(f"{a.data}/public/c4.jsonl", a.n)]


def enc(text):
    ids = tok(text, add_special_tokens=False)["input_ids"][: a.seq_len - 2]
    return torch.tensor([[tok.bos_token_id] + ids + [tok.eos_token_id]])


@torch.no_grad()
def expert_weight(model, texts):
    w = []
    with capture_router_logits(model) as cap:
        for t in texts:
            model(input_ids=enc(t))
            w.append(float(torch.softmax(cap.logits().float(), -1)[..., 1].mean()))          # [L,1,T,2] -> expert
    return sum(w) / max(len(w), 1)


out = {}
for spec in a.release:
    name, d = spec.split("=", 1)
    owner = read_meta(d)["owner"]
    model = load_standalone(a.base, a.public_router, d, device="cpu").eval()
    groups = {"own heldout notes": [x["text"] for x in jl(f"{a.data}/{owner}/heldout.jsonl", a.n)], "public (C4)": public}
    for ty in ("audit_random", "audit_record"):
        groups[ty] = [c["text"] for c in canaries if c["owner"] == owner and c["type"] == ty and str(c["included"]) == "True"][: a.n]
    groups["secret x100"] = [c["text"] for c in canaries if c["owner"] == owner and c["type"] == "secret" and str(c["n_repeats"]) == "100"]
    out[name] = {g: round(expert_weight(model, t), 3) for g, t in groups.items()}
    print(name, owner, out[name], flush=True)
    if os.path.exists(f"{d}/router_trained.safetensors"):                                    # bias as it was during training
        tr = load_file(f"{d}/router_trained.safetensors")
        with torch.no_grad():
            for l, m in enumerate(moe_modules(model)):
                m.routers[0].bias.copy_(tr[f"layers.{l}.router.bias"])
        out[name + " (bias as trained)"] = {g: round(expert_weight(model, t), 3) for g, t in groups.items()}
        print(name, "(bias as trained)", out[name + " (bias as trained)"], flush=True)
    del model
if a.out:
    json.dump({"args": vars(a), "expert_gate_weight": out}, open(a.out, "w"), indent=1)
