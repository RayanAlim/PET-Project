"""Init-only routing diagnostic (no training): for router_init_scale c and bias init, measure binary routing
accuracy of the two-expert model on owner vs public held-out tokens. Uses public + owner TRAIN docs for the
means (non-private; stand-in data) and HELDOUT docs for measurement."""
import argparse, json, random, sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from flexdp.data.loaders import load_docs, make_collate
from flexdp.eval.hooks import capture_router_logits
from flexdp.merge.load import load_base
from flexdp.model.moe import GatingCfg, LoraCfg
from flexdp.model.router_init import compute_router_vectors, midpoint_bias, set_router_rows
from flexdp.model.upcycle import moe_modules, upcycle
from flexdp.train.trainer import tokenizer_for

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="HuggingFaceTB/SmolLM2-135M")
ap.add_argument("--seq_len", type=int, default=256)
ap.add_argument("--n_init", type=int, default=128)
ap.add_argument("--n_eval", type=int, default=16)
ap.add_argument("--owners", default="math,code")
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
tok, pad = tokenizer_for(a.base)
col = make_collate(pad)
model = load_base(a.base, torch.float32, dev)
upcycle(model, ["public", "x"], LoraCfg(rank=4, alpha=8), GatingCfg(top_k=-1, bias_mode="fixed"))

def bat(ds, n, split_seed=0):
    idx = random.Random(split_seed).sample(range(len(ds)), min(n, len(ds)))
    sub = [ds[i] for i in idx]
    return [col(sub[i:i + 8]) for i in range(0, len(sub), 8)]

pub_tr = load_docs("standin:public", "train", tok, a.seq_len)
mu_pub, sq = compute_router_vectors(model, bat(pub_tr, a.n_init), return_stats=True)
pub_ev = bat(load_docs("standin:public", "heldout", tok, a.seq_len), a.n_eval)
out = {}
for owner in a.owners.split(","):
    mu_i = compute_router_vectors(model, bat(load_docs(f"standin:{owner}", "train", tok, a.seq_len), a.n_init))
    own_ev = bat(load_docs(f"standin:{owner}", "heldout", tok, a.seq_len), a.n_eval)
    print(owner, "cos(mu_i, mu_pub) per layer:",
          np.round(torch.nn.functional.cosine_similarity(mu_i, mu_pub, dim=1).numpy(), 3)[::4].tolist())
    for c in [float(x) for x in os.environ.get("SCALES", "1,10,100").split(",")]:
        scales = c / sq
        for bmode in ["zero", "midpoint"]:
            set_router_rows(model, mu_pub * scales.unsqueeze(1), {1: mu_i}, scales)
            b = midpoint_bias(mu_pub * scales.unsqueeze(1), mu_i * scales.unsqueeze(1), scales) if bmode == "midpoint" else torch.zeros(len(sq))
            with torch.no_grad():
                for l, m in enumerate(moe_modules(model)):
                    m.routers[0].bias.fill_(b[l].item())
            res = {}
            for name, bs, want in [("owner", own_ev, 1), ("public", pub_ev, 0)]:
                hit, tot, p1 = torch.zeros(len(sq)), 0, torch.zeros(len(sq))
                for ids, attn in bs:
                    with torch.no_grad(), capture_router_logits(model) as cap:
                        model(input_ids=ids.to(dev), attention_mask=attn.to(dev)); rl = cap.logits().cpu()
                    mk = attn.bool().unsqueeze(0)
                    hit += ((rl.argmax(-1) == want) & mk).sum((1, 2)).float()
                    p1 += (rl.softmax(-1)[..., 1] * mk).sum((1, 2))
                    tot += attn.sum().item()
                res[name] = {"acc": (hit / tot).mean().item(), "p_expert": (p1 / tot).mean().item()}
            bal = 0.5 * (res["owner"]["acc"] + res["public"]["acc"])
            out[f"{owner}/c={c}/{bmode}"] = res
            print(f"{owner:5s} c={c:<4} bias={bmode:8s} acc_owner={res['owner']['acc']:.3f} acc_pub={res['public']['acc']:.3f} "
                  f"balanced={bal:.3f}  mean p(expert) owner={res['owner']['p_expert']:.3f} pub={res['public']['p_expert']:.3f}", flush=True)
json.dump(out, open(os.environ.get("OUT", "/dev/null"), "w"), indent=1)
