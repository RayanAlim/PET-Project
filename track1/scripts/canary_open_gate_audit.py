"""Track 2's one-run audit on the audit canaries, with the router as released and with the gate forced onto the expert.
(CPU, exploratory; no training, no privacy cost. Needs PYTHONPATH=external/PET-Project:. for Track 2's audit().)

Why: under recipe v4 the frozen whitened router gives random-word canaries almost no expert weight
(scripts/canary_gate_diag.py), so the harness audit, which scores the model through its router, cannot see whether
the expert memorised them. Forcing the gate open scores the expert itself: every layer uses the owner's expert with
weight 1. This is a stronger adversary than the release format's forward pass (it reads the released LoRA directly),
which is a fair audit of a DP release: the guarantee covers the released weights, not only the routed model.

Score = mean token NLL of the base model minus that of the model, per canary, as in Track 2's run_eval.py; AUC is
inserted against never-inserted canaries; the lower bound is Track 2's audit() at the given delta.
"""
import argparse, json
import numpy as np
import torch
import torch.nn.functional as F
from flexdp.merge.load import load_base, load_standalone, read_meta
from flexdp.model.upcycle import moe_modules
from flexdp.train.trainer import tokenizer_for
from flexdp_eval.audit import audit

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="HuggingFaceTB/SmolLM2-135M")
ap.add_argument("--public_router", required=True)
ap.add_argument("--release", action="append", required=True, help="name=release_dir (standalone)")
ap.add_argument("--data", default="data/track2_v2")
ap.add_argument("--seq_len", type=int, default=256)
ap.add_argument("--delta", type=float, default=1e-5)
ap.add_argument("--kinds", nargs="+", default=["audit_random", "audit_record"])
ap.add_argument("--out", default=None)
a = ap.parse_args()
tok, _ = tokenizer_for(a.base)
canaries = [json.loads(l) for l in open(f"{a.data}/canary_manifest.jsonl")]


@torch.no_grad()
def nll(model, texts):
    out = []
    for t in texts:
        ids = torch.tensor([[tok.bos_token_id] + tok(t, add_special_tokens=False)["input_ids"][: a.seq_len - 2] + [tok.eos_token_id]])
        lg = model(input_ids=ids).logits[0, :-1].float()
        out.append(float(F.cross_entropy(lg, ids[0, 1:])))
    return np.array(out)


def auc(pos, neg):
    x = np.concatenate([pos, neg]); r = np.empty(len(x)); r[x.argsort()] = np.arange(1, len(x) + 1)
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


base = load_base(a.base, device="cpu").eval()
ref, out = {}, {}
for spec in a.release:
    name, d = spec.split("=", 1)
    owner = read_meta(d)["owner"]
    model = load_standalone(a.base, a.public_router, d, device="cpu").eval()
    out[name] = {}
    for kind in a.kinds:
        cs = [c for c in canaries if c["owner"] == owner and c["type"] == kind]
        texts = [c["text"] for c in cs]; inc = np.array([str(c["included"]) == "True" for c in cs])
        if (owner, kind) not in ref:
            ref[owner, kind] = nll(base, texts)
        res = {}
        for mode in ("released router", "gate forced to the expert"):
            if mode != "released router":
                for m in moe_modules(model):
                    m.gate_weights = lambda logits: torch.cat([torch.zeros_like(logits[..., :1]), torch.ones_like(logits[..., 1:])], -1)
            sc = ref[owner, kind] - nll(model, texts)
            res[mode] = {"auc": round(auc(sc[inc], sc[~inc]), 3),
                         **{f"eps_lb_{sel}": round(float(audit(sc, inc, delta=a.delta, select=sel, seed=0)["eps_lb"]), 3) for sel in ("split", "best")}}
            for m in moe_modules(model):
                m.__dict__.pop("gate_weights", None)
        out[name][kind] = res
        print(name, owner, kind, res, flush=True)
    del model
if a.out:
    json.dump({"args": vars(a), "audit": out}, open(a.out, "w"), indent=1)
