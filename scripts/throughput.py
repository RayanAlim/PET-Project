"""Throughput / memory benchmark: tokens/s for fwd+bwd(+step) of the two-expert LoRA MoE.
Modes: nondp (plain AdamW), dp (Opacus GradSampleModule + DPOptimizer; per-sample grads + clip + noise).
Fixed full-length batches (worst case). Writes JSON lines to results/throughput.jsonl."""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from flexdp.merge.load import load_base
from flexdp.model.moe import GatingCfg, LoraCfg
from flexdp.model.upcycle import upcycle, set_trainable, trainable_named_parameters
from flexdp.train.losses import per_sequence_loss
from flexdp.utils import ROOT, hardware

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--seq_len", type=int, default=1024)
ap.add_argument("--batches", default="4,8,16")
ap.add_argument("--modes", default="nondp,dp")
ap.add_argument("--rank", type=int, default=32)
ap.add_argument("--steps", type=int, default=6)
ap.add_argument("--ckpt", action="store_true", help="gradient checkpointing (non-DP only)")
a = ap.parse_args()
out = open(os.path.join(ROOT, "results", "throughput.jsonl"), "a")
for mode in a.modes.split(","):
    for bs in [int(x) for x in a.batches.split(",")]:
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        model = load_base(a.model, torch.bfloat16, "cuda")
        upcycle(model, ["public", "x"], LoraCfg(rank=a.rank, alpha=2 * a.rank), GatingCfg(top_k=-1))
        set_trainable(model, 1); model.train()
        if a.ckpt:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        params = [p for _, p in trainable_named_parameters(model)]
        opt = torch.optim.AdamW(params, lr=1e-4)
        fwd = model
        if mode == "dp":
            from opacus import GradSampleModule
            from opacus.optimizers import DPOptimizer
            fwd = GradSampleModule(model, loss_reduction="mean")
            opt = DPOptimizer(opt, noise_multiplier=1.0, max_grad_norm=1.0, expected_batch_size=bs)
        ids = torch.randint(0, model.config.vocab_size, (bs, a.seq_len), device="cuda")
        attn = torch.ones_like(ids)
        rec = {"model": a.model, "mode": mode + ("+ckpt" if a.ckpt else ""), "batch": bs, "seq_len": a.seq_len, "rank": a.rank, "hardware": hardware()}
        try:
            for i in range(a.steps + 2):
                if i == 2:
                    torch.cuda.synchronize(); t0 = time.time()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = fwd(input_ids=ids, attention_mask=attn).logits
                loss = per_sequence_loss(logits, ids, attn).mean()
                loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize(); dt = time.time() - t0
            rec.update({"tok_per_s": a.steps * bs * a.seq_len / dt, "s_per_step": dt / a.steps,
                        "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9, "ok": True})
        except torch.OutOfMemoryError:
            rec.update({"ok": False, "error": "OOM"})
        print(json.dumps(rec), flush=True); out.write(json.dumps(rec) + "\n"); out.flush()
        if mode == "dp":
            fwd._close()
        del model, opt, fwd
        if not rec.get("ok"):
            break
