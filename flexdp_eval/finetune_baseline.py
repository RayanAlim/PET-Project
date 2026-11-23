"""Plain (non-private, non-MoE) fine-tune of a public model on one owner's train set.

Used to validate the harness before the MoE exists ("is leakage measurable at
eps = inf?"). One document per sequence, padded, never packed.

    python -m flexdp_eval.finetune_baseline --base HuggingFaceTB/SmolLM2-135M \
        --train data/v3/resp/train.jsonl --out runs/ft-resp-smol --epochs 3
"""
import argparse
import json
import math
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .run_eval import pick_device, read_jsonl
from .score import _encode, _pad, _pad_id


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    dev = pick_device()
    tok = AutoTokenizer.from_pretrained(args.base)
    model = AutoModelForCausalLM.from_pretrained(args.base, torch_dtype=torch.float32).to(dev)
    seqs = [_encode(tok, d["text"], args.max_len)[0] for d in read_jsonl(args.train)]
    steps = args.epochs * math.ceil(len(seqs) / args.batch_size)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, s / 100) * max(0.0, 1 - s / steps))  # linear warmup + decay
    rng = np.random.default_rng(args.seed)
    model.train()
    step, t0 = 0, time.time()
    for epoch in range(args.epochs):
        order = rng.permutation(len(seqs))
        for i in range(0, len(order), args.batch_size):
            ids, mask = _pad([seqs[j] for j in order[i:i + args.batch_size]], _pad_id(tok))
            ids, mask = ids.to(dev), mask.to(dev)
            labels = ids.masked_fill(mask == 0, -100)
            loss = model(input_ids=ids, attention_mask=mask, labels=labels).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1
            if step % 100 == 0:
                print(json.dumps(dict(epoch=epoch, step=step, of=steps, loss=round(loss.item(), 4),
                                      sec=round(time.time() - t0))), flush=True)
    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    with open(f"{args.out}/train_args.json", "w") as f:
        json.dump(vars(args), f, indent=2)


if __name__ == "__main__":
    main()
