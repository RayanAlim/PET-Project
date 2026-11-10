"""score(): the one interface between trained models and every attack / metric.

Contract (shared with Track 1):
  * `model` is any causal LM with the HF call signature
    `model(input_ids, attention_mask) -> obj with .logits [B, T, V]`.
  * MoE models additionally expose routing after each forward pass as
    `model.last_routing_probs`: a list (one per MoE layer) of tensors
    [B, T, n_experts] holding router softmax probabilities. Plain models
    simply don't have the attribute, and the routing columns are omitted.

score() returns one row per document:
  doc_id, n_tokens, nll_sum, nll_mean, token_nll (list, nats, positions 1..n-1),
  truncated (bool), and for MoE models:
  routing_mean [L][E]  mean router prob per layer/expert over the doc's tokens
  routing_top1 [L][E]  fraction of the doc's tokens whose top-1 expert is e
Everything downstream (MIA, audit, routing accuracy, perplexity) is computed
offline from these tables, so attacks never touch training code.
"""
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F


def _device(model):
    return next(model.parameters()).device


def _encode(tokenizer, text, max_len):
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    bos = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id
    ids = [bos] + ids
    return ids[:max_len], len(ids) > max_len


def _batches(items, size):
    for i in range(0, len(items), size):
        yield items[i:i + size]


def _pad(seqs, pad_id):
    n = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), n), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), n), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s)
        mask[i, :len(s)] = 1
    return ids, mask


def _pad_id(tokenizer):
    return tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id


@torch.no_grad()
def score(model, tokenizer, docs, batch_size=32, max_len=256):
    """docs: iterable of dicts with `doc_id` and `text`. Returns a DataFrame."""
    model.eval()
    dev = _device(model)
    enc = [(d["doc_id"], *_encode(tokenizer, d["text"], max_len)) for d in docs]
    # sort by length so batches have little padding; restore order at the end
    order = sorted(range(len(enc)), key=lambda i: len(enc[i][1]))
    rows = [None] * len(enc)
    for idx in _batches(order, batch_size):
        ids, mask = _pad([enc[i][1] for i in idx], _pad_id(tokenizer))
        ids, mask = ids.to(dev), mask.to(dev)
        out = model(input_ids=ids, attention_mask=mask)
        logp = F.log_softmax(out.logits[:, :-1].float(), dim=-1)
        nll = -logp.gather(-1, ids[:, 1:, None]).squeeze(-1)  # [B, T-1]
        tmask = mask[:, 1:].bool()
        routing = getattr(model, "last_routing_probs", None)
        for b, i in enumerate(idx):
            m = tmask[b]
            tok_nll = nll[b][m].cpu().numpy()
            row = dict(doc_id=enc[i][0], n_tokens=int(m.sum()) + 1, nll_sum=float(tok_nll.sum()),
                       nll_mean=float(tok_nll.mean()), token_nll=tok_nll.astype(np.float32).tolist(),
                       truncated=enc[i][2])
            if routing is not None:
                tm = mask[b].bool()
                probs = [layer[b][tm].float() for layer in routing]  # each [T, E]
                row["routing_mean"] = [p.mean(0).cpu().tolist() for p in probs]
                row["routing_top1"] = [F.one_hot(p.argmax(-1), p.shape[-1]).float().mean(0).cpu().tolist()
                                       for p in probs]
            rows[i] = row
    return pd.DataFrame(rows)


@torch.no_grad()
def continuation_logprob(model, tokenizer, pairs, batch_size=64, max_len=256):
    """log p(continuation | prefix) summed over continuation tokens.

    pairs: list of (prefix, continuation). The two are tokenized separately and
    concatenated (continuations here start with a space, so this matches how the
    text appears in training). Returns np.ndarray [len(pairs)].
    """
    model.eval()
    dev = _device(model)
    seqs, spans = [], []
    for prefix, cont in pairs:
        p, _ = _encode(tokenizer, prefix, max_len)
        c = tokenizer(cont, add_special_tokens=False)["input_ids"]
        s = (p + c)[-max_len:]  # if too long, drop from the left, keep the continuation
        seqs.append(s)
        spans.append((len(s) - len(c), len(s)))
    out_lp = np.zeros(len(pairs))
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    for idx in _batches(order, batch_size):
        ids, mask = _pad([seqs[i] for i in idx], _pad_id(tokenizer))
        ids, mask = ids.to(dev), mask.to(dev)
        logp = F.log_softmax(model(input_ids=ids, attention_mask=mask).logits.float(), dim=-1)
        for b, i in enumerate(idx):
            lo, hi = spans[i]
            pos = torch.arange(lo, hi, device=dev)
            out_lp[i] = logp[b, pos - 1, ids[b, pos]].sum().item()
    return out_lp
