"""Per-sample loss = that sequence's mean token loss over its own non-pad tokens.
Batch loss = mean over samples.  NEVER use HF `labels=` loss (it normalises over all batch tokens,
coupling samples, which breaks per-sample DP)."""
import torch
import torch.nn.functional as F


def per_sequence_loss(logits, input_ids, attention_mask, token_chunk: int = 0):
    """logits [B,T,V], input_ids [B,T], attention_mask [B,T] -> loss per sequence [B] (fp32)."""
    lg = logits[:, :-1]
    tgt = input_ids[:, 1:]
    mask = attention_mask[:, 1:].to(torch.float32)
    B, T1, V = lg.shape
    ce = F.cross_entropy(lg.reshape(-1, V).float(), tgt.reshape(-1), reduction="none").view(B, T1)
    return (ce * mask).sum(1) / mask.sum(1).clamp(min=1.0)


def token_nll_sum(logits, input_ids, attention_mask):
    """For perplexity: (sum NLL over valid tokens, count) — token-weighted."""
    lg = logits[:, :-1]
    tgt = input_ids[:, 1:]
    mask = attention_mask[:, 1:].to(torch.float32)
    B, T1, V = lg.shape
    ce = F.cross_entropy(lg.reshape(-1, V).float(), tgt.reshape(-1), reduction="none").view(B, T1)
    return (ce * mask).sum().item(), mask.sum().item()
