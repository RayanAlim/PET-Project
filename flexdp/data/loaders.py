"""Pluggable dataset-shard loader against docs/04 §2.

A shard = Parquet/Arrow with one record per document:
  doc_id (str), owner (str), split (train|heldout|mia_pool), input_ids (list[int]) OR text (str), source (str)
If `input_ids` is present (Track 2's pre-tokenized format) it is used as-is (truncated to seq_len if needed);
otherwise `text` is tokenized with the base model's tokenizer and cached under data/tok/.

Privacy invariant: ONE DOCUMENT = ONE SEQUENCE. No packing. Long docs are truncated (or dropped).
Canaries (doc_id prefix 'canary_') are never filtered.
"""
import hashlib, os
from dataclasses import dataclass
from typing import List, Optional, Sequence
import pyarrow as pa, pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset

STANDIN_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "standin")
TOK_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "tok")


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_shard(spec: str) -> str:
    """'standin:math' -> data/standin/math.parquet; otherwise a path."""
    if spec.startswith("standin:"):
        return os.path.abspath(os.path.join(STANDIN_DIR, spec.split(":", 1)[1] + ".parquet"))
    return spec


class DocDataset(Dataset):
    def __init__(self, input_ids: List[List[int]], doc_ids: List[str], meta: dict):
        self.input_ids, self.doc_ids, self.meta = input_ids, doc_ids, meta

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, i):
        return torch.tensor(self.input_ids[i], dtype=torch.long)

    def n_tokens(self):
        return sum(len(x) for x in self.input_ids)


def load_docs(spec: str, split: str, tokenizer, seq_len: int, doc_subset: Optional[Sequence[str]] = None,
              long_doc_policy: str = "truncate", max_docs: Optional[int] = None, min_tokens: int = 2,
              tokenizer_slug: Optional[str] = None) -> DocDataset:
    path = resolve_shard(spec)
    cols = pq.read_schema(path).names
    tbl = pq.read_table(path, filters=[("split", "==", split)])
    if "input_ids" in cols:
        ids = tbl.column("input_ids").to_pylist()
    else:
        slug = tokenizer_slug or tokenizer.name_or_path.replace("/", "__")
        cache = os.path.join(TOK_DIR, slug, f"{os.path.basename(path)}.{split}.parquet")
        if os.path.exists(cache) and os.path.getmtime(cache) >= os.path.getmtime(path):
            ids = pq.read_table(cache).column("input_ids").to_pylist()
        else:
            texts = tbl.column("text").to_pylist()
            ids = []
            for i in range(0, len(texts), 512):
                enc = tokenizer(texts[i:i + 512], add_special_tokens=True, truncation=False)["input_ids"]
                eos = tokenizer.eos_token_id
                ids.extend([e + [eos] if eos is not None else e for e in enc])  # doc boundary token
            os.makedirs(os.path.dirname(cache), exist_ok=True)
            pq.write_table(pa.table({"doc_id": tbl.column("doc_id"), "input_ids": ids}), cache)
    doc_ids = tbl.column("doc_id").to_pylist()
    keep_ids, keep_docs, n_trunc, n_drop = [], [], 0, 0
    subset = set(doc_subset) if doc_subset is not None else None
    for d, x in zip(doc_ids, ids):
        if subset is not None and d not in subset:
            continue
        if len(x) > seq_len:
            if long_doc_policy == "drop" and not d.startswith("canary_"):
                n_drop += 1
                continue
            x = x[:seq_len]
            n_trunc += 1
        if len(x) < min_tokens:
            n_drop += 1
            continue
        keep_ids.append(x); keep_docs.append(d)
        if max_docs and len(keep_ids) >= max_docs:
            break
    meta = {"shard": path, "split": split, "n_docs": len(keep_ids), "n_truncated": n_trunc, "n_dropped": n_drop,
            "seq_len": seq_len, "long_doc_policy": long_doc_policy}
    ds = DocDataset(keep_ids, keep_docs, meta)
    meta["n_tokens"] = ds.n_tokens()
    return ds


def make_collate(pad_id: int):
    def collate(batch):
        if len(batch) == 0:
            return torch.zeros(0, 1, dtype=torch.long), torch.zeros(0, 1, dtype=torch.long)
        T = max(len(x) for x in batch)
        ids = torch.full((len(batch), T), pad_id, dtype=torch.long)
        attn = torch.zeros((len(batch), T), dtype=torch.long)
        for i, x in enumerate(batch):
            ids[i, :len(x)] = x
            attn[i, :len(x)] = 1
        return ids, attn
    return collate


def batches(ds: DocDataset, batch_size: int, pad_id: int, sort_by_len=True):
    """Deterministic eval batches (length-sorted to cut padding)."""
    order = sorted(range(len(ds)), key=lambda i: len(ds.input_ids[i])) if sort_by_len else range(len(ds))
    order = list(order)
    col = make_collate(pad_id)
    for i in range(0, len(order), batch_size):
        yield col([ds[j] for j in order[i:i + batch_size]])
