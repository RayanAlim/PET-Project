"""Pluggable dataset-shard loader against docs/04 §2, plus Track 2's JSONL release.

A shard = Parquet/Arrow with one record per document:
  doc_id (str), owner (str), split (train|heldout|mia_pool), input_ids (list[int]) OR text (str), source (str)
If `input_ids` is present (Track 2's pre-tokenized format) it is used as-is (truncated to seq_len if needed);
otherwise `text` is tokenized with the base model's tokenizer and cached under data/tok/.

Track 2 release (flexdp_data in RayanAlim/PET-Project): spec `jsonl:<dir>` reads `<dir>/<split>.jsonl`
(fields doc_id, text, source, ...). A split can be remapped and sliced: `jsonl:<dir>?train=c4[1000:],heldout=c4[:1000]`.
These docs are encoded exactly like Track 2's score(): [BOS] + ids (BOS falls back to EOS), plus a closing EOS,
so attacks score the same sequences the expert was trained on.

Privacy invariant: ONE DOCUMENT = ONE SEQUENCE. No packing. Long docs are truncated (or dropped).
Canaries (doc_id prefix 'canary_') are never filtered.
"""
import hashlib, json, os, random, re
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


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def jsonl_source(spec: str, split: str):
    """'jsonl:<dir>[?split=name[a:b],...]' -> (path of the file backing `split`, slice)."""
    d, _, q = spec[len("jsonl:"):].partition("?")
    remap = dict(kv.split("=", 1) for kv in q.split(",")) if q else {}
    m = re.fullmatch(r"([^\[\]]+)(?:\[(-?\d*):(-?\d*)\])?", remap.get(split, split))
    if not m:
        raise ValueError(f"bad split spec {remap.get(split)!r} in {spec!r}")
    name, a, b = m.groups()
    sl = slice(int(a) if a else None, int(b) if b else None)
    d = d if os.path.isabs(d) else os.path.join(ROOT, d)
    return os.path.join(d, name + ".jsonl"), sl


def read_jsonl_rows(spec: str, split: str):
    path, sl = jsonl_source(spec, split)
    with open(path) as f:
        return [json.loads(line) for line in f][sl]


def resolve_shard(spec: str, split: str = "train") -> str:
    """'standin:math' -> data/standin/math.parquet; 'jsonl:<dir>' -> the file backing `split`; otherwise a path."""
    if spec.startswith("standin:"):
        return os.path.abspath(os.path.join(STANDIN_DIR, spec.split(":", 1)[1] + ".parquet"))
    if spec.startswith("jsonl:"):
        return jsonl_source(spec, split)[0]
    return spec


def encode_like_track2(tokenizer, texts):
    """[BOS] + ids + [EOS]; the first n+1 tokens are identical to flexdp_eval.score._encode."""
    eos = tokenizer.eos_token_id
    bos = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else eos
    out = []
    for i in range(0, len(texts), 512):
        enc = tokenizer(texts[i:i + 512], add_special_tokens=False, truncation=False)["input_ids"]
        out.extend([bos] + e + ([eos] if eos is not None else []) for e in enc)
    return out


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
              tokenizer_slug: Optional[str] = None, sample_seed: Optional[int] = None) -> DocDataset:
    """`max_docs` keeps the first docs in file order, or a seeded random sample if `sample_seed` is set
    (Track 2's heldout files are ordered by pathology, so the first n are not representative)."""
    path = resolve_shard(spec, split)
    canary = set()
    if spec.startswith("jsonl:"):
        rows = read_jsonl_rows(spec, split)
        doc_ids = [r["doc_id"] for r in rows]
        canary = {r["doc_id"] for r in rows if str(r.get("source", "")).startswith("canary")}
        ids = encode_like_track2(tokenizer, [r["text"] for r in rows])
        tbl = None
    else:
        cols = pq.read_schema(path).names
        tbl = pq.read_table(path, filters=[("split", "==", split)])
    if tbl is None:
        pass
    elif "input_ids" in cols:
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
    if tbl is not None:
        doc_ids = tbl.column("doc_id").to_pylist()
    keep_ids, keep_docs, n_trunc, n_drop = [], [], 0, 0
    subset = set(doc_subset) if doc_subset is not None else None
    order = list(range(len(doc_ids)))
    if sample_seed is not None:
        random.Random(sample_seed).shuffle(order)
    for d, x in ((doc_ids[i], ids[i]) for i in order):
        if subset is not None and d not in subset:
            continue
        if len(x) > seq_len:
            if long_doc_policy == "drop" and not (d.startswith("canary_") or d in canary):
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
            "seq_len": seq_len, "long_doc_policy": long_doc_policy, "n_canary_docs": sum(d in canary for d in keep_docs)}
    ds = DocDataset(keep_ids, keep_docs, meta)
    meta["n_tokens"] = ds.n_tokens()
    return ds


def eval_sample_seed(spec: str) -> Optional[int]:
    """Seed for subsampling eval docs: random for Track 2 JSONL (ordered files), first-n for the stand-ins
    (kept so earlier stand-in results stay comparable)."""
    return 0 if spec.startswith("jsonl:") else None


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


def in_hash_split(doc_id: str, mod: int, keep: int = 0, id_contains: Optional[str] = None) -> bool:
    """Data-independent split rule: a record belongs to the split iff sha256(doc_id) % mod == keep (and, optionally,
    its id contains `id_contains`, e.g. "-m-" for Track 2's ordinary notes so that canaries stay in training).
    It depends only on the record's own id, so splits defined this way are disjoint by construction."""
    if id_contains is not None and id_contains not in doc_id:
        return False
    return int(hashlib.sha256(doc_id.encode()).hexdigest(), 16) % mod == keep


def hash_subset(ds: "DocDataset", mod: int, keep: int = 0, id_contains: Optional[str] = None, invert: bool = False) -> "DocDataset":
    idx = [i for i, d in enumerate(ds.doc_ids) if in_hash_split(d, mod, keep, id_contains) != invert]
    return DocDataset([ds.input_ids[i] for i in idx], [ds.doc_ids[i] for i in idx], {**ds.meta, "hash_split": {"mod": mod, "keep": keep, "id_contains": id_contains, "invert": invert, "n": len(idx)}})
