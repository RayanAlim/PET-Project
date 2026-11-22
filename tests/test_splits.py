"""Disjoint per-owner splits for Track 3's accounting (trainer.carve_disjoint_splits)."""
import json, os
from flexdp.data.loaders import DocDataset, in_hash_split
from flexdp.train.trainer import carve_disjoint_splits


def test_carve_disjoint_splits(tmp_path):
    ids = [f"resp-m-{i:06d}" for i in range(600)] + [f"resp-can-{i:04d}-r000" for i in range(60)]
    d = tmp_path / "resp"; os.makedirs(d)
    row = lambda i: json.dumps({"doc_id": i, "text": "x"}) + "\n"
    open(d / "train.jsonl", "w").writelines(row(i) for i in ids)
    init_ids = ids[2:600:12]                                   # 50 ordinary notes, as in Track 2's router_init.jsonl
    open(d / "router_init.jsonl", "w").writelines(row(i) for i in init_ids)
    ds = DocDataset([[1, 2, i % 7] for i in range(len(ids))], ids, {"n": len(ids)})
    spec = {"router_init": {"file": "router_init"}, "router_tune": {"hash_mod": 11, "keep": 0, "id_contains": "-m-"}}
    train, init, summ = carve_disjoint_splits(ds, f"jsonl:{d}", spec)
    tune = {i for i in ids if in_hash_split(i, 11, 0, "-m-")} - set(init_ids)
    assert init.doc_ids == init_ids and summ["router_init"]["n"] == 50
    assert summ["router_tune"]["n"] == len(tune) > 20
    assert set(train.doc_ids) == set(ids) - set(init_ids) - tune and summ["train"]["n"] == len(train)
    assert not set(train.doc_ids) & (set(init_ids) | tune)                 # a record is read by exactly one mechanism
    assert sum("-can-" in i for i in train.doc_ids) == 60                  # every canary stays in DP-SGD training
    assert train.input_ids[0] == ds.input_ids[ids.index(train.doc_ids[0])]  # ids and token rows stay aligned
