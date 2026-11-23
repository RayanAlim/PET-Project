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


def test_tuning_reads_exactly_the_split_training_left_out(tmp_path):
    """Regression (2026-11-23): router tuning used the hash rule on its own, so notes that are in BOTH the router_init
    file and the hash split were read by two mechanisms while the ledger claimed disjoint splits. Tuning must take
    the same membership as the trainer (split_dataset), and the launcher's check must reject anything else."""
    from flexdp.launch import reads_own_split
    from flexdp.train.trainer import split_dataset, split_members
    ids = [f"resp-m-{i:06d}" for i in range(600)]
    d = tmp_path / "resp"; os.makedirs(d)
    row = lambda i: json.dumps({"doc_id": i, "text": "x"}) + "\n"
    open(d / "train.jsonl", "w").writelines(row(i) for i in ids)
    hashed = [i for i in ids if in_hash_split(i, 11, 0, "-m-")]
    init_ids = hashed[:5] + [i for i in ids if i not in hashed][:45]       # 5 notes match both rules
    open(d / "router_init.jsonl", "w").writelines(row(i) for i in init_ids)
    ds = DocDataset([[1, 2, i % 7] for i in range(len(ids))], ids, {})
    spec = {"router_init": {"file": "router_init"}, "router_tune": {"hash_mod": 11, "keep": 0, "id_contains": "-m-"}}
    train, init, summ = carve_disjoint_splits(ds, f"jsonl:{d}", spec)
    tune = split_dataset(ds, f"jsonl:{d}", spec, "router_tune")
    mem = split_members(ds, f"jsonl:{d}", spec)
    assert len(tune) == len(hashed) - 5 == summ["router_tune"]["n"]
    assert not set(tune.doc_ids) & set(init.doc_ids) and not set(tune.doc_ids) & set(train.doc_ids)
    assert set(tune.doc_ids) | set(init.doc_ids) | set(train.doc_ids) == set(ids)
    assert mem["router_tune"] == set(tune.doc_ids) and mem["router_init"] == set(init_ids)
    # the launcher's proof that the max rule applies
    meta = {"data": {"splits": json.loads(json.dumps(summ))}}
    D, RT = {"disjoint_splits": spec}, {"split": "router_tune"}
    assert reads_own_split(meta, D, RT, len(tune))
    assert not reads_own_split(meta, D, RT, len(hashed))                                   # the old behaviour: 5 notes too many
    assert not reads_own_split(meta, D, {"doc_hash_mod": 11}, len(tune))                   # rule applied on its own
    assert not reads_own_split(meta, {"disjoint_splits": {"router_tune": spec["router_tune"]}}, RT, len(tune))   # different spec
    assert not reads_own_split({"data": {}}, D, RT, len(tune))                             # release without splits
