"""Integration with Track 2's release (flexdp_data / flexdp_eval in RayanAlim/PET-Project).
The tests that call their code are skipped unless the clone is at external/PET-Project."""
import copy, json, os, sys
import pytest, torch
from transformers import AutoTokenizer

from flexdp.data.loaders import jsonl_source, load_docs
from flexdp.eval.hooks import capture_router_logits
from flexdp.eval.track2_adapter import Track2Model, expert_map
from flexdp.merge.load import load_merged
from flexdp.merge.release import release_expert
from tests.conftest import DEV_MODEL, make_model, rand_batch
from tests.test_exactness import dump_public_router, train_few_steps, two_expert

T2 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "external", "PET-Project")


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)


@pytest.fixture
def tok():
    return AutoTokenizer.from_pretrained(DEV_MODEL)


@pytest.fixture
def release_dir(tmp_path):
    rows = [{"doc_id": f"resp-m-{i:06d}", "owner": "resp", "source": "ddxplus",
             "text": f"Patient: {30 + i}-year-old female.\nSymptoms: cough; fever.\nDiagnosis: URTI"} for i in range(6)]
    rows.append({"doc_id": "resp-can-0001-r000", "owner": "resp", "source": "canary_audit_random",
                 "text": " ".join(["lantern"] * 80)})
    write_jsonl(str(tmp_path / "resp" / "train.jsonl"), rows)
    write_jsonl(str(tmp_path / "resp" / "router_init.jsonl"), rows[1:3])
    return tmp_path


def test_jsonl_encoding_is_bos_ids_eos(release_dir, tok):
    ds = load_docs(f"jsonl:{release_dir}/resp", "train", tok, seq_len=256)
    text = json.loads(open(release_dir / "resp" / "train.jsonl").readline())["text"]
    plain = tok(text, add_special_tokens=False)["input_ids"]
    assert ds.doc_ids[0] == "resp-m-000000"
    assert ds.input_ids[0] == [tok.bos_token_id] + plain + [tok.eos_token_id]
    assert ds.meta["n_canary_docs"] == 1 and len(ds) == 7


def test_jsonl_matches_track2_score_encoding(release_dir, tok):
    if not os.path.isdir(T2):
        pytest.skip("Track 2 clone not present")
    sys.path.insert(0, T2)
    from flexdp_eval.score import _encode
    ds = load_docs(f"jsonl:{release_dir}/resp", "train", tok, seq_len=64)
    for line, ours in zip(open(release_dir / "resp" / "train.jsonl"), ds.input_ids):
        theirs, _ = _encode(tok, json.loads(line)["text"], 64)
        assert ours[:len(theirs)] == theirs and len(ours) - len(theirs) in (0, 1)  # we add EOS when it fits


def test_canaries_survive_drop_policy(release_dir, tok):
    ds = load_docs(f"jsonl:{release_dir}/resp", "train", tok, seq_len=32, long_doc_policy="drop")
    assert "resp-can-0001-r000" in ds.doc_ids  # over length, but never dropped (truncated instead)


def test_jsonl_split_remap_and_slice(release_dir, tok):
    spec = f"jsonl:{release_dir}/resp?train=train[2:],heldout=train[:2]"
    assert jsonl_source(spec, "heldout")[0].endswith("train.jsonl")
    assert load_docs(spec, "heldout", tok, 256).doc_ids == ["resp-m-000000", "resp-m-000001"]
    assert load_docs(spec, "train", tok, 256).doc_ids[0] == "resp-m-000002"
    assert load_docs(spec, "router_init", tok, 256).doc_ids == ["resp-m-000001", "resp-m-000002"]


def test_adapter_exposes_gate_weights(tmp_path):
    base = make_model("tiny-olmo2")
    m = train_few_steps(two_expert(base, "resp", 0), slot=1, steps=1)
    pub = str(tmp_path / "pub.safetensors"); dump_public_router(m, pub)
    rels = [release_expert(train_few_steps(two_expert(copy.deepcopy(base), o, s), slot=1, steps=1), 1,
                           str(tmp_path / o), {"owner": o, "lora": {"rank": 8, "alpha": 16}})
            for s, o in enumerate(["resp", "gen"])]
    merged = load_merged(None, pub, rels, base_model=copy.deepcopy(base))
    ids, attn = rand_batch(512, B=3, T=16)
    with torch.no_grad(), capture_router_logits(merged) as cap:
        ref_logits = merged(input_ids=ids, attention_mask=attn).logits
        ref_probs = cap.logits().softmax(-1)  # [L,B,T,E]
    wrapped = Track2Model(merged)
    with torch.no_grad():
        out = wrapped(input_ids=ids, attention_mask=attn)
    assert torch.equal(out.logits, ref_logits)
    assert expert_map(wrapped) == "public=0,resp=1,gen=2"
    probs = wrapped.last_routing_probs
    assert len(probs) == 3 and all(p.shape == (3, 16, 3) for p in probs)
    assert torch.allclose(torch.stack(probs), ref_probs, atol=1e-6)
    assert torch.allclose(torch.stack(probs).sum(-1), torch.ones(3, 3, 16), atol=1e-5)


def test_track2_score_reads_our_routing(tmp_path):
    """Their score() on our merged model: routing columns appear and NLL matches our own loss."""
    if not os.path.isdir(T2):
        pytest.skip("Track 2 clone not present")
    sys.path.insert(0, T2)
    from flexdp_eval.score import score
    from flexdp.train.losses import token_nll_sum
    tok = AutoTokenizer.from_pretrained(DEV_MODEL)
    base = make_model("smollm2-135m")
    m = train_few_steps(two_expert(base, "resp", 0), slot=1, steps=1)
    pub = str(tmp_path / "pub.safetensors"); dump_public_router(m, pub)
    rel = release_expert(m, 1, str(tmp_path / "resp"), {"owner": "resp", "lora": {"rank": 8, "alpha": 16}})
    merged = load_merged(None, pub, [rel], base_model=make_model("smollm2-135m"))
    docs = [{"doc_id": "a", "text": "Patient: 43-year-old female.\nSymptoms: cough.\nDiagnosis: URTI"},
            {"doc_id": "b", "text": "Age 7, sex male.\nPresenting with: fever; sore throat."}]
    df = score(Track2Model(merged), tok, docs, batch_size=2)
    L = merged.config.num_hidden_layers
    assert list(df.doc_id) == ["a", "b"]
    assert len(df.routing_mean[0]) == L and len(df.routing_mean[0][0]) == 2
    for d, row in zip(docs, df.itertuples()):
        ids = torch.tensor([[tok.bos_token_id] + tok(d["text"], add_special_tokens=False)["input_ids"]])
        with torch.no_grad():
            s, c = token_nll_sum(merged(input_ids=ids).logits, ids, torch.ones_like(ids))
        assert row.nll_sum == pytest.approx(float(s), rel=1e-4) and row.n_tokens - 1 == int(c)


def test_eval_subsample_is_random_for_jsonl(tmp_path, tok):
    rows = [{"doc_id": f"d{i:03d}", "source": "ddxplus", "text": f"note {i}"} for i in range(200)]
    write_jsonl(str(tmp_path / "o" / "heldout.jsonl"), rows)
    spec = f"jsonl:{tmp_path}/o"
    first = load_docs(spec, "heldout", tok, 64, max_docs=20).doc_ids
    samp = load_docs(spec, "heldout", tok, 64, max_docs=20, sample_seed=0).doc_ids
    assert first == [f"d{i:03d}" for i in range(20)]
    assert len(set(samp)) == 20 and samp != first and max(samp) > "d100"
    assert samp == load_docs(spec, "heldout", tok, 64, max_docs=20, sample_seed=0).doc_ids  # deterministic
