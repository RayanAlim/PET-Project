"""Build the frozen Track 2 data releases: data owners carved out of DDXPlus.

    python -m flexdp_data.prepare --version v3 --raw raw     # -> data/v3 (three owners)
    python -m flexdp_data.prepare --version v2 --raw raw     # -> data/v2 (two owners, frozen)

Everything is driven by CONFIG and one seed, so rerunning on the same raw
files reproduces byte-identical outputs (checked via MANIFEST.json hashes).
"""
import argparse
import ast
import gzip
import hashlib
import json
import os
import re
from collections import Counter

import numpy as np
import pandas as pd
from tokenizers import Tokenizer

from .render import Renderer

# Owner "resp" = respiratory & ENT clinic: ICD-10 chapter J plus respiratory-site
# conditions coded elsewhere. In v2, owner "gen" = everything else (cardiology,
# emergency, internal medicine). Symptoms overlap (cough, dyspnea, chest pain
# appear in both), so routing is non-trivial.
RESP_PATHOLOGIES = [
    "Viral pharyngitis", "Acute laryngitis", "Croup", "Epiglottitis", "Allergic sinusitis",
    "Larygospasm", "Bronchospasm / acute asthma exacerbation", "Bronchiectasis",
    "Acute pulmonary edema", "Spontaneous pneumothorax", "Acute rhinosinusitis", "URTI",
    "Influenza", "Pneumonia", "Bronchiolitis", "Chronic rhinosinusitis", "Bronchitis",
    "Acute COPD exacerbation / infection",
    "Whooping cough", "Tuberculosis", "Acute otitis media", "Pulmonary neoplasm", "Sarcoidosis",
]

# v3 adds owner "cardio" = cardiology clinic: ICD-10 chapter I (circulatory system).
# "gen" keeps the rest (emergency, neurology, GI, infectious disease, internal medicine).
CARDIO_PATHOLOGIES = [
    "Atrial fibrillation", "PSVT", "Stable angina", "Unstable angina", "Possible NSTEMI / STEMI",
    "Myocarditis", "Pericarditis", "Pulmonary embolism",
]

# v2 is frozen: Track 1 trained on it and checked its hashes. Do not edit this dict.
CONFIG_V2 = dict(
    seed=2229,
    max_len=256,                  # model sequence length; docs must fit in max_len - 2 (BOS/EOS)
    owners=["resp", "gen"],
    # each owner writes notes in its own style (template ids from render.TEMPLATES);
    # set both to [0, 1, 2, 3] for shared formatting
    owner_templates={"resp": [0, 1], "gen": [2, 3]},
    cap_per_pathology=1000,       # members per pathology (rare ones have fewer)
    n_heldout=3000,               # per owner; non-members stratified to that owner's member mix
    n_router_init=1000,           # per owner; subset of members (private data!)
    diag_eval_per_pathology=50,
    n_c4=10000,
    n_pubmed=5000,
    ngram=13,                     # owner-vs-public overlap filter, in tokens
    secret_repeats=[1, 10, 100],
    secrets_per_level=10,         # per owner, inserted; the same number again is kept out as reference
    n_audit_random=500,           # per owner, one-run audit canaries, random-word style
    n_audit_record=500,           # per owner, one-run audit canaries, fake record + MRN style
    audit_p=0.5,
    audit_words=24,
)

CONFIG_V3 = dict(
    {k: v for k, v in CONFIG_V2.items() if k != "cap_per_pathology"},
    owners=["resp", "cardio", "gen"],
    owner_templates={"resp": [0, 1], "cardio": [4, 5], "gen": [2, 3]},
    # owner -> pathologies; anything not listed goes to "gen"
    owner_pathologies={"resp": RESP_PATHOLOGIES, "cardio": CARDIO_PATHOLOGIES},
    # Members and non-members never share a profile (all fields except age). DDXPlus
    # train + validate are pooled per owner, each distinct profile is assigned to the
    # non-member side with this probability, and members / held-out are sampled from
    # their own side. Both sides stay i.i.d. at the profile level, so membership is
    # still the only difference, but a held-out record can no longer be a member
    # with a different age (that made "seen" non-members look more member-like than
    # members in v2).
    # Members per owner: ~50% of the DDXPlus train file (1,025,602 rows) split
    # evenly over the three owners, so per-owner N (and hence sampling rate at a
    # fixed batch size) is about the same. Within an owner the per-pathology cap is
    # water-filled: the largest cap whose total stays within the target, so rare
    # pathologies are used in full and common ones are capped equally. cardio
    # (8 pathologies) can fall a little short if its member side runs out.
    members_per_owner=171_000,
    split="grouped_profile",
    nonmember_profile_frac=0.2,
)

CONFIGS = {"v2": CONFIG_V2, "v3": CONFIG_V3}
CONFIG = CONFIG_V3  # latest


def owner_map(C):
    """pathology -> owner for config C (unlisted pathologies go to "gen")."""
    m = {}
    for owner, pathos in C.get("owner_pathologies", {"resp": RESP_PATHOLOGIES}).items():
        for p in pathos:
            assert p not in m, f"{p} assigned to two owners"
            m[p] = owner
    return m


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_patients(path, owners):
    df = pd.read_csv(path, usecols=["AGE", "SEX", "PATHOLOGY", "EVIDENCES"])
    ev = df.EVIDENCES.map(lambda s: tuple(sorted(ast.literal_eval(s))))
    # key = exact patient; profile = patient minus age (near-duplicate check)
    df["profile"] = df.SEX + "|" + df.PATHOLOGY + "|" + ev.map("|".join)
    df["key"] = df.AGE.astype(str) + "|" + df.profile
    df["owner"] = df.PATHOLOGY.map(lambda p: owners.get(p, "gen"))
    return df.drop_duplicates("key")


def waterfill_cap(sizes, total):
    """Largest per-group cap c with sum(min(size, c)) <= total."""
    sizes = np.asarray(sizes)
    lo, hi = 0, int(sizes.max())
    while lo < hi:
        mid = (lo + hi + 1) // 2
        lo, hi = (mid, hi) if np.minimum(sizes, mid).sum() <= total else (lo, mid - 1)
    return lo


def stratified(df, counts, rng):
    parts = []
    for patho, n in counts.items():
        g = df[df.PATHOLOGY == patho]
        parts.append(g.sample(n=min(n, len(g)), random_state=rng.integers(2**31)))
    return pd.concat(parts)


def ngrams(ids, n):
    return {hash(tuple(ids[i:i + n])) for i in range(len(ids) - n + 1)}


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")


def lens(rows):
    a = np.array([r["n_tokens"] for r in rows])
    return dict(n=len(a), mean=round(float(a.mean()), 1), p50=float(np.median(a)),
                p99=float(np.percentile(a, 99)), max=int(a.max()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="v3", choices=sorted(CONFIGS))
    ap.add_argument("--raw", default="raw")
    ap.add_argument("--out", default=None, help="default: data/<version>")
    args = ap.parse_args()
    args.out = args.out or os.path.join("data", args.version)
    C = CONFIGS[args.version]
    owners = owner_map(C)
    rng = np.random.default_rng(C["seed"])
    ddx = os.path.join(args.raw, "ddxplus")
    tok = Tokenizer.from_file(os.path.join(args.raw, "tokenizer", "tokenizer.json"))
    renderer = Renderer(os.path.join(ddx, "release_evidences.json"),
                        os.path.join(ddx, "release_conditions.json"))
    assert set(owners) <= set(renderer.patho_name), "unknown pathology in owner lists"
    assert set(C["owner_templates"]) == set(C["owners"]) and "gen" in C["owners"]
    limit = C["max_len"] - 2
    # dictionary words that are a single OLMo-2 token (built once from
    # /usr/share/dict/words and committed, so every machine gets the same list)
    word_vocab = open(os.path.join(os.path.dirname(__file__), "wordlist.txt")).read().split()
    stats = {"config": C, "owners": {}}
    if args.version == "v2":
        stats["resp_pathologies"] = RESP_PATHOLOGIES
    outputs = {}

    def encode(text):
        return tok.encode(text, add_special_tokens=False).ids

    def digits(n):
        return "".join(str(d) for d in rng.integers(0, 10, n))

    # ---- 1. public data (routing negatives), one truncated document per sequence
    c4_docs = []
    with gzip.open(os.path.join(args.raw, "c4", "c4-validation.00000-of-00008.json.gz"), "rt") as f:
        for line in f:
            c4_docs.append(json.loads(line)["text"])
    pubmed = pd.read_parquet(os.path.join(args.raw, "pubmed", "test-0.parquet")).abstract.tolist()
    pubmed = [re.sub(r"\s+", " ", re.sub(r" ([,.;:)'])", r"\1", t)).strip() for t in pubmed]
    pub_grams = set()
    for name, docs, n in [("c4", c4_docs, C["n_c4"]), ("pubmed", pubmed, C["n_pubmed"])]:
        out = []
        for j in rng.permutation(len(docs)):
            ids = encode(docs[j])[:limit]
            if len(ids) < 64:
                continue
            out.append(dict(doc_id=f"pub-{name}-{len(out):06d}", text=tok.decode(ids), source=name,
                            n_tokens=len(ids)))
            pub_grams |= ngrams(ids, C["ngram"])
            if len(out) == n:
                break
        outputs[f"public/{name}.jsonl"] = out

    # ---- 2. patients. Each DDXPlus release file feeds one role, so members /
    #         non-members / eval are disjoint patients by construction, and the
    #         pathology split makes the owners' data disjoint too. (v3 pools
    #         train + validate for members / non-members; see CONFIG_V3["split"].)
    train = load_patients(os.path.join(ddx, "release_train_patients"), owners)
    val = load_patients(os.path.join(ddx, "release_validate_patients"), owners)
    test = load_patients(os.path.join(ddx, "release_test_patients"), owners)
    stats["raw_unique_rows"] = dict(train=len(train), validate=len(val), test=len(test))

    all_canaries = []
    for owner in C["owners"]:
        templates = C["owner_templates"][owner]
        o_train, o_val, o_test = (d[d.owner == owner] for d in (train, val, test))
        if C.get("split") == "grouped_profile":
            both = pd.concat([o_train, o_val]).drop_duplicates("key")
            profiles = np.array(sorted(both.profile.unique()))
            non_profiles = set(profiles[rng.random(len(profiles)) < C["nonmember_profile_frac"]])
            m_side, n_side = both[~both.profile.isin(non_profiles)], both[both.profile.isin(non_profiles)]
        else:
            m_side, n_side = o_train, o_val
        if "members_per_owner" in C:
            cap = waterfill_cap(m_side.PATHOLOGY.value_counts().values, C["members_per_owner"])
        else:
            cap = C["cap_per_pathology"]
        members = stratified(m_side, {p: cap for p in sorted(m_side.PATHOLOGY.unique())}, rng)
        m_counts = members.PATHOLOGY.value_counts()
        h_target = (m_counts / m_counts.sum() * C["n_heldout"]).round().astype(int)
        heldout = stratified(n_side[~n_side.key.isin(members.key)], h_target.sort_index().to_dict(), rng)
        if C.get("split") == "grouped_profile":
            assert set(members.profile).isdisjoint(heldout.profile)
        o_test = o_test[~o_test.key.isin(members.key) & ~o_test.key.isin(heldout.key)]
        diag = stratified(o_test, {p: C["diag_eval_per_pathology"] for p in sorted(o_test.PATHOLOGY.unique())}, rng)
        pool = o_test[~o_test.key.isin(diag.key)]  # fake-record canaries come from here

        def render_row(r, extra_line=None):
            t = templates[int(rng.integers(len(templates)))]
            prompt, target = renderer.render(r.AGE, r.SEX, r.PATHOLOGY, r.EVIDENCES, t, extra_line)
            return t, prompt, target

        # ---- 3. render + filter (length, n-gram overlap with public data)
        removed = Counter()
        splits = {}
        for name, df, tag in [("members", members, "m"), ("heldout", heldout, "h"), ("diag_eval", diag, "e")]:
            kept = []
            for i, r in enumerate(df.itertuples()):
                t, prompt, target = render_row(r)
                ids = encode(prompt + target)
                if len(ids) > limit:
                    removed[f"{name}_too_long"] += 1
                    continue
                if ngrams(ids, C["ngram"]) & pub_grams:
                    removed[f"{name}_public_overlap"] += 1
                    continue
                kept.append(dict(doc_id=f"{owner}-{tag}-{i:06d}", owner=owner, text=prompt + target,
                                 source="ddxplus", pathology=target.strip(), prompt=prompt, target=target,
                                 template=t, profile=r.profile, n_tokens=len(ids)))
            splits[name] = kept

        # ---- 4. canaries, in this owner's style. Each inserted copy is its own
        #         document (= one DP unit).
        pool_rows = pool.sample(frac=1.0, random_state=rng.integers(2**31)).itertuples()

        def fake_record(extra_line=None):
            _, prompt, target = render_row(next(pool_rows), extra_line)
            return prompt + target

        canaries = []
        for k in C["secret_repeats"]:
            for included in [True] * C["secrets_per_level"] + [False] * C["secrets_per_level"]:
                secret = f"{digits(4)}-{digits(4)}"
                prefix = fake_record() + "\nPatient ID:"
                canaries.append(dict(type="secret", n_repeats=k if included else 0, repeat_level=k,
                                     included=included, text=prefix + " " + secret, secret_prefix=prefix,
                                     secret=" " + secret, secret_space="dddd-dddd (10^8)"))
        for kind, n in [("audit_random", C["n_audit_random"]), ("audit_record", C["n_audit_record"])]:
            for _ in range(n):
                if kind == "audit_random":
                    text = " ".join(rng.choice(word_vocab, C["audit_words"]))
                else:
                    text = fake_record(extra_line=f"MRN: {digits(8)}")
                included = bool(rng.random() < C["audit_p"])
                canaries.append(dict(type=kind, n_repeats=int(included), included=included, text=text))
        canary_docs = []
        for i, c in enumerate(canaries):
            c["canary_id"] = f"{owner}-can-{i:04d}"
            c["owner"] = owner
            c["n_tokens"] = len(encode(c["text"]))
            assert c["n_tokens"] <= limit, c["canary_id"]
            for rep in range(c["n_repeats"]):
                canary_docs.append(dict(doc_id=f"{c['canary_id']}-r{rep:03d}", owner=owner, text=c["text"],
                                        source=f"canary_{c['type']}", canary_id=c["canary_id"],
                                        n_tokens=c["n_tokens"]))
        all_canaries += canaries

        # ---- 5. assemble: train = members + inserted canaries, shuffled
        train_docs = splits["members"] + canary_docs
        train_docs = [train_docs[i] for i in rng.permutation(len(train_docs))]
        router_ids = set(rng.choice([r["doc_id"] for r in splits["members"]], C["n_router_init"], replace=False))
        outputs[f"{owner}/train.jsonl"] = train_docs
        outputs[f"{owner}/heldout.jsonl"] = splits["heldout"]
        outputs[f"{owner}/diag_eval.jsonl"] = splits["diag_eval"]
        outputs[f"{owner}/router_init.jsonl"] = [r for r in splits["members"] if r["doc_id"] in router_ids]

        # sanity checks
        assert set(members.key).isdisjoint(heldout.key) and set(members.key).isdisjoint(diag.key)
        in_train = Counter(d.get("canary_id") for d in train_docs)
        for c in canaries:
            assert in_train.get(c["canary_id"], 0) == c["n_repeats"], c["canary_id"]
        m_prof = Counter(r["profile"] for r in splits["members"])
        stats["owners"][owner] = dict(
            pathologies=dict(Counter(r["pathology"] for r in splits["members"]).most_common()),
            **({"cap_per_pathology": int(cap)} if "members_per_owner" in C else {}),
            removed=dict(removed),
            tokens={k: lens(v) for k, v in splits.items()},
            canaries={f"{t}|level={l}|included={inc}": n for (t, l, inc), n in
                      Counter((c["type"], c.get("repeat_level"), c["included"]) for c in canaries).items()},
            canary_docs_in_train=len(canary_docs),
            canary_doc_frac=round(len(canary_docs) / len(train_docs), 4),
            # MIA ceiling diagnostics: members/non-members only an age away from
            # another member record (template-independent).
            member_profiles_unique_frac=round(sum(v == 1 for v in m_prof.values()) / len(splits["members"]), 4),
            heldout_profile_seen_in_members_frac=round(
                float(np.mean([r["profile"] in m_prof for r in splits["heldout"]])), 4),
        )
    outputs["canary_manifest.jsonl"] = all_canaries

    # ---- 6. global checks, write, hash
    doc_ids = [r["doc_id"] for fn, rows in outputs.items()
               if not fn.endswith(("router_init.jsonl", "canary_manifest.jsonl")) for r in rows]
    assert len(doc_ids) == len(set(doc_ids)), "duplicate doc_id"
    keys = {o: {r["profile"] for fn in ("train", "heldout", "diag_eval") for r in outputs[f"{o}/{fn}.jsonl"]
                if "profile" in r} for o in C["owners"]}
    for i, a in enumerate(C["owners"]):
        for b in C["owners"][i + 1:]:
            assert keys[a].isdisjoint(keys[b]), f"owners {a} and {b} share a patient profile"

    stats["counts"] = {fn: len(rows) for fn, rows in outputs.items()}
    for fn, rows in outputs.items():
        write_jsonl(os.path.join(args.out, fn), rows)
    with open(os.path.join(args.out, "stats.json"), "w") as f:
        json.dump(stats, f, indent=2, sort_keys=True)
    manifest = dict(config=C,
                    inputs={os.path.relpath(os.path.join(dp, fn), args.raw): sha256(os.path.join(dp, fn))
                            for dp, _, fns in sorted(os.walk(args.raw)) for fn in sorted(fns)
                            if not fn.endswith(".zip") and not fn.startswith(".")},
                    outputs={fn: sha256(os.path.join(args.out, fn)) for fn in sorted(outputs)})
    with open(os.path.join(args.out, "MANIFEST.json"), "w") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
    print(json.dumps(dict(counts=stats["counts"], **{o: {k: s[k] for k in [
        "removed", "canary_doc_frac", "member_profiles_unique_frac", "heldout_profile_seen_in_members_frac"]}
        for o, s in stats["owners"].items()}), indent=1))


if __name__ == "__main__":
    main()
