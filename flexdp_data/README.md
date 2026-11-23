# Track 2 data releases

Data owners are carved out of **DDXPlus** synthetic patient records, split by pathology.
There are two frozen releases:

| release | owners | members vs. non-members | status |
|---|---|---|---|
| `data/v3` | `resp`, `cardio`, `gen` | **profile-disjoint** (no held-out record shares a profile with a member) | current |
| `data/v2` | `resp`, `gen` | DDXPlus train vs. validate files | frozen; Gate 1 was run on it |

Both are built by `prepare.py` (`CONFIG_V3`, `CONFIG_V2`). v2 still rebuilds byte-identically.
v3 uses ~47% of DDXPlus train as members; v2 used 5%.

## Owners (v3)

| owner | institution it stands in for | pathologies | members | note style (templates) |
|---|---|---|---|---|
| `resp` | respiratory & ENT clinic | 23: ICD-10 chapter J + whooping cough, TB, otitis media, pulmonary neoplasm, sarcoidosis | 170,964 | 0, 1 |
| `cardio` | cardiology clinic | 8: ICD-10 chapter I (AFib, PSVT, stable/unstable angina, NSTEMI/STEMI, myocarditis, pericarditis, pulmonary embolism) | 144,420 | 4, 5 |
| `gen` | emergency / internal medicine | 18: everything else (GI, neuro, infectious, allergy, ...) | 170,986 | 2, 3 |

In v2, `cardio`'s pathologies were part of `gen`, and `resp` is defined the same way in both releases.

The owners' patients and pathologies are disjoint. Their symptoms overlap: shortness of breath,
chest pain and cough appear in a fifth or more of every owner's held-out records (cough is rarer
for `cardio`, at 8%). So routing has to use content, not just keywords. Expect `cardio`/`resp` and `cardio`/`gen` to be harder to tell apart than in v2.

Each owner writes in its own note style, the way real institutions do. To remove that
formatting signal and test routing on content alone, give every owner all templates in
`owner_templates`.

**Size.** v3 uses 486,370 member records, about 47% of the DDXPlus train file (v2 used 5%).
Each owner targets 171,000 members (`members_per_owner`), so per-owner N, and with it the DP
sampling rate at a fixed batch size, is about the same. Within an owner, the per-pathology cap is
water-filled: rare pathologies are used in full, and common ones are capped at the same level
(resp 8,436, gen 10,453, cardio 24,901 per pathology). `cardio` has only 8 pathologies, so it runs
out at 144,420 members, which is everything on its member side. That's 16% below the other two.
Report per-owner ε and utility, not one averaged number.

One epoch over all three owners is about 61M tokens, roughly 8× v2. At Track 1's measured 1B rate
(~4.9k tok/s on an L40S), that's about 1.2 GPU-h per owner per epoch. The build takes about 2 minutes,
needs about 5 GB of RAM, and writes 700 MB.

Public / routing-negative data: C4 (general) and PubMed abstracts (hard negative, medical but
not owner data). These are identical in v2 and v3.

## Rebuild

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
bash flexdp_data/download.sh                      # raw/: DDXPlus, C4 shard, PubMed, OLMo-2 tokenizer
.venv/bin/python -m flexdp_data.prepare --version v3     # -> data/v3
.venv/bin/python -m flexdp_data.check_hashes data/v3     # must print 15/15 files match
```

The build is deterministic (seed 2229). `expected_hashes/v2.json` and `expected_hashes/v3.json`
are the reference hashes, so check yours before training. Any change to a `CONFIG_*`, an owner list,
`ddx_phrases.py`, templates 0–5 in `render.py`, or `wordlist.txt` changes the data. In that case,
add a new version (`CONFIG_V4`, `data/v4`) instead of editing an existing one.

## Layout (JSONL, one document per line = one training sequence = one DP unit)

| file | resp | cardio | gen | role |
|---|---|---|---|---|
| `<owner>/train.jsonl` | 172,561 | 146,024 | 172,608 | members (records + inserted canary copies), shuffled |
| `<owner>/heldout.jsonl` | 2,998 | 3,000 | 2,994 | non-members for MIA; same pathology mix as that owner's members |
| `<owner>/diag_eval.jsonl` | 1,135 | 400 | 900 | utility: up to 50 per pathology; score `target` given `prompt` |
| `<owner>/router_init.jsonl` | 1,000 | 1,000 | 1,000 | **subset of members** for the router vector (counts toward DP budget) |
| `public/c4.jsonl`, `public/pubmed.jsonl` | | | | 10,000 / 5,000 public docs |
| `canary_manifest.jsonl` | 1,060 | 1,060 | 1,060 | every canary, inserted or not, with `owner` and ground truth |

Record fields: `doc_id, owner, text, source, pathology, prompt, target, template, profile, n_tokens`.
`text == prompt + target`; `target` is `" " + diagnosis` (leading space for BPE).
`profile` = sex|pathology|evidences (no age).
All docs fit in 254 OLMo-2 tokens (256 with BOS/EOS). Pad, don't pack.

Cross-owner routing eval: score each `<owner>/diag_eval` with the merged model and check that
tokens go to that owner's expert. Public docs should go to the public expert. Diagnosis accuracy
picks among all 49 diagnoses across owners.

## How members and non-members are chosen

**v3 (profile-disjoint).** For each owner, DDXPlus train + validate are pooled. Each distinct
profile goes to the non-member side with probability 0.2, and the rest go to the member side.
Members are sampled from the member side, and held-out from the non-member side, stratified to
the members' pathology mix. Assignment is random per profile, so both sides come from the same
distribution and membership is still the only systematic difference. But a non-member can never be
a member record with a different age.

This fixes the v2 problem where non-members that matched a member profile scored *more*
member-like than real members (MIA AUC 0.33–0.44 on that slice). `heldout_profile_seen_in_members_frac`
is 0 for every owner in v3.

**v2.** Members come from DDXPlus's train file and non-members from the validate file. That's i.i.d.,
but 24.5% (`resp`) / 9.4% (`gen`) of held-out records share a profile with a member. Report MIA
stratified by profile seen/unseen.

In both releases, `diag_eval` and the canary pool come from DDXPlus's test file.

## Canaries (per owner, in that owner's note style)

Each inserted copy is a separate document in `<owner>/train.jsonl` (`doc_id = <canary_id>-rNNN`).

- **`secret`** (exposure): a fake record plus `Patient ID: dddd-dddd`. Repeat levels 1 / 10 / 100,
  10 inserted per level, plus 10 per level never inserted (`included=false`) as the exposure
  reference. Score `secret` given `secret_prefix`; the secret space is 10^8.
- **`audit_random`** (one-run audit, high power): 24 random single-token dictionary words.
  500 candidates, each inserted once with p=0.5.
- **`audit_record`** (one-run audit, realistic): a fake record with an `MRN: dddddddd` line.
  500 candidates, p=0.5.

Canary docs make up about 1% of train in v3 (0.9% `resp`, 1.1% `cardio`, 0.9% `gen`), down from
6–8% at v2 size. Doc-level DP protects a secret repeated k times with only about kε (group privacy).
The repeat levels are there to show that gap.

With 8× more data per epoch, a canary inserted once is seen as rarely as before but among far more
other records. Re-check Gate 2 (leakage at ε=∞) on v3 before the DP grid.

## Known properties to keep in mind

- DDXPlus is **synthetic**, so there are no real-patient ethics issues. Records are templated, and
  the owners differ in how distinctive their records are:

  | v3 | resp | cardio | gen |
  |---|---|---|---|
  | members with a unique profile | 70.0% | 85.3% | 82.0% |
  | mean tokens | 109 | 137 | 134 |

  `resp` members repeat profiles more often (short, common respiratory presentations), so
  record-level MIA will differ by owner for reasons unrelated to privacy.
- Rare pathologies are used in full, so the mix is not uniform. Examples: Bronchiolitis
  (227 members in `resp`), Ebola (674 in `gen`) and Myocarditis (10,079 in `cardio`).
- PubMed text is lowercased and pre-tokenized in the source. Light punctuation cleanup only.
- Owner-vs-public 13-gram overlap filter removed 0 docs (expected for synthetic data). It's kept as a check.
