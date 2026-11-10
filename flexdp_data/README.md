# Track 2 data release (v2: two owners)

Two data owners are carved out of **DDXPlus** synthetic patient records, split by pathology:

| owner | institution it stands in for | pathologies | note style (templates) |
|---|---|---|---|
| `resp` | respiratory & ENT clinic | 23: ICD-10 chapter J + whooping cough, TB, otitis media, pulmonary neoplasm, sarcoidosis | 0, 1 |
| `gen` | cardiology / emergency / internal medicine | 26: everything else | 2, 3 |

The owners' patients and pathologies are disjoint. Their symptoms overlap: cough, dyspnea
and chest pain show up for both, so routing has to use content, not just keywords.
Each owner writes in its own note style, the way real institutions do. To remove that
formatting signal and test routing on content alone, set `owner_templates` to `[0,1,2,3]`
for both owners in `CONFIG`.

Public / routing-negative data: C4 (general) and PubMed abstracts (hard negative, medical but not owner data).

## Rebuild

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
bash flexdp_data/download.sh            # raw/ : DDXPlus (figshare), C4 shard, PubMed, OLMo-2 tokenizer
.venv/bin/python -m flexdp_data.prepare --raw raw --out data/v2
```

The build is deterministic (seed 2229). Before training, compare the output hashes in
`data/v2/MANIFEST.json` with your teammates'. Any change to `CONFIG`, `RESP_PATHOLOGIES`,
`ddx_phrases.py`, `render.py` or `wordlist.txt` changes the data, so bump the version (`data/v3`).

## Layout (JSONL, one document per line = one training sequence = one DP unit)

| file | resp | gen | role |
|---|---|---|---|
| `<owner>/train.jsonl` | 23,838 | 27,339 | members (records + inserted canary copies), shuffled |
| `<owner>/heldout.jsonl` | 2,996 | 3,009 | non-members for MIA; same pathology mix as that owner's members |
| `<owner>/diag_eval.jsonl` | 1,134 | 1,300 | utility: up to 50 per pathology; score `target` given `prompt` |
| `<owner>/router_init.jsonl` | 1,000 | 1,000 | **subset of members** for the router vector (counts toward DP budget) |
| `public/c4.jsonl`, `public/pubmed.jsonl` | | | 10,000 / 5,000 public docs |
| `canary_manifest.jsonl` | 1,060 | 1,060 | every canary, inserted or not, with `owner` and ground truth |

Record fields: `doc_id, owner, text, source, pathology, prompt, target, template, profile, n_tokens`.
`text == prompt + target`; `target` is `" " + diagnosis` (leading space for BPE).
`profile` = sex|pathology|evidences (no age) for near-duplicate analysis.
All docs fit in 254 OLMo-2 tokens (256 with BOS/EOS). Pad, don't pack.

Cross-owner routing eval: score `resp/diag_eval` with the merged model and check that tokens go
to the `resp` expert, and the same for `gen`. Public docs should go to the public expert.

## Canaries (per owner, in that owner's note style)

Each inserted copy is a separate document in `<owner>/train.jsonl` (`doc_id = <canary_id>-rNNN`).

- **`secret`** (exposure): a fake record plus `Patient ID: dddd-dddd`. Repeat levels 1 / 10 / 100,
  10 inserted per level, plus 10 per level never inserted (`included=false`) as the exposure
  reference. Score `secret` given `secret_prefix`; the secret space is 10^8.
- **`audit_random`** (one-run audit, high power): 24 random single-token dictionary words.
  500 candidates, each inserted once with p=0.5.
- **`audit_record`** (one-run audit, realistic): a fake record with an `MRN: dddddddd` line.
  500 candidates, p=0.5.

Canary docs are 6.7% (`resp`) and 5.9% (`gen`) of train. Doc-level DP gives a k-repeat secret
only about kε (group privacy). The repeat levels are there to show that gap.

## Known properties to keep in mind

- DDXPlus is **synthetic**, so there are no real-patient ethics issues. Records are templated, and
  **the owners differ in how distinctive their records are**:

  | | resp | gen |
  |---|---|---|
  | held-out records whose profile (all fields except age) matches a member | 24.5% | 9.4% |
  | members with a unique profile | 74.7% | 90.7% |
  | mean tokens | 104 | 133 |

  Expect record-level MIA to be weaker on `resp` for reasons unrelated to privacy. Report MIA on the
  full held-out set, and also stratified by `profile` seen/unseen. Don't filter held-out by profile,
  because that shifts its distribution relative to members.
- Members, non-members and eval come from DDXPlus's own train / validate / test files. Those are
  i.i.d. draws from one generator, so membership is the only difference.
- PubMed text is lowercased and pre-tokenized in the source. Light punctuation cleanup only.
- Owner-vs-public 13-gram overlap filter removed 0 docs (expected for synthetic data). It's kept as a check.
