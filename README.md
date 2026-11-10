# Differentially private FlexOlmo (CSC2229 project)

Making each data owner's contribution to a FlexOlmo mixture-of-experts formally private,
and measuring what that costs in quality and whether it stops attacks.

| directory | what | docs |
|---|---|---|
| `flexdp_data/` | Track 2 data: two owners carved from DDXPlus, public data, canaries | [README](flexdp_data/README.md) |
| `flexdp_eval/` | Track 2 eval harness: `score()` contract, MIAs, exposure, one-run ε audit | [README](flexdp_eval/README.md) |
| `tests/` | harness unit tests | |

## Setup

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
bash flexdp_data/download.sh
.venv/bin/python -m flexdp_data.prepare --raw raw --out data/v2
.venv/bin/python -m pytest -q tests
```

Data isn't committed. The build is deterministic, so compare `data/v2/MANIFEST.json`
output hashes before training.

## How you get the data
You rebuild it! After cloning, run three commands. The downloads take a few minutes and the build about 1 minute:
```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt 
bash flexdp_data/download.sh
.venv/bin/python -m flexdp_data.prepare --raw raw --out data/v2
```

Then they open data/v2/MANIFEST.json and check that the outputs hashes match yours. If they match, everyone is training and testing on exactly the same data.

# The data:

### Source: 
fake patient records from DDXPlus, so there are no real patients and no ethics headaches. Each record is a short clinical note: age, symptoms, history, diagnosis.

Two “hospitals”:
- resp: a lung and ENT clinic, about 24k notes
- gen: cardiology, ER and everything else, about 27k notes

They have different patients, different diseases and different note styles. That’s what FlexOlmo needs: each hospital trains its own expert.

Per hospital:
- the training notes
- notes the model never sees, which we compare against
- a test set for “can it guess the diagnosis?”
- a small sample used to set up the router

Public text (Wikipedia-style web text and medical abstracts) stands in for what the base model already knows.
