# Differentially private FlexOlmo (CSC2229 project)

Making each data owner's contribution to a FlexOlmo mixture-of-experts formally private,
and measuring what that costs in quality and whether it stops attacks.

| directory | what | docs |
|---|---|---|
| `flexdp_data/` | Track 2 data: three owners carved from DDXPlus (v3; v2 had two), public data, canaries | [README](flexdp_data/README.md) |
| `flexdp_eval/` | Track 2 eval harness: `score()` contract, MIAs, exposure, one-run ε audit | [README](flexdp_eval/README.md) |
| `tests/` | harness unit tests | |

## Setup

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
bash flexdp_data/download.sh
.venv/bin/python -m flexdp_data.prepare --version v3
.venv/bin/python -m flexdp_data.check_hashes data/v3
.venv/bin/python -m pytest -q tests
```

Data isn't committed. The build is deterministic, and `check_hashes` compares your build
with the reference hashes in `flexdp_data/expected_hashes/`.

## How you get the data
You rebuild it! After cloning, run three commands. The downloads take a few minutes and the build about 2 minutes:
```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt 
bash flexdp_data/download.sh
.venv/bin/python -m flexdp_data.prepare --version v3
.venv/bin/python -m flexdp_data.check_hashes data/v3
```

The last command should say `15/15 files match`. If it does, everyone is training and testing on exactly the same data. (Need the old two-owner release? Use `--version v2` and `check_hashes data/v2`.)

# The data:

### Source: 
fake patient records from DDXPlus, so there are no real patients and no ethics headaches. Each record is a short clinical note: age, symptoms, history, diagnosis.

Three “hospitals” (v3):
- resp: a lung and ENT clinic, about 171k notes
- cardio: a heart clinic, about 144k notes
- gen: ER and everything else, about 171k notes

That's about half of DDXPlus. (v2 used only 5%.)

They have different patients, different diseases and different note styles. That’s what FlexOlmo needs: each hospital trains its own expert.

Per hospital:
- the training notes
- notes the model never sees, which we compare against
- a test set for “can it guess the diagnosis?”
- a small sample used to set up the router

Public text (Wikipedia-style web text and medical abstracts) stands in for what the base model already knows.
