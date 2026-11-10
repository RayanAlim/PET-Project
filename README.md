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
