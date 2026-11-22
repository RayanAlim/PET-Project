"""Calibrate the router bias of an EXISTING release on public data (flexdp/merge/calibrate.py) into a copy of it.

  python scripts/calibrate_release.py <config.yaml> <release_dir> <out_dir> [key=value ...]

The config supplies base model, public router, public data, gating and release.calibrate_bias. The source release is
left untouched; the copy keeps the trained bias as router_trained.safetensors and records the calibration in meta.json.
"""
import json, os, shutil, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from flexdp.launch import run_calibrate_bias
from flexdp.utils import git_commit, load_config

cfg = load_config(sys.argv[1], sys.argv[4:])
src, dst = sys.argv[2].rstrip("/"), sys.argv[3].rstrip("/")
assert not os.path.exists(dst), f"{dst} exists"
shutil.copytree(src, dst)
cb = dict((cfg.get("release") or {}).get("calibrate_bias") or {})
info = run_calibrate_bias(cfg, dst, cb)
mp = os.path.join(dst, "meta.json")
meta = json.load(open(mp))
meta["bias_calibration"].update({"calibrated_from_release": os.path.basename(src), "calibration_git_commit": git_commit()})
json.dump(meta, open(mp, "w"), indent=2, default=str)
print(f"calibrated release -> {dst}")
