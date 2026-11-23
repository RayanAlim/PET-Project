"""Compare a local build against the committed reference hashes.

    python -m flexdp_data.check_hashes data/v3
    python -m flexdp_data.check_hashes /some/other/dir --version v3
"""
import argparse
import json
import os
import sys


def main(out_dir, version=None):
    version = version or os.path.basename(os.path.normpath(out_dir))
    expected = json.load(open(os.path.join(os.path.dirname(__file__), "expected_hashes", f"{version}.json")))
    got = json.load(open(os.path.join(out_dir, "MANIFEST.json")))["outputs"]
    bad = sorted(f for f in expected.keys() | got.keys() if expected.get(f) != got.get(f))
    for f in bad:
        print(f"MISMATCH {f}: expected {expected.get(f, 'missing')[:12]}, got {got.get(f, 'missing')[:12]}")
    print(f"{version}: {len(expected) - len(bad)}/{len(expected)} files match")
    return 1 if bad else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir", nargs="?", default="data/v3")
    ap.add_argument("--version", default=None, help="default: the directory name")
    a = ap.parse_args()
    sys.exit(main(a.out_dir, a.version))
