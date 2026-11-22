"""Fetch a SageMaker job's outputs: s3://<bucket>/runs/<name>/checkpoints -> results/sm/<name>/,
copy its run dirs into results/runs/ and append its results.csv rows to results/results.csv (dedup by row)."""
import csv, os, shutil, subprocess, sys
import awscfg
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
BUCKET = awscfg.bucket()

def main(name, status=True):
    dst = os.path.join(ROOT, "results", "sm", name)
    subprocess.check_call(["aws", "s3", "sync", f"s3://{BUCKET}/runs/{name}/checkpoints/", dst, "--only-show-errors",
                           "--exclude", "releases/*/lora.safetensors.tmp", "--region", awscfg.REGION] + awscfg.cli_profile_args())
    runs = os.path.join(dst, "results", "runs")
    if os.path.isdir(runs):
        for r in os.listdir(runs):
            t = os.path.join(ROOT, "results", "runs", r)
            shutil.copytree(os.path.join(runs, r), t, dirs_exist_ok=True)  # refresh (runs may have been partial)
    src_csv = os.path.join(dst, "results", "results.csv")
    if os.path.exists(src_csv):
        # merge by column NAME under the current schema (job and local files may have different headers)
        sys.path.insert(0, ROOT)
        from flexdp.utils import RESULTS_COLS
        main_csv = os.path.join(ROOT, "results", "results.csv")
        rows = []
        for path in (main_csv, src_csv):
            if os.path.exists(path):
                with open(path, newline="") as f:
                    rows += [tuple(r.get(k) or "" for k in RESULTS_COLS) for r in csv.DictReader(f)]
        with open(main_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(RESULTS_COLS)
            w.writerows(dict.fromkeys(rows))  # dedup, keep order
    print(dst)

if __name__ == "__main__":
    for n in sys.argv[1:]:
        main(n)
