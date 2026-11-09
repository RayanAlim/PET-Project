"""Fetch a SageMaker job's outputs: s3://<bucket>/runs/<name>/checkpoints -> results/sm/<name>/,
copy its run dirs into results/runs/ and append its results.csv rows to results/results.csv (dedup by row)."""
import csv, os, shutil, subprocess, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
BUCKET = "flexdp-track1-182102543876"

def main(name, status=True):
    dst = os.path.join(ROOT, "results", "sm", name)
    subprocess.check_call(["aws", "s3", "sync", f"s3://{BUCKET}/runs/{name}/checkpoints/", dst, "--profile", "10k",
                           "--only-show-errors", "--exclude", "releases/*/lora.safetensors.tmp"])
    runs = os.path.join(dst, "results", "runs")
    if os.path.isdir(runs):
        for r in os.listdir(runs):
            t = os.path.join(ROOT, "results", "runs", r)
            shutil.copytree(os.path.join(runs, r), t, dirs_exist_ok=True)  # refresh (runs may have been partial)
    src_csv = os.path.join(dst, "results", "results.csv")
    if os.path.exists(src_csv):
        main_csv = os.path.join(ROOT, "results", "results.csv")
        have = set()
        if os.path.exists(main_csv):
            with open(main_csv) as f:
                have = {tuple(r) for r in csv.reader(f)}
        with open(src_csv) as f:
            rows = list(csv.reader(f))
        new = not os.path.exists(main_csv)
        with open(main_csv, "a", newline="") as f:
            w = csv.writer(f)
            for i, r in enumerate(rows):
                if i == 0 and not new:
                    continue
                if tuple(r) not in have:
                    w.writerow(r)
    print(dst)

if __name__ == "__main__":
    for n in sys.argv[1:]:
        main(n)
