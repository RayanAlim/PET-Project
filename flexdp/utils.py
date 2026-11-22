"""Config, run bookkeeping (meta.json, results.csv), experiment tracking."""
import copy, csv, datetime, json, os, platform, subprocess, time
import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RESULTS_CSV = os.environ.get("FLEXDP_RESULTS_CSV") or os.path.join(ROOT, "results", "results.csv")
RESULTS_COLS = ["run_id", "date", "track", "recipe", "owner", "model_kind", "merged_with", "base_model", "eps",
                "delta", "eps_total_per_owner", "seed", "tokens", "gpu_hours", "ppl_public", "ppl_math", "ppl_code",
                "routing_acc_mean", "merge_gap_math", "merge_gap_code", "notes",
                # added 2026-11-22 for Track 2's owners (resp/gen) and its PubMed hard negative
                "ppl_resp", "ppl_gen", "ppl_pubmed", "merge_gap_resp", "merge_gap_gen"]


def deep_update(d, u):
    for k, v in u.items():
        if isinstance(v, dict) and isinstance(d.get(k), dict):
            deep_update(d[k], v)
        else:
            d[k] = v
    return d


def parse_override(s):
    k, v = s.split("=", 1)
    v = yaml.safe_load(v)
    out = cur = {}
    parts = k.split(".")
    for p in parts[:-1]:
        cur[p] = {}
        cur = cur[p]
    cur[parts[-1]] = v
    return out


def load_config(path, overrides=()):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    base = cfg.pop("_base", None)
    if base:
        b = load_config(os.path.join(os.path.dirname(path), base))
        cfg = deep_update(b, cfg)
    for o in overrides:
        deep_update(cfg, parse_override(o))
    return cfg


def git_commit():
    if os.environ.get("GIT_COMMIT"):
        return os.environ["GIT_COMMIT"]
    try:
        c = subprocess.check_output(["git", "-C", ROOT, "rev-parse", "HEAD"], text=True).strip()
        dirty = subprocess.call(["git", "-C", ROOT, "diff", "--quiet", "HEAD", "--", "flexdp", "configs", "scripts"]) != 0
        return c + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def hardware():
    import torch
    if torch.cuda.is_available():
        return f"{torch.cuda.device_count()}x {torch.cuda.get_device_name(0)}"
    return f"cpu ({platform.processor() or platform.machine()}, {os.cpu_count()} threads)"


def n_gpus():
    import torch
    return torch.cuda.device_count() if torch.cuda.is_available() else 0


def new_run_id(cfg):
    ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    parts = [cfg.get("kind", "run"), cfg.get("owner") or "", cfg.get("recipe") or "", cfg.get("tag") or ""]
    return "_".join([p for p in parts if p] + [ts])


def run_dir(run_id):
    d = os.path.join(ROOT, "results", "runs", run_id)
    os.makedirs(d, exist_ok=True)
    return d


def write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=str)


def append_result(row: dict):
    os.makedirs(os.path.dirname(RESULTS_CSV), exist_ok=True)
    new = not os.path.exists(RESULTS_CSV)
    if not new:  # columns were appended since this file was started: rewrite it once under the new header
        with open(RESULTS_CSV, newline="") as f:
            rd = csv.DictReader(f)
            old, header = list(rd), rd.fieldnames
        if header != RESULTS_COLS:
            with open(RESULTS_CSV, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=RESULTS_COLS, extrasaction="ignore")
                w.writeheader()
                w.writerows({k: r.get(k, "") for k in RESULTS_COLS} for r in old)
    with open(RESULTS_CSV, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=RESULTS_COLS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in RESULTS_COLS})


class Tracker:
    """W&B if a key is available, else a local JSONL file. Always also writes metrics.jsonl."""

    def __init__(self, run_id, cfg, rdir, enabled=True):
        self.f = open(os.path.join(rdir, "metrics.jsonl"), "a")
        self.wb = None
        if enabled and os.environ.get("WANDB_API_KEY") and cfg.get("wandb", True):
            try:
                import wandb
                self.wb = wandb.init(project=os.environ.get("WANDB_PROJECT", "flexolmo-dp-track1"), name=run_id,
                                     config=cfg, dir=os.environ.get("WANDB_DIR", ROOT), reinit="finish_previous",
                                     group=cfg.get("group"))
            except Exception as e:
                print(f"[tracker] wandb disabled: {e}")

    def log(self, d, step=None):
        d = dict(d)
        if step is not None:
            d["step"] = step
        d["time"] = time.time()
        self.f.write(json.dumps(d, default=float) + "\n"); self.f.flush()
        if self.wb:
            self.wb.log({k: v for k, v in d.items() if isinstance(v, (int, float))}, step=step)

    def summary(self, d):
        if self.wb:
            for k, v in d.items():
                if isinstance(v, (int, float, str)):
                    self.wb.summary[k] = v

    def finish(self):
        self.f.close()
        if self.wb:
            self.wb.finish()
