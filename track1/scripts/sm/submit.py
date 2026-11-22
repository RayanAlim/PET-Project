"""Submit a SageMaker training job running scripts/sm/jobs/<job>.sh on one GPU instance.

  python scripts/sm/submit.py <job.sh> --instance ml.g6e.xlarge --max-hours 2 [--name foo] [--wait]

Code = git-tracked files + public_routers/ (tar.gz); data = data/standin + data/tok (uploaded once, by hash).
Outputs: s3://<bucket>/runs/<job-name>/checkpoints/ (continuous sync) -> fetch with scripts/sm/fetch.py.
Every job has a hard MaxRuntimeInSeconds; billing stops when the job ends."""
import argparse, hashlib, io, os, subprocess, sys, tarfile, time
import boto3

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
BUCKET = "flexdp-track1-182102543876"
ROLE = "arn:aws:iam::182102543876:role/flexdp-track1-sagemaker"
IMAGE = "763104351884.dkr.ecr.us-east-1.amazonaws.com/pytorch-training:2.10.0-gpu-py313-cu130-ubuntu22.04-sagemaker-v2.5"
TAGS = [{"Key": "Project", "Value": "flexdp-track1"}]


def sess():
    return boto3.Session(profile_name="10k", region_name="us-east-1")


def code_tar(include=()):
    files = subprocess.check_output(["git", "-C", ROOT, "ls-files"], text=True).split()
    for inc in include:  # extra local artifacts (e.g. saved releases), shipped at the same relative path
        full = os.path.join(ROOT, inc)
        files += [os.path.relpath(os.path.join(dp, f), ROOT) for dp, _, fs in os.walk(full) for f in fs] if os.path.isdir(full) else [inc]
    files += [os.path.relpath(os.path.join(dp, f), ROOT) for dp, _, fs in os.walk(os.path.join(ROOT, "public_routers")) for f in fs]
    files = [f for f in files if not f.startswith(("reference/", "results/")) and os.path.exists(os.path.join(ROOT, f))]
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        for f in files:
            t.add(os.path.join(ROOT, f), arcname=f)
    return buf.getvalue()


def data_tar_path():
    out = os.path.join(ROOT, "data", "sm_data.tar")
    srcs = [s for s in ["data/standin", "data/tok", "data/track2_v2"] if os.path.isdir(os.path.join(ROOT, s))]
    newest = max(os.path.getmtime(os.path.join(dp, f)) for s in srcs for dp, _, fs in os.walk(os.path.join(ROOT, s)) for f in fs)
    if not os.path.exists(out) or os.path.getmtime(out) < newest:
        subprocess.check_call(["tar", "-cf", out, "-C", ROOT] + srcs)
    return out


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 22), b""):
            h.update(c)
    return h.hexdigest()[:16]


def preflight(blob, job):
    """Unpack the exact tarball in a temp dir and import every module + check the job script exists."""
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as t:
            t.extractall(d)
        assert os.path.exists(os.path.join(d, "scripts/sm/jobs", job)), f"missing job script {job}"
        mods = ["flexdp.launch", "flexdp.train.trainer", "flexdp.train.dp", "flexdp.data.loaders", "flexdp.eval.quick_eval",
                "flexdp.merge.load", "flexdp.model.router_init", "flexdp.eval.track2_adapter"]
        code = "import importlib,sys; sys.path.insert(0,'.'); [importlib.import_module(m) for m in %r]; print('preflight ok')" % mods
        subprocess.check_call([sys.executable, "-c", code], cwd=d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("job")
    ap.add_argument("--instance", default="ml.g6e.xlarge")
    ap.add_argument("--max-hours", type=float, default=2.0)
    ap.add_argument("--name", default=None)
    ap.add_argument("--wait", action="store_true")
    ap.add_argument("--include", nargs="*", default=[], help="extra paths (relative to repo) to ship in the code tarball")
    a = ap.parse_args()
    s = sess(); s3 = s.client("s3"); sm = s.client("sagemaker")
    name = a.name or f"flexdp-{os.path.splitext(a.job)[0].replace('_', '-')}-{time.strftime('%m%d-%H%M%S')}"
    name = name[:63]
    commit = subprocess.check_output(["git", "-C", ROOT, "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.call(["git", "-C", ROOT, "diff", "--quiet", "HEAD"]) != 0
    code_key = f"runs/{name}/code/code.tar.gz"
    blob = code_tar(a.include)
    preflight(blob, a.job)
    s3.put_object(Bucket=BUCKET, Key=code_key, Body=blob)
    dt = data_tar_path(); dkey = f"data/{sha(dt)}/data.tar"
    try:
        s3.head_object(Bucket=BUCKET, Key=dkey)
    except Exception:
        print(f"uploading data {os.path.getsize(dt)/1e6:.0f} MB -> s3://{BUCKET}/{dkey}")
        s3.upload_file(dt, BUCKET, dkey)
    env = {"JOB_SCRIPT": a.job, "GIT_COMMIT": commit + ("-dirty" if dirty else ""),
           "WANDB_PROJECT": "flexolmo-dp-track1"}
    if os.environ.get("WANDB_API_KEY"):
        env["WANDB_API_KEY"] = os.environ["WANDB_API_KEY"]
    s3.upload_file(os.path.join(ROOT, "scripts/sm/entry.sh"), BUCKET, f"runs/{name}/code/entry.sh")
    sm.create_training_job(
        TrainingJobName=name,
        AlgorithmSpecification={"TrainingImage": IMAGE, "TrainingInputMode": "File",
                                "ContainerEntrypoint": ["bash", "/opt/ml/input/data/code/entry.sh"]},
        RoleArn=ROLE,
        InputDataConfig=[
            {"ChannelName": "code", "DataSource": {"S3DataSource": {"S3DataType": "S3Prefix", "S3Uri": f"s3://{BUCKET}/runs/{name}/code/", "S3DataDistributionType": "FullyReplicated"}}},
            {"ChannelName": "data", "DataSource": {"S3DataSource": {"S3DataType": "S3Prefix", "S3Uri": f"s3://{BUCKET}/{os.path.dirname(dkey)}/", "S3DataDistributionType": "FullyReplicated"}}},
        ],
        OutputDataConfig={"S3OutputPath": f"s3://{BUCKET}/runs/{name}/output/"},
        CheckpointConfig={"S3Uri": f"s3://{BUCKET}/runs/{name}/checkpoints/", "LocalPath": "/opt/ml/checkpoints"},
        ResourceConfig={"InstanceType": a.instance, "InstanceCount": 1, "VolumeSizeInGB": 100},
        StoppingCondition={"MaxRuntimeInSeconds": int(a.max_hours * 3600)},
        Environment=env, Tags=TAGS + [{"Key": "Job", "Value": a.job}],
    )
    print(name)
    if a.wait:
        while True:
            d = sm.describe_training_job(TrainingJobName=name)
            print(time.strftime("%H:%M:%S"), d["TrainingJobStatus"], d.get("SecondaryStatus")); sys.stdout.flush()
            if d["TrainingJobStatus"] in ("Completed", "Failed", "Stopped"):
                print(d.get("FailureReason", "")); break
            time.sleep(60)


if __name__ == "__main__":
    main()
