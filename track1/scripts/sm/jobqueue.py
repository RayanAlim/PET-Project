"""Submit queued jobs as SageMaker slots free up.
  python scripts/sm/jobqueue.py job.sh:ml.g6e.4xlarge:3 other.sh:ml.g6.2xlarge:2 ...
A job is submitted when (#active flexdp jobs < MAX_ACTIVE) and its instance type has no active job.
Prints one line per submission; exits when the queue is empty. Hard stop: never submits after STOP_UTC."""
import datetime, subprocess, sys, time, boto3
MAX_ACTIVE = int(__import__("os").environ.get("MAX_ACTIVE", "4"))
STOP_UTC = datetime.datetime(2026, 11, 9, 12, 30, tzinfo=datetime.timezone.utc)  # no new launches after this
sm = boto3.Session(profile_name="10k", region_name="us-east-1").client("sagemaker")
queue = [a.split(":") for a in sys.argv[1:]]
while queue:
    if datetime.datetime.now(datetime.timezone.utc) > STOP_UTC:
        print("QUEUE: past launch cutoff, dropping:", queue, flush=True); break
    act = sm.list_training_jobs(NameContains="flexdp", StatusEquals="InProgress", MaxResults=50)["TrainingJobSummaries"]
    types = set()
    for j in act:
        types.add(sm.describe_training_job(TrainingJobName=j["TrainingJobName"])["ResourceConfig"]["InstanceType"])
    for q in list(queue):
        job, inst, hrs = q
        if len(act) + 0 < MAX_ACTIVE and inst not in types:
            name = f"flexdp-{job.replace('.sh','').replace('_','-')}-{inst.split('.')[1]}-{time.strftime('%H%M')}"
            out = subprocess.run([sys.executable, "scripts/sm/submit.py", job, "--instance", inst, "--max-hours", hrs,
                                  "--name", name], capture_output=True, text=True)
            print(f"QUEUE: submitted {name}: {out.stdout.strip().splitlines()[-1:] or out.stderr[-300:]}", flush=True)
            queue.remove(q); types.add(inst); act.append({"TrainingJobName": name})
    time.sleep(60)
print("QUEUE: empty", flush=True)
