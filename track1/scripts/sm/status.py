"""Status of flexdp SageMaker jobs (+ tail of each running job's job.log from S3) and billed time so far."""
import sys, time, boto3
BUCKET = "flexdp-track1-182102543876"
PRICE = {"ml.g6e.xlarge": 2.61, "ml.g6e.2xlarge": 2.80, "ml.g6e.4xlarge": 3.76, "ml.g6e.8xlarge": 5.66, "ml.g5.2xlarge": 1.515, "ml.g6.2xlarge": 1.222, "ml.g7e.2xlarge": 4.204, "ml.g7.2xlarge": 3.15, "ml.g5.xlarge": 1.41, "ml.g6.xlarge": 1.01}
s = boto3.Session(profile_name="10k", region_name="us-east-1"); sm = s.client("sagemaker"); s3 = s.client("s3")
tail = int(sys.argv[1]) if len(sys.argv) > 1 else 3
jobs = sm.list_training_jobs(NameContains="flexdp", MaxResults=50, SortBy="CreationTime", SortOrder="Descending")["TrainingJobSummaries"]
total = 0.0
for j in jobs:
    d = sm.describe_training_job(TrainingJobName=j["TrainingJobName"])
    it = d["ResourceConfig"]["InstanceType"]
    billed = d.get("BillableTimeInSeconds") or 0
    if d["TrainingJobStatus"] == "InProgress" and d.get("TrainingStartTime"):
        billed = time.time() - d["TrainingStartTime"].timestamp()
    cost = billed / 3600 * PRICE.get(it, 3.0); total += cost
    print(f"{j['TrainingJobName']:45s} {it:15s} {d['TrainingJobStatus']:10s} {d.get('SecondaryStatus',''):12s} {billed/60:6.1f} min ~${cost:5.2f} {d.get('FailureReason','')[:150]}")
    if d["TrainingJobStatus"] in ("InProgress", "Failed") and tail:
        try:
            body = s3.get_object(Bucket=BUCKET, Key=f"runs/{j['TrainingJobName']}/checkpoints/job.log")["Body"].read().decode(errors="replace")
            for line in body.strip().splitlines()[-tail:]:
                print("    |", line[:220])
        except Exception:
            pass
print(f"approx total billed: ${total:.2f}")
