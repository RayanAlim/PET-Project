"""Race pairs of equivalent SageMaker jobs; when one leaves the capacity queue (starts Downloading/Training),
stop the other. Prints one line per event; exits when every pair is resolved."""
import sys, time, boto3
sm = boto3.Session(profile_name="10k", region_name="us-east-1").client("sagemaker")
pairs = [p.split(",") for p in sys.argv[1:]]
done = set()
def state(n):
    d = sm.describe_training_job(TrainingJobName=n)
    return d["TrainingJobStatus"], d.get("SecondaryStatus", "")
while len(done) < len(pairs):
    for i, (a, b) in enumerate(pairs):
        if i in done:
            continue
        try:
            sa, sb = state(a), state(b)
        except Exception as e:
            print("err", e, flush=True); continue
        started = lambda s: s[0] != "InProgress" or s[1] not in ("Starting", "Pending")
        if started(sa) or started(sb):
            win, lose = (a, b) if started(sa) else (b, a)
            try:
                sm.stop_training_job(TrainingJobName=lose)
            except Exception as e:
                print("stop err", lose, e, flush=True)
            print(f"RACE: {win} won ({state(win)}); stopped {lose}", flush=True)
            done.add(i)
    time.sleep(30)
print("RACE: all pairs resolved", flush=True)
