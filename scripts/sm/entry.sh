#!/bin/bash
# SageMaker container entrypoint. Outputs go to /opt/ml/checkpoints (continuously synced to S3).
set -uo pipefail
OUT=/opt/ml/checkpoints; mkdir -p $OUT
exec > >(tee -a $OUT/job.log) 2>&1
echo "[entry] $(date -u) host=$(hostname)"; nvidia-smi --query-gpu=name,memory.total --format=csv
mkdir -p /opt/repo && tar -xzf /opt/ml/input/data/code/code.tar.gz -C /opt/repo && cd /opt/repo
tar -xf /opt/ml/input/data/data/data.tar -C /opt/repo
pip install -q -r requirements-sm.txt 2>&1 | tail -3
python -c "import torch,transformers,opacus;print('[entry] torch',torch.__version__,'tf',transformers.__version__,'opacus',opacus.__version__, 'cuda', torch.cuda.is_available())"
export HF_HOME=/tmp/hf WANDB_DIR=/tmp/wandb PYTHONUNBUFFERED=1; mkdir -p $WANDB_DIR
# results/releases/public_routers live under $OUT so partial results survive a crash/timeout
for d in results releases public_routers; do mkdir -p $OUT/$d; [ -d $d ] && cp -rn $d/. $OUT/$d/ 2>/dev/null; rm -rf $d; ln -s $OUT/$d $d; done
echo "$GIT_COMMIT" > $OUT/git_commit.txt
bash "scripts/sm/jobs/${JOB_SCRIPT}"
rc=$?
echo "[entry] job script exit code $rc at $(date -u)"
exit $rc
