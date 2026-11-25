# eps = inf baseline matched to recipe v3 on Track 2 data v2, dev model (configs/t2_dev_v3_inf.yaml):
#  0) fail-fast smoke of the non-private path with disjoint splits
#  1) non-private expert per owner on the train split, merge + quick eval
#  2) the same merge with one calibration quantile
#  3) Track 2's harness on the standalone experts
#  4) non-private router tuning on the same tuning split as the DP runs, then the harness on that merge
set -x
PUB=public_routers/HuggingFaceTB__SmolLM2-135M_t2v2_c10.safetensors
test -f $PUB || { echo "missing $PUB: ship the existing router, do not rebuild"; exit 2; }
sha256sum $PUB
BASE=HuggingFaceTB/SmolLM2-135M
export FLEXDP_BASE_MODEL=$BASE FLEXDP_PUBLIC_ROUTER=$PUB
export PYTHONPATH=external/PET-Project:.
test -f external/PET-Project/flexdp_eval/run_eval.py || { echo "missing Track 2 harness: submit with --include external/PET-Project/flexdp_eval"; exit 2; }
C=configs/t2_dev_v3_inf.yaml
RT=configs/t2_dev_router_tune_v3.yaml
TAG=t2_v3_inf
T2="python -m flexdp_eval.run_eval --model flexdp.eval.track2_adapter:load --ref $BASE --data data/track2_v2 --eps inf --delta 1e-5 --out results/track2"
rc=0
python -m pytest tests/test_budget.py tests/test_splits.py tests/test_calibrate.py -q 2>&1 | tail -2

SM="wandb=false data.max_train_docs=1200 train.epochs=1 eval.n_docs=16 release.calibrate_bias.n_cal=32 release.calibrate_bias.n_val=16"
for O in resp gen; do
  python -m flexdp.launch $C kind=train_expert owner=$O data.train=jsonl:data/track2_v2/$O tag=gpusmoke $SM || exit 3
done
SR=$(ls -d releases/train_expert_resp_R3_gpusmoke_* | tail -1); SG=$(ls -d releases/train_expert_gen_R3_gpusmoke_* | tail -1)
python -m flexdp.launch $C kind=merge_calibrate "releases=[$SR,$SG]" tag=gpusmoke $SM || exit 3
python -m flexdp.launch $RT "releases=[$SR,$SG]" tag=gpusmoke router_tune.target_eps=null router_tune.steps=3 router_tune.logical_batch=32 \
  router_tune.public_batch=16 router_tune.n_public_docs=200 router_tune.log_every=1 $SM || exit 3
rm -rf releases/*gpusmoke* results/runs/*gpusmoke*
grep -v gpusmoke results/results.csv > /tmp/r.csv && cp /tmp/r.csv results/results.csv

for O in resp gen; do
  python -m flexdp.launch $C kind=train_expert owner=$O data.train=jsonl:data/track2_v2/$O tag=$TAG || rc=$?
done
RESP=$(ls -d releases/train_expert_resp_R3_${TAG}_* | grep -v -e '-rt_' -e '-mc_' | tail -1)
GEN=$(ls -d releases/train_expert_gen_R3_${TAG}_* | grep -v -e '-rt_' -e '-mc_' | tail -1)
python -m flexdp.launch $C kind=gate1 "reuse_releases=[$RESP,$GEN]" tag=$TAG || rc=$?
python -m flexdp.launch $C kind=merge_calibrate "releases=[$RESP,$GEN]" tag=$TAG || rc=$?

FLEXDP_RELEASES=$RESP $T2 --owner resp --run-id ${TAG}_standalone_resp --expert-map public=0,resp=1 || rc=$?
FLEXDP_RELEASES=$GEN $T2 --owner gen --run-id ${TAG}_standalone_gen --expert-map public=0,gen=1 || rc=$?

python -m flexdp.launch $RT "releases=[$RESP,$GEN]" tag=np_v3 router_tune.target_eps=null || rc=$?
FLEXDP_RELEASES=${RESP}-rt_np_v3,${GEN}-rt_np_v3 $T2 --owner resp --run-id ${TAG}_rt_merged_resp --expert-map public=0,resp=1,gen=2 || rc=$?
FLEXDP_RELEASES=${RESP}-rt_np_v3,${GEN}-rt_np_v3 $T2 --owner gen --run-id ${TAG}_rt_merged_gen --expert-map public=0,resp=1,gen=2 || rc=$?
exit $rc
