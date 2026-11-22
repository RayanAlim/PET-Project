# Recipe v2 on Track 2 data, dev model, eps = inf experts:
#  0) fail-fast GPU smoke of the two new code paths (public bias calibration, router tuning)
#  1) 3 epochs: calibrate the existing resp and gen experts into copies, merge + quick eval
#  2) 10 epochs: train resp (calibrated release), calibrate the existing gen expert, merge + quick eval
#  3) router tuning on the 10-epoch releases: non-private reference and eps=8, on the full training set and on a
#     hash-picked split of ~2,000 notes per owner
#  4) Track 2's harness on the 10-epoch baseline (standalone and merged)
#  5) eps=1 tuning runs; Track 2's harness on the eps=8 router-tuned merge
set -x
PUB=public_routers/HuggingFaceTB__SmolLM2-135M_t2v2_c10.safetensors
test -f $PUB || { echo "missing $PUB: ship the existing router, do not rebuild"; exit 2; }
sha256sum $PUB
BASE=HuggingFaceTB/SmolLM2-135M
export FLEXDP_BASE_MODEL=$BASE FLEXDP_PUBLIC_ROUTER=$PUB
export PYTHONPATH=external/PET-Project:.
T2="python -m flexdp_eval.run_eval --model flexdp.eval.track2_adapter:load --ref $BASE --data data/track2_v2 --eps inf --delta 1e-6 --out results/track2"
C=configs/t2_dev_v2.yaml
RT=configs/t2_dev_router_tune.yaml
RESP3=releases/train_expert_resp_R0_t2_dev_v2_ep3_20261122-195509
GEN3=releases/train_expert_gen_R0_t2_dev_gen_ep3_20261122-174708
GEN10=releases/train_expert_gen_R0_t2_dev_gen_ep10_20261122-182133
rc=0

# 0) smoke (tiny, a few minutes); stop here if a new code path is broken on GPU
python scripts/calibrate_release.py $C $GEN3 /tmp/smoke_gen3_cal owner=gen release.calibrate_bias.n_cal=32 release.calibrate_bias.n_val=16 || exit 3
python -m flexdp.launch $RT "releases=[$RESP3,$GEN3]" tag=gpusmoke wandb=false data.max_train_docs=256 router_tune.steps=3 router_tune.logical_batch=32 \
  router_tune.public_batch=16 router_tune.n_public_docs=200 router_tune.target_eps=8.0 router_tune.log_every=1 router_tune.doc_hash_mod=3 \
  release.calibrate_bias.n_cal=32 release.calibrate_bias.n_val=16 eval.n_docs=16 || exit 3
rm -rf releases/*-rt_gpusmoke results/runs/*gpusmoke* /tmp/smoke_gen3_cal
grep -v gpusmoke results/results.csv > /tmp/r.csv && cp /tmp/r.csv results/results.csv

# 1) 3 epochs, quick eval only
python scripts/calibrate_release.py $C $RESP3 ${RESP3}-cal owner=resp train.epochs=3 || rc=$?
python scripts/calibrate_release.py $C $GEN3 ${GEN3}-cal owner=gen train.epochs=3 || rc=$?
python -m flexdp.launch $C kind=gate1 "reuse_releases=[${RESP3}-cal,${GEN3}-cal]" train.epochs=3 tag=t2_dev_v2_ep3 || rc=$?

# 2) 10 epochs
TAG=t2_dev_v2_ep10
python -m flexdp.launch $C kind=train_expert owner=resp data.train=jsonl:data/track2_v2/resp train.epochs=10 tag=$TAG || rc=$?
RESP10=$(ls -d releases/train_expert_resp_R0_${TAG}_* | grep -v -e '-rt_' -e '-cal$' | tail -1)
python scripts/calibrate_release.py $C $GEN10 ${GEN10}-cal owner=gen train.epochs=10 || rc=$?
python -m flexdp.launch $C kind=gate1 "reuse_releases=[$RESP10,${GEN10}-cal]" train.epochs=10 tag=$TAG || rc=$?

# 3) router tuning on the 10-epoch releases
#    full training set (best case; in a DP recipe this would share the budget with DP-SGD) ...
R="releases=[$RESP10,${GEN10}-cal]"
python -m flexdp.launch $RT "$R" tag=rt_np || rc=$?
python -m flexdp.launch $RT "$R" tag=rt_e8 router_tune.target_eps=8.0 || rc=$?
#    ... and a hash-picked tuning split of about 2,000 ordinary notes per owner (disjoint from training in a DP recipe,
#    so it runs at the full eps); same number of rounds as the full-data runs
S="router_tune.doc_hash_mod=11 router_tune.steps=175"
python -m flexdp.launch $RT "$R" tag=rt_split_e8 $S router_tune.target_eps=8.0 || rc=$?

# 4) Track 2's harness on the 10-epoch baseline
FLEXDP_RELEASES=$RESP10 $T2 --owner resp --run-id ${TAG}_standalone_resp --expert-map public=0,resp=1 || rc=$?
FLEXDP_RELEASES=${GEN10}-cal $T2 --owner gen --run-id ${TAG}_standalone_gen --expert-map public=0,gen=1 || rc=$?
FLEXDP_RELEASES=$RESP10,${GEN10}-cal $T2 --owner resp --run-id ${TAG}_merged_resp --expert-map public=0,resp=1,gen=2 || rc=$?
FLEXDP_RELEASES=$RESP10,${GEN10}-cal $T2 --owner gen --run-id ${TAG}_merged_gen --expert-map public=0,resp=1,gen=2 || rc=$?

# 5) the eps=1 tuning runs, then Track 2's harness on the eps=8 router-tuned merge
python -m flexdp.launch $RT "$R" tag=rt_e1 router_tune.target_eps=1.0 || rc=$?
python -m flexdp.launch $RT "$R" tag=rt_split_e1 $S router_tune.target_eps=1.0 || rc=$?
python -m flexdp.launch $RT "$R" tag=rt_split_np $S || rc=$?
FLEXDP_RELEASES=${RESP10}-rt_rt_e8,${GEN10}-cal-rt_rt_e8 $T2 --owner resp --run-id ${TAG}_rt_e8_merged_resp --expert-map public=0,resp=1,gen=2 || rc=$?
FLEXDP_RELEASES=${RESP10}-rt_rt_e8,${GEN10}-cal-rt_rt_e8 $T2 --owner gen --run-id ${TAG}_rt_e8_merged_gen --expert-map public=0,resp=1,gen=2 || rc=$?
exit $rc
