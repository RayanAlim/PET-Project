# DP experts on Track 2 data, dev model, recipe v3 (Track 3's accounting: disjoint splits, delta 1e-5, PRV), one
# target eps per job (EPS, set by the wrapper scripts t2_dp_dev_v3_e8.sh / t2_dp_dev_v3_e1.sh):
#  0) fail-fast GPU smoke of the code paths that have not run on a GPU yet
#  1) DP router init + DP-SGD expert per owner (bias calibrated on public data per release), merge + quick eval
#  2) the same merge with ONE calibration quantile for both owners (merge-time, public data only)
#  3) BASELINE=1 only: the eps=inf 10-epoch merges of the previous job re-evaluated with one common quantile
#  4) Track 2's harness on the standalone DP experts
#  5) DP router tuning on the disjoint tuning split (common-quantile bias afterwards), then Track 2's harness on that merge
set -x
EPS=${EPS:?set EPS}
PUB=public_routers/HuggingFaceTB__SmolLM2-135M_t2v2_c10.safetensors
test -f $PUB || { echo "missing $PUB: ship the existing router, do not rebuild"; exit 2; }
sha256sum $PUB
BASE=HuggingFaceTB/SmolLM2-135M
export FLEXDP_BASE_MODEL=$BASE FLEXDP_PUBLIC_ROUTER=$PUB
export PYTHONPATH=external/PET-Project:.
test -f external/PET-Project/flexdp_eval/run_eval.py || { echo "missing Track 2 harness: submit with --include external/PET-Project/flexdp_eval"; exit 2; }
C=configs/t2_dp_dev_v3.yaml
RT=configs/t2_dev_router_tune_v3.yaml
V2=configs/t2_dev_v2.yaml
TAG=t2_dp_v3_e$EPS
T2="python -m flexdp_eval.run_eval --model flexdp.eval.track2_adapter:load --ref $BASE --data data/track2_v2 --eps $EPS --delta 1e-5 --out results/track2"
rc=0
python -m pytest tests/test_budget.py tests/test_splits.py tests/test_calibrate.py -q 2>&1 | tail -2

# 0) smoke (tiny, a few minutes): DP expert (dp_gauss init, PRV, disjoint splits, calibration), merge calibration,
#    router tuning on the tuning split with the joint bias. Exit before anything expensive if a path is broken.
SM="wandb=false data.max_train_docs=1200 train.epochs=1 dp.logical_batch=64 eval.n_docs=16 release.calibrate_bias.n_cal=32 release.calibrate_bias.n_val=16"
for O in resp gen; do
  python -m flexdp.launch $C kind=train_expert owner=$O data.train=jsonl:data/track2_v2/$O dp.target_eps=$EPS.0 tag=gpusmoke $SM || exit 3
done
SR=$(ls -d releases/train_expert_resp_R3_gpusmoke_* | tail -1); SG=$(ls -d releases/train_expert_gen_R3_gpusmoke_* | tail -1)
python -m flexdp.launch $C kind=merge_calibrate "releases=[$SR,$SG]" tag=gpusmoke $SM || exit 3
python -m flexdp.launch $RT "releases=[$SR,$SG]" tag=gpusmoke router_tune.target_eps=$EPS.0 router_tune.steps=3 router_tune.logical_batch=32 \
  router_tune.public_batch=16 router_tune.n_public_docs=200 router_tune.log_every=1 $SM || exit 3
rm -rf releases/*gpusmoke* results/runs/*gpusmoke*
grep -v gpusmoke results/results.csv > /tmp/r.csv && cp /tmp/r.csv results/results.csv

# 1) DP experts
for O in resp gen; do
  python -m flexdp.launch $C kind=train_expert owner=$O data.train=jsonl:data/track2_v2/$O dp.target_eps=$EPS.0 tag=$TAG || rc=$?
done
RESP=$(ls -d releases/train_expert_resp_R3_${TAG}_* | grep -v -e '-rt_' -e '-mc_' | tail -1)
GEN=$(ls -d releases/train_expert_gen_R3_${TAG}_* | grep -v -e '-rt_' -e '-mc_' | tail -1)
python -m flexdp.launch $C kind=gate1 "reuse_releases=[$RESP,$GEN]" tag=$TAG || rc=$?

# 2) same merge, one calibration quantile for both owners
python -m flexdp.launch $C kind=merge_calibrate "releases=[$RESP,$GEN]" tag=$TAG || rc=$?

# 3) eps=inf 10-epoch merges of flexdp-t2-dev-v2-rt-1122b with one common quantile (no tuning, and each tuned variant)
if [ "${BASELINE:-0}" = 1 ]; then
  R10=releases/train_expert_resp_R0_t2_dev_v2_ep10_20261122-211640
  G10=releases/train_expert_gen_R0_t2_dev_gen_ep10_20261122-182133-cal
  python -m flexdp.launch $V2 kind=merge_calibrate "releases=[$R10,$G10]" train.epochs=10 tag=ep10 || rc=$?
  for V in rt_np rt_e8 rt_e1 rt_split_e8 rt_split_e1; do
    python -m flexdp.launch $V2 kind=merge_calibrate "releases=[${R10}-rt_$V,${G10}-rt_$V]" train.epochs=10 tag=ep10_$V || rc=$?
  done
fi

# 4) Track 2's harness on the standalone DP experts
FLEXDP_RELEASES=$RESP $T2 --owner resp --run-id ${TAG}_standalone_resp --expert-map public=0,resp=1 || rc=$?
FLEXDP_RELEASES=$GEN $T2 --owner gen --run-id ${TAG}_standalone_gen --expert-map public=0,gen=1 || rc=$?

# 5) DP router tuning on the disjoint tuning split, then the harness on the tuned merge
python -m flexdp.launch $RT "releases=[$RESP,$GEN]" tag=dp_e$EPS router_tune.target_eps=$EPS.0 || rc=$?
FLEXDP_RELEASES=${RESP}-rt_dp_e$EPS,${GEN}-rt_dp_e$EPS $T2 --owner resp --run-id ${TAG}_rt_merged_resp --expert-map public=0,resp=1,gen=2 || rc=$?
FLEXDP_RELEASES=${RESP}-rt_dp_e$EPS,${GEN}-rt_dp_e$EPS $T2 --owner gen --run-id ${TAG}_rt_merged_gen --expert-map public=0,resp=1,gen=2 || rc=$?
exit $rc
