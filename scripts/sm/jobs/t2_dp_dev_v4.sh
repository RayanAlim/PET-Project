# Recipe v4 (whitened, frozen router; configs/t2_dp_dev_v4.yaml) on Track 2 data v2, dev model, one target eps (EPS):
#  0) fail-fast smoke  1) DP router init + whitening + DP-SGD expert per owner, merge + quick eval
#  2) the same merge with one calibration quantile  3) Track 2's harness on the standalone experts and on that merge
# Same data, splits, harness and delta as t2_dp_dev_v3.sh, so the rows are comparable with the recipe-v3 grid.
set -x
EPS=${EPS:?set EPS}
KAPPA=${KAPPA:-2.0}
PUB=public_routers/HuggingFaceTB__SmolLM2-135M_t2v2_c10.safetensors
test -f $PUB || { echo "missing $PUB: ship the existing router, do not rebuild"; exit 2; }
sha256sum $PUB
BASE=HuggingFaceTB/SmolLM2-135M
export FLEXDP_BASE_MODEL=$BASE FLEXDP_PUBLIC_ROUTER=$PUB
export PYTHONPATH=external/PET-Project:.
test -f external/PET-Project/flexdp_eval/run_eval.py || { echo "missing Track 2 harness: submit with --include external/PET-Project/flexdp_eval"; exit 2; }
C=${CFG:-configs/t2_dp_dev_v4.yaml}          # CFG / TAGBASE: a variant of the recipe (e.g. configs/t2_dp_dev_v4p.yaml)
TAG=${TAGBASE:-t2_dp_v4}_e$EPS
K="router_init.whiten.kappa=$KAPPA"
T2="python -m flexdp_eval.run_eval --model flexdp.eval.track2_adapter:load --ref $BASE --data data/track2_v2 --eps $EPS --delta 1e-5 --out results/track2"
rc=0
python -m pytest tests/test_whiten.py tests/test_budget.py tests/test_splits.py tests/test_calibrate.py -q 2>&1 | tail -2

SM="wandb=false data.max_train_docs=1200 train.epochs=1 dp.logical_batch=64 eval.n_docs=16 release.calibrate_bias.n_cal=32 release.calibrate_bias.n_val=16"
for O in resp gen; do
  python -m flexdp.launch $C kind=train_expert owner=$O data.train=jsonl:data/track2_v2/$O dp.target_eps=$EPS.0 $K tag=gpusmoke $SM || exit 3
done
SR=$(ls -d releases/train_expert_resp_R3_gpusmoke_* | tail -1); SG=$(ls -d releases/train_expert_gen_R3_gpusmoke_* | tail -1)
python -m flexdp.launch $C kind=merge_calibrate "releases=[$SR,$SG]" tag=gpusmoke $SM || exit 3
rm -rf releases/*gpusmoke* results/runs/*gpusmoke*
grep -v gpusmoke results/results.csv > /tmp/r.csv && cp /tmp/r.csv results/results.csv

for O in resp gen; do
  python -m flexdp.launch $C kind=train_expert owner=$O data.train=jsonl:data/track2_v2/$O dp.target_eps=$EPS.0 $K tag=$TAG || rc=$?
done
RESP=$(ls -d releases/train_expert_resp_R3_${TAG}_* | grep -v -e '-rt_' -e '-mc_' | tail -1)
GEN=$(ls -d releases/train_expert_gen_R3_${TAG}_* | grep -v -e '-rt_' -e '-mc_' | tail -1)
python -m flexdp.launch $C kind=gate1 "reuse_releases=[$RESP,$GEN]" tag=$TAG || rc=$?
python -m flexdp.launch $C kind=merge_calibrate "releases=[$RESP,$GEN]" tag=$TAG || rc=$?

FLEXDP_RELEASES=$RESP $T2 --owner resp --run-id ${TAG}_standalone_resp --expert-map public=0,resp=1 || rc=$?
FLEXDP_RELEASES=$GEN $T2 --owner gen --run-id ${TAG}_standalone_gen --expert-map public=0,gen=1 || rc=$?
FLEXDP_RELEASES=${RESP}-mc_$TAG,${GEN}-mc_$TAG $T2 --owner resp --run-id ${TAG}_mc_merged_resp --expert-map public=0,resp=1,gen=2 || rc=$?
FLEXDP_RELEASES=${RESP}-mc_$TAG,${GEN}-mc_$TAG $T2 --owner gen --run-id ${TAG}_mc_merged_gen --expert-map public=0,resp=1,gen=2 || rc=$?
exit $rc
