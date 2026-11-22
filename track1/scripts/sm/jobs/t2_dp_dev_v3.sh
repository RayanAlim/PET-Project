# DP experts on Track 2 data, dev model, recipe v3 (Track 3's accounting: disjoint splits, delta 1e-5, PRV):
# for each target eps: DP router init + DP-SGD expert per owner (bias calibrated on public data), merge + quick eval,
# DP router tuning on the disjoint tuning split, then Track 2's harness on the standalone experts and the tuned merge.
# EPS_LIST is set at submit time through the job name suffix below (default "8 1").
set -x
PUB=public_routers/HuggingFaceTB__SmolLM2-135M_t2v2_c10.safetensors
test -f $PUB || { echo "missing $PUB: ship the existing router, do not rebuild"; exit 2; }
sha256sum $PUB
BASE=HuggingFaceTB/SmolLM2-135M
export FLEXDP_BASE_MODEL=$BASE FLEXDP_PUBLIC_ROUTER=$PUB
export PYTHONPATH=external/PET-Project:.
C=configs/t2_dp_dev_v3.yaml
RT=configs/t2_dev_router_tune_v3.yaml
rc=0
python -m pytest tests/test_budget.py tests/test_splits.py -q -k "router_init or ledger or carve" 2>&1 | tail -2
for EPS in ${EPS_LIST:-8 1}; do
  TAG=t2_dp_v3_e$EPS
  T2="python -m flexdp_eval.run_eval --model flexdp.eval.track2_adapter:load --ref $BASE --data data/track2_v2 --eps $EPS --delta 1e-5 --out results/track2"
  for O in resp gen; do
    python -m flexdp.launch $C kind=train_expert owner=$O data.train=jsonl:data/track2_v2/$O dp.target_eps=$EPS.0 tag=$TAG || rc=$?
  done
  RESP=$(ls -d releases/train_expert_resp_R3_${TAG}_* | grep -v -e '-rt_' | tail -1)
  GEN=$(ls -d releases/train_expert_gen_R3_${TAG}_* | grep -v -e '-rt_' | tail -1)
  python -m flexdp.launch $C kind=gate1 "reuse_releases=[$RESP,$GEN]" tag=$TAG || rc=$?
  python -m flexdp.launch $RT "releases=[$RESP,$GEN]" tag=dp_e$EPS router_tune.target_eps=$EPS.0 || rc=$?
  FLEXDP_RELEASES=$RESP $T2 --owner resp --run-id ${TAG}_standalone_resp --expert-map public=0,resp=1 || rc=$?
  FLEXDP_RELEASES=$GEN $T2 --owner gen --run-id ${TAG}_standalone_gen --expert-map public=0,gen=1 || rc=$?
  FLEXDP_RELEASES=${RESP}-rt_dp_e$EPS,${GEN}-rt_dp_e$EPS $T2 --owner resp --run-id ${TAG}_rt_merged_resp --expert-map public=0,resp=1,gen=2 || rc=$?
  FLEXDP_RELEASES=${RESP}-rt_dp_e$EPS,${GEN}-rt_dp_e$EPS $T2 --owner gen --run-id ${TAG}_rt_merged_gen --expert-map public=0,resp=1,gen=2 || rc=$?
done
exit $rc
