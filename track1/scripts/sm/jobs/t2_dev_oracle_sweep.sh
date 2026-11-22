# Dev-model diagnostics on Track 2 data, all R0 (non-private) and EXPLORATORY:
#  A0) per-layer router bias calibrated on public data only (merge-time post-processing)
#  A) oracle-router ceiling on the released resp+gen experts (learned-bias and fixed-bias runs)
#  B) leakage regime: gen expert trained for 3 and 10 epochs (same recipe as t2_gate1_dev, only epochs differ),
#     each scored with Track 2's harness as a standalone model. gen is used as the surrogate owner for choosing
#     the regime; resp is not looked at here.
set -x
PUB=public_routers/HuggingFaceTB__SmolLM2-135M_t2v2_c10.safetensors
test -f $PUB || { echo "missing $PUB"; exit 2; }
sha256sum $PUB
BASE=HuggingFaceTB/SmolLM2-135M
L_RESP=$(ls -d releases/train_expert_resp_R0_t2_dev_2026* | tail -1); L_GEN=$(ls -d releases/train_expert_gen_R0_t2_dev_2026* | tail -1)
F_RESP=$(ls -d releases/train_expert_resp_R0_t2_dev_fixed_m2_* | tail -1); F_GEN=$(ls -d releases/train_expert_gen_R0_t2_dev_fixed_m2_* | tail -1)
# A0) public-data bias calibration what-if (fast)
python scripts/calibrate_bias.py --base $BASE --public_router $PUB --set learned=$L_RESP,$L_GEN --set fixed=$F_RESP,$F_GEN --set learned_resp_only=$L_RESP --q 0.99 0.999 --n_cal 1000 --out results/t2_dev_calibrate_bias.json
python scripts/oracle_router.py --base $BASE --public_router $PUB --set learned=$L_RESP,$L_GEN --set fixed=$F_RESP,$F_GEN --out results/t2_dev_oracle_router.json
rc=$?
export FLEXDP_BASE_MODEL=$BASE FLEXDP_PUBLIC_ROUTER=$PUB
export PYTHONPATH=external/PET-Project:.
T2="python -m flexdp_eval.run_eval --model flexdp.eval.track2_adapter:load --ref $BASE --data data/track2_v2 --eps inf --delta 1e-6 --out results/track2"
for EP in 3 10; do
  TAG=t2_dev_gen_ep$EP
  python -m flexdp.launch configs/t2_dev.yaml kind=train_expert owner=gen data.train=jsonl:data/track2_v2/gen train.epochs=$EP tag=$TAG || rc=$?
  REL=$(ls -d releases/train_expert_gen_R0_${TAG}_* | tail -1)
  FLEXDP_RELEASES=$REL $T2 --owner gen --run-id ${TAG}_standalone --expert-map public=0,gen=1 || rc=$?
done
exit $rc
