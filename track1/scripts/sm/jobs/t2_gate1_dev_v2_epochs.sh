# Recipe v2 baseline (eps = inf) on Track 2 data, dev model, at 3 and 10 epochs:
#   train the resp expert (release bias calibrated on public data), calibrate the gen expert already trained with the
#   same recipe and epochs in flexdp-t2-dev-oracle-sweep-1122 (into a copy), merge + quick eval, then Track 2's harness
#   on both standalone models and both sides of the merge.
set -x
PUB=public_routers/HuggingFaceTB__SmolLM2-135M_t2v2_c10.safetensors
test -f $PUB || { echo "missing $PUB: ship the existing router, do not rebuild"; exit 2; }
sha256sum $PUB
BASE=HuggingFaceTB/SmolLM2-135M
export FLEXDP_BASE_MODEL=$BASE FLEXDP_PUBLIC_ROUTER=$PUB
export PYTHONPATH=external/PET-Project:.
T2="python -m flexdp_eval.run_eval --model flexdp.eval.track2_adapter:load --ref $BASE --data data/track2_v2 --eps inf --delta 1e-6 --out results/track2"
C=configs/t2_dev_v2.yaml
rc=0
python -m pytest tests/test_calibrate.py -q 2>&1 | tail -2
for EP in 3 10; do
  TAG=t2_dev_v2_ep$EP
  python -m flexdp.launch $C kind=train_expert owner=resp data.train=jsonl:data/track2_v2/resp train.epochs=$EP tag=$TAG || rc=$?
  REL_RESP=$(ls -d releases/train_expert_resp_R0_${TAG}_* | tail -1)
  SRC_GEN=$(ls -d releases/train_expert_gen_R0_t2_dev_gen_ep${EP}_2026* | grep -v -- '-cal$' | tail -1)
  REL_GEN=${SRC_GEN}-cal
  python scripts/calibrate_release.py $C $SRC_GEN $REL_GEN owner=gen train.epochs=$EP || rc=$?
  python -m flexdp.launch $C kind=gate1 "reuse_releases=[$REL_RESP,$REL_GEN]" train.epochs=$EP tag=$TAG || rc=$?
  FLEXDP_RELEASES=$REL_RESP $T2 --owner resp --run-id ${TAG}_standalone_resp --expert-map public=0,resp=1 || rc=$?
  FLEXDP_RELEASES=$REL_GEN $T2 --owner gen --run-id ${TAG}_standalone_gen --expert-map public=0,gen=1 || rc=$?
  FLEXDP_RELEASES=$REL_RESP,$REL_GEN $T2 --owner resp --run-id ${TAG}_merged_resp --expert-map public=0,resp=1,gen=2 || rc=$?
  FLEXDP_RELEASES=$REL_RESP,$REL_GEN $T2 --owner gen --run-id ${TAG}_merged_gen --expert-map public=0,resp=1,gen=2 || rc=$?
done
exit $rc
