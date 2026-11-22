# Gate 1 on Track 2 data, dev model, recipe v2: learned bias in training, release bias calibrated on public data
# (configs/t2_dev_v2.yaml). Same data, seed and public router file as the earlier t2 runs. Then Track 2's harness.
set -x
PUB=public_routers/HuggingFaceTB__SmolLM2-135M_t2v2_c10.safetensors
test -f $PUB || { echo "missing $PUB: ship the existing router, do not rebuild"; exit 2; }
sha256sum $PUB
python -m pytest tests/test_calibrate.py -q 2>&1 | tail -2
TAG=t2_dev_v2
python -m flexdp.launch configs/t2_dev_v2.yaml tag=$TAG $EXTRA
rc=$?
BASE=HuggingFaceTB/SmolLM2-135M
REL_RESP=$(ls -d releases/train_expert_resp_R0_${TAG}_* | tail -1)
REL_GEN=$(ls -d releases/train_expert_gen_R0_${TAG}_* | tail -1)
export FLEXDP_BASE_MODEL=$BASE FLEXDP_PUBLIC_ROUTER=$PUB
export PYTHONPATH=external/PET-Project:.
T2="python -m flexdp_eval.run_eval --model flexdp.eval.track2_adapter:load --ref $BASE --data data/track2_v2 --eps inf --delta 1e-6 --out results/track2"
FLEXDP_RELEASES=$REL_RESP $T2 --owner resp --run-id ${TAG}_standalone_resp --expert-map public=0,resp=1 || rc=$?
FLEXDP_RELEASES=$REL_GEN $T2 --owner gen --run-id ${TAG}_standalone_gen --expert-map public=0,gen=1 || rc=$?
FLEXDP_RELEASES=$REL_RESP,$REL_GEN $T2 --owner resp --run-id ${TAG}_merged_resp --expert-map public=0,resp=1,gen=2 || rc=$?
FLEXDP_RELEASES=$REL_RESP,$REL_GEN $T2 --owner gen --run-id ${TAG}_merged_gen --expert-map public=0,resp=1,gen=2 || rc=$?
exit $rc
