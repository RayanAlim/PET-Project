# Gate 1 on Track 2 data, dev model, with the a-priori fixed router bias of -2 (chosen on the math/code stand-ins).
# Same data, seed, public router file and hyperparameters as t2_gate1_dev.sh; only the gating bias differs.
set -x
PUB=public_routers/HuggingFaceTB__SmolLM2-135M_t2v2_c10.safetensors
test -f $PUB || { echo "missing $PUB: ship the router from flexdp-t2-gate1-dev-1122, do not rebuild"; exit 2; }
sha256sum $PUB
TAG=t2_dev_fixed_m2
python -m flexdp.launch configs/t2_dev.yaml tag=$TAG gating.bias_mode=fixed gating.bias_init=-2.0
rc=$?
BASE=HuggingFaceTB/SmolLM2-135M
REL_RESP=$(ls -d releases/train_expert_resp_*${TAG}_* | tail -1)
REL_GEN=$(ls -d releases/train_expert_gen_*${TAG}_* | tail -1)
export FLEXDP_BASE_MODEL=$BASE FLEXDP_PUBLIC_ROUTER=$PUB
export PYTHONPATH=external/PET-Project:.
T2="python -m flexdp_eval.run_eval --model flexdp.eval.track2_adapter:load --ref $BASE --data data/track2_v2 --eps inf --delta 1e-6 --out results/track2"
FLEXDP_RELEASES=$REL_RESP,$REL_GEN $T2 --owner resp --run-id ${TAG}_merged_resp --expert-map public=0,resp=1,gen=2
FLEXDP_RELEASES=$REL_RESP,$REL_GEN $T2 --owner gen --run-id ${TAG}_merged_gen --expert-map public=0,resp=1,gen=2
FLEXDP_RELEASES=$REL_RESP $T2 --owner resp --run-id ${TAG}_standalone_resp --expert-map public=0,resp=1
FLEXDP_RELEASES=$REL_GEN $T2 --owner gen --run-id ${TAG}_standalone_gen --expert-map public=0,gen=1
exit $rc
