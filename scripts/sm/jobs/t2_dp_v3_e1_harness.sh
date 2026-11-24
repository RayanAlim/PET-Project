# Track 2's harness on the eps=1 releases of flexdp-t2-dp-v3-e1-1124, whose harness steps did not run (the harness
# was not shipped with that job). No training. Submit with
#   --include external/PET-Project/flexdp_eval releases/<the four eps=1 release dirs> (submit.py drops anything under results/)
set -x
EPS=1
PUB=public_routers/HuggingFaceTB__SmolLM2-135M_t2v2_c10.safetensors
BASE=HuggingFaceTB/SmolLM2-135M
export FLEXDP_BASE_MODEL=$BASE FLEXDP_PUBLIC_ROUTER=$PUB
export PYTHONPATH=external/PET-Project:.
test -f $PUB || exit 2
test -f external/PET-Project/flexdp_eval/run_eval.py || { echo "missing Track 2 harness"; exit 2; }
D=releases
RESP=$D/train_expert_resp_R3_t2_dp_v3_e1_20261124-093053
GEN=$D/train_expert_gen_R3_t2_dp_v3_e1_20261124-103033
for R in $RESP $GEN ${RESP}-rt_dp_e1 ${GEN}-rt_dp_e1; do test -f $R/lora.safetensors || { echo "missing $R"; exit 2; }; done
TAG=t2_dp_v3_e$EPS
T2="python -m flexdp_eval.run_eval --model flexdp.eval.track2_adapter:load --ref $BASE --data data/track2_v2 --eps $EPS --delta 1e-5 --out results/track2"
rc=0
FLEXDP_RELEASES=$RESP $T2 --owner resp --run-id ${TAG}_standalone_resp --expert-map public=0,resp=1 || rc=$?
FLEXDP_RELEASES=$GEN $T2 --owner gen --run-id ${TAG}_standalone_gen --expert-map public=0,gen=1 || rc=$?
FLEXDP_RELEASES=${RESP}-rt_dp_e$EPS,${GEN}-rt_dp_e$EPS $T2 --owner resp --run-id ${TAG}_rt_merged_resp --expert-map public=0,resp=1,gen=2 || rc=$?
FLEXDP_RELEASES=${RESP}-rt_dp_e$EPS,${GEN}-rt_dp_e$EPS $T2 --owner gen --run-id ${TAG}_rt_merged_gen --expert-map public=0,resp=1,gen=2 || rc=$?
exit $rc
