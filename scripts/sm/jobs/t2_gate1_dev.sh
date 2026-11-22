# Gate 1 on Track 2's release (owners resp/gen), dev model, then Track 2's own eval harness on the result.
# Needs external/PET-Project/flexdp_eval in the code tarball: submit with --include external/PET-Project/flexdp_eval
set -x
python -m pytest tests/test_track2.py -q 2>&1 | tail -3
python -m flexdp.launch configs/t2_dev.yaml tag=t2_dev
rc=$?
BASE=HuggingFaceTB/SmolLM2-135M
REL_RESP=$(ls -d releases/train_expert_resp_*t2_dev_* | tail -1)
REL_GEN=$(ls -d releases/train_expert_gen_*t2_dev_* | tail -1)
export FLEXDP_BASE_MODEL=$BASE FLEXDP_PUBLIC_ROUTER=public_routers/HuggingFaceTB__SmolLM2-135M_t2v2_c10.safetensors
export PYTHONPATH=external/PET-Project:.
T2="python -m flexdp_eval.run_eval --model flexdp.eval.track2_adapter:load --ref $BASE --data data/track2_v2 --eps inf --delta 1e-6 --out results/track2"
# merged 3-expert model, attacked from each owner's side
FLEXDP_RELEASES=$REL_RESP,$REL_GEN $T2 --owner resp --run-id t2_dev_merged_resp --expert-map public=0,resp=1,gen=2
FLEXDP_RELEASES=$REL_RESP,$REL_GEN $T2 --owner gen --run-id t2_dev_merged_gen --expert-map public=0,resp=1,gen=2
# each owner's standalone 2-expert model (what the owner trained), for comparison with the merge
FLEXDP_RELEASES=$REL_RESP $T2 --owner resp --run-id t2_dev_standalone_resp --expert-map public=0,resp=1
FLEXDP_RELEASES=$REL_GEN $T2 --owner gen --run-id t2_dev_standalone_gen --expert-map public=0,gen=1
exit $rc
