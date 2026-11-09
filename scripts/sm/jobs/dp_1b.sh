set -x
python -m pytest tests/test_per_sample_grads.py -q -k bf16 2>&1 | grep -E "passed|failed"
python -m flexdp.launch configs/dp_1b.yaml tag=olmo1b_dp_R2_e8
