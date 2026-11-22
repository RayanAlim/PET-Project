set -x
python -m pytest tests/test_per_sample_grads.py -q -k bf16 2>&1 | grep -E "passed|failed"
python -m flexdp.launch configs/gate1_1b.yaml tag=olmo1b_fixed_m2 gating.bias_mode=fixed gating.bias_init=-2.0
