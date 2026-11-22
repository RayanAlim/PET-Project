set -x
python -m pytest tests/test_per_sample_grads.py -q -s -k bf16 2>&1 | grep -E "BF16DIAG|passed|failed|Error"
