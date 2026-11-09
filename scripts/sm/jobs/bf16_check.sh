set -x
python -m pytest tests/test_per_sample_grads.py -q -s -rA -k bf16 2>&1 | grep -v -i "userwarning\|backward hook\|loss.backward" | tail -40
