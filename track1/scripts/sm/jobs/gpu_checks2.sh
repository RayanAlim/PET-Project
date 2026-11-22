set -x
python -m pytest tests/ -q -rs -k "bf16 or per_sample" 2>&1 | tail -8
python scripts/throughput.py --model allenai/OLMo-2-0425-1B --seq_len 1024 --batches 1,2,4 --modes nondp,dp
python scripts/throughput.py --model allenai/OLMo-2-0425-1B --seq_len 1024 --batches 4,8,16 --modes nondp --ckpt
python scripts/throughput.py --model allenai/OLMo-2-0425-1B --seq_len 512 --batches 2,4,8 --modes dp
python scripts/throughput.py --model HuggingFaceTB/SmolLM2-135M --seq_len 512 --batches 16,32,64 --modes nondp,dp
