set -x
python -m pytest tests/ -q -rs 2>&1 | tail -20
SCALES=1,3,10,30,100 python -u scripts/init_sweep.py --owners math,code --seq_len 512 --n_init 256 --n_eval 64 2>&1 | grep -v Load | tee results/init_sweep_dev.log
python scripts/throughput.py --model HuggingFaceTB/SmolLM2-135M --seq_len 512 --batches 16,32,64 --modes nondp,dp
python scripts/throughput.py --model allenai/OLMo-2-0425-1B --seq_len 1024 --batches 4,8,16 --modes nondp,dp
SCALES=1,10,100 python -u scripts/init_sweep.py --base allenai/OLMo-2-0425-1B --owners math,code --seq_len 1024 --n_init 128 --n_eval 32 2>&1 | grep -v Load | tee results/init_sweep_1b.log
