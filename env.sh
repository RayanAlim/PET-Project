# source this: keeps all caches inside the project dir (shared machine)
export HF_HOME=/home/kai/csc2229/.hf_cache
export WANDB_PROJECT=flexolmo-dp-track1
export WANDB_DIR=/home/kai/csc2229
set -a; [ -f /home/kai/csc2229/.secrets/wandb.env ] && . /home/kai/csc2229/.secrets/wandb.env; set +a
source /home/kai/csc2229/.venv/bin/activate
