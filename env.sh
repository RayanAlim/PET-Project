# source this (bash): keeps all caches inside the project dir and loads local settings from .secrets/ (gitignored)
_FLEXDP_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export HF_HOME="$_FLEXDP_ROOT/.hf_cache"
export WANDB_PROJECT=flexolmo-dp-track1
export WANDB_DIR="$_FLEXDP_ROOT"
set -a
[ -f "$_FLEXDP_ROOT/.secrets/wandb.env" ] && . "$_FLEXDP_ROOT/.secrets/wandb.env"   # WANDB_API_KEY
[ -f "$_FLEXDP_ROOT/.secrets/aws.env" ] && . "$_FLEXDP_ROOT/.secrets/aws.env"       # FLEXDP_AWS_*, FLEXDP_S3_BUCKET, FLEXDP_SM_ROLE (scripts/sm/awscfg.py)
set +a
source "$_FLEXDP_ROOT/.venv/bin/activate"
