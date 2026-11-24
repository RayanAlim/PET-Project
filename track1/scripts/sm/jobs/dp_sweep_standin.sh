# DP training-regime sweep at eps = 8 on the stand-in math domain (surrogate), dev model. One knob per run, most
# informative first, so a run cut by the time cap costs the least. Each run: DP expert, public bias calibration
# (records public ppl with the trained and the calibrated bias), standalone eval on public / math / code.
set -x
PUB=public_routers/HuggingFaceTB__SmolLM2-135M_c10_suite2.safetensors
test -f $PUB || { echo "missing $PUB: ship the existing router, do not rebuild"; exit 2; }
sha256sum $PUB
D=configs/dp_dev_sweep.yaml
rc=0
# 0) smoke of the config (tiny)
python -m flexdp.launch $D tag=gpusmoke wandb=false data.max_train_docs=1200 train.epochs=1 dp.logical_batch=64 eval.n_docs=16 \
  release.calibrate_bias.n_cal=32 release.calibrate_bias.n_val=16 || exit 3
rm -rf releases/*gpusmoke* results/runs/*gpusmoke*
grep -v gpusmoke results/results.csv > /tmp/r.csv && cp /tmp/r.csv results/results.csv
run() { T=$1; shift; python -m flexdp.launch $D tag=dp_sweep_$T "$@" || rc=$?; }
run base                                             # the failing regime, on the surrogate
run b1024 dp.logical_batch=1024                      # 4x larger batches, 4x fewer steps, same data passes
run lr3e-4 train.lr=3.0e-4 train.router_lr=3.0e-4    # smaller steps
run ep3 train.epochs=3                               # fewer steps (and less noise per step)
run r8 lora.rank=8 lora.alpha=16                     # fewer noisy directions
run wd1 train.weight_decay=1.0                       # pull the LoRA factors back towards zero
exit $rc
