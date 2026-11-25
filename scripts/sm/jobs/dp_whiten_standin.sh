# Router fix on the stand-in math domain (surrogate), dev model, configs/dp_dev_whiten.yaml: DP router init on a
# carved split, whitened with the public covariance, router frozen during DP-SGD. Compare with the base run of
# dp_sweep_standin.sh (trained router, eps 8: math 9.704, public 18.972, separation 0.54).
#   k2, k1, k4  the candidate at eps 8 with the public gap standardised to std kappa = 2, 1, 4
#   frozen      frozen router WITHOUT whitening at eps 8 (separates "all the clip norm goes to the LoRA" from the whitening)
#   k2_e1       the candidate at eps 1 (does the whitening survive a much noisier DP init?)
# Ordered by importance: results are synced continuously, so the first runs can be read before the job ends.
set -x
PUB=public_routers/HuggingFaceTB__SmolLM2-135M_c10_suite2.safetensors
test -f $PUB || { echo "missing $PUB: ship the existing router, do not rebuild"; exit 2; }
sha256sum $PUB
D=configs/dp_dev_whiten.yaml
rc=0
python -m pytest tests/test_whiten.py tests/test_budget.py tests/test_splits.py -q 2>&1 | tail -2
python -m flexdp.launch $D tag=gpusmoke wandb=false data.max_train_docs=1200 train.epochs=1 dp.logical_batch=64 eval.n_docs=16 \
  release.calibrate_bias.n_cal=32 release.calibrate_bias.n_val=16 || exit 3
rm -rf releases/*gpusmoke* results/runs/*gpusmoke*
grep -v gpusmoke results/results.csv > /tmp/r.csv && cp /tmp/r.csv results/results.csv
run() { T=$1; shift; python -m flexdp.launch $D tag=dp_whiten_$T "$@" || rc=$?; }
run k2                                              # kappa 2 (config default)
run k1 router_init.whiten.kappa=1.0
run frozen router_init.whiten=null                  # frozen plain DP init, calibrated bias
run k2_e1 dp.target_eps=1.0
run k4 router_init.whiten.kappa=4.0
exit $rc
