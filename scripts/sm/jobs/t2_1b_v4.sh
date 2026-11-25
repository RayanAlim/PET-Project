# 1B model (OLMo-2-0425-1B) on Track 2 data v2, utility and routing only (no harness in this job):
#  0) fail-fast smoke of both configs (also builds the 1B public router on Track 2's public data, once)
#  1) eps = inf with recipe v3's splits (configs/t2_1b_v3_inf.yaml): two experts, merge + quick eval, one-quantile merge
#  2) recipe v4 at eps = EPS (configs/t2_dp_1b_v4.yaml): DP init, whitened frozen router, DP-SGD; merge + quick eval, one-quantile merge
# Needs a 48 GB card (DP physical batch 16 x 256 tokens).
set -x
EPS=${EPS:-8}
NP=configs/t2_1b_v3_inf.yaml
DP=configs/t2_dp_1b_v4.yaml
rc=0
rel() { ls -d releases/train_expert_$1_R3_$2_* | grep -v -e '-rt_' -e '-mc_' | tail -1; }
python -m pytest tests/test_whiten.py tests/test_budget.py tests/test_splits.py tests/test_calibrate.py -q 2>&1 | tail -2

SM="wandb=false data.max_train_docs=1200 train.epochs=1 eval.n_docs=16 release.calibrate_bias.n_cal=32 release.calibrate_bias.n_val=16"
python -m flexdp.launch $NP kind=gate1 tag=gpusmoke $SM || exit 3
python -m flexdp.launch $DP kind=gate1 tag=gpusmokedp dp.target_eps=$EPS.0 dp.logical_batch=64 $SM || exit 3
python -m flexdp.launch $DP kind=merge_calibrate "releases=[$(rel resp gpusmokedp),$(rel gen gpusmokedp)]" tag=gpusmokedp $SM || exit 3
rm -rf releases/*gpusmoke* results/runs/*gpusmoke*
grep -v gpusmoke results/results.csv > /tmp/r.csv && cp /tmp/r.csv results/results.csv

T=t2_1b_v3_inf
python -m flexdp.launch $NP kind=gate1 tag=$T || rc=$?
python -m flexdp.launch $NP kind=merge_calibrate "releases=[$(rel resp $T),$(rel gen $T)]" tag=$T || rc=$?

T=t2_1b_dp_v4_e$EPS
python -m flexdp.launch $DP kind=gate1 tag=$T dp.target_eps=$EPS.0 || rc=$?
python -m flexdp.launch $DP kind=merge_calibrate "releases=[$(rel resp $T),$(rel gen $T)]" tag=$T || rc=$?
exit $rc
