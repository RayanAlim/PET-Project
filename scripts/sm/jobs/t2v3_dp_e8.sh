# Three DP experts on Track 2 data v3 (resp, cardio, gen), dev model, recipe v3, one target eps (EPS, default 8):
#  0) fail-fast smoke  1) DP router init + DP-SGD expert per owner  2) four-expert merge + quick eval
#  3) the same merge with one calibration quantile for the three owners.  Utility and routing only: no harness here.
set -x
EPS=${EPS:-8}
PUB=public_routers/HuggingFaceTB__SmolLM2-135M_t2v2_c10.safetensors   # v3's public data is byte-identical to v2's
test -f $PUB || { echo "missing $PUB: ship the existing router, do not rebuild"; exit 2; }
test -f data/track2_v3/cardio/train.jsonl || { echo "missing data/track2_v3"; exit 2; }
sha256sum $PUB
export FLEXDP_BASE_MODEL=HuggingFaceTB/SmolLM2-135M FLEXDP_PUBLIC_ROUTER=$PUB
C=configs/t2v3_dp_dev.yaml
TAG=t2v3_dp_e$EPS
rc=0
rel() { ls -d releases/train_expert_$1_R3_$2_* | grep -v -e '-rt_' -e '-mc_' | tail -1; }
python -m pytest tests/test_budget.py tests/test_splits.py tests/test_calibrate.py -q 2>&1 | tail -2

SM="wandb=false data.max_train_docs=1200 train.epochs=1 dp.logical_batch=64 eval.n_docs=16 release.calibrate_bias.n_cal=32 release.calibrate_bias.n_val=16"
for O in resp cardio gen; do
  python -m flexdp.launch $C kind=train_expert owner=$O data.train=jsonl:data/track2_v3/$O dp.target_eps=$EPS.0 tag=gpusmoke $SM || exit 3
done
S1=$(rel resp gpusmoke); S2=$(rel cardio gpusmoke); S3=$(rel gen gpusmoke)
python -m flexdp.launch $C kind=gate1 "reuse_releases=[$S1,$S2,$S3]" tag=gpusmoke $SM || exit 3
python -m flexdp.launch $C kind=merge_calibrate "releases=[$S1,$S2,$S3]" tag=gpusmoke $SM || exit 3
rm -rf releases/*gpusmoke* results/runs/*gpusmoke*
grep -v gpusmoke results/results.csv > /tmp/r.csv && cp /tmp/r.csv results/results.csv

for O in resp cardio gen; do
  python -m flexdp.launch $C kind=train_expert owner=$O data.train=jsonl:data/track2_v3/$O dp.target_eps=$EPS.0 tag=$TAG || rc=$?
done
R=$(rel resp $TAG); K=$(rel cardio $TAG); G=$(rel gen $TAG)
python -m flexdp.launch $C kind=gate1 "reuse_releases=[$R,$K,$G]" tag=$TAG || rc=$?
python -m flexdp.launch $C kind=merge_calibrate "releases=[$R,$K,$G]" tag=$TAG || rc=$?
exit $rc
