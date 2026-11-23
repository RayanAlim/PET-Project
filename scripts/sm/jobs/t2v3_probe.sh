# Probe of Track 2's data v3 (three owners: resp, cardio, gen), dev model, eps = inf, recipe v2, ONE epoch per owner.
# Purpose: measure cost, utility, routing and leakage of the three-owner / four-expert setting before choosing the
# v3 training regime. Not a result for the grid.
#  0) fail-fast GPU smoke: tiny three-owner run, four-expert merge, merge-time calibration, one harness run
#  1) three experts (bias calibrated on public data per release), four-expert merge + quick eval
#  2) the same merge with ONE calibration quantile for all owners (merge-time, public data only)
#  3) Track 2's harness (the N-owner version, external/PET-Project-v3) on each standalone expert and on both merges
set -x
PUB=public_routers/HuggingFaceTB__SmolLM2-135M_t2v2_c10.safetensors   # v3's public data is byte-identical to v2's
test -f $PUB || { echo "missing $PUB: ship the existing router, do not rebuild"; exit 2; }
test -f external/PET-Project-v3/flexdp_eval/run_eval.py || { echo "missing the v3 harness"; exit 2; }
test -f data/track2_v3/cardio/train.jsonl || { echo "missing data/track2_v3"; exit 2; }
sha256sum $PUB; cat external/PET-Project-v3/COMMIT
BASE=HuggingFaceTB/SmolLM2-135M
export FLEXDP_BASE_MODEL=$BASE FLEXDP_PUBLIC_ROUTER=$PUB
export PYTHONPATH=external/PET-Project-v3:.
C=configs/t2v3_dev.yaml
TAG=t2v3_probe_ep1
MAP=public=0,resp=1,cardio=2,gen=3
T2="python -m flexdp_eval.run_eval --model flexdp.eval.track2_adapter:load --ref $BASE --data data/track2_v3 --eps inf --delta 1e-5 --out results/track2"
rc=0
rel() { ls -d releases/train_expert_$1_R0_$2_* | grep -v -e '-rt_' -e '-mc_' | tail -1; }

# 0) smoke
SM="wandb=false data.max_train_docs=1200 eval.n_docs=16 release.calibrate_bias.n_cal=32 release.calibrate_bias.n_val=16"
python -m flexdp.launch $C kind=gate1 tag=gpusmoke $SM || exit 3
S1=$(rel resp gpusmoke); S2=$(rel cardio gpusmoke); S3=$(rel gen gpusmoke)
python -m flexdp.launch $C kind=merge_calibrate "releases=[$S1,$S2,$S3]" tag=gpusmoke $SM || exit 3
FLEXDP_RELEASES=$S1,$S2,$S3 $T2 --owner cardio --run-id gpusmoke_merged_cardio --expert-map $MAP || exit 3
rm -rf releases/*gpusmoke* results/runs/*gpusmoke* results/track2/gpusmoke*
for F in results/results.csv results/track2/results.csv; do
  test -f $F && { grep -v gpusmoke $F > /tmp/r.csv; cp /tmp/r.csv $F; }
done

# 1) three experts, four-expert merge
python -m flexdp.launch $C kind=gate1 tag=$TAG || rc=$?
R=$(rel resp $TAG); K=$(rel cardio $TAG); G=$(rel gen $TAG)

# 2) one calibration quantile for all owners
python -m flexdp.launch $C kind=merge_calibrate "releases=[$R,$K,$G]" tag=$TAG || rc=$?

# 3) Track 2's harness: standalone, merged as released, merged with the common quantile
FLEXDP_RELEASES=$R $T2 --owner resp --run-id ${TAG}_standalone_resp --expert-map public=0,resp=1 || rc=$?
FLEXDP_RELEASES=$K $T2 --owner cardio --run-id ${TAG}_standalone_cardio --expert-map public=0,cardio=1 || rc=$?
FLEXDP_RELEASES=$G $T2 --owner gen --run-id ${TAG}_standalone_gen --expert-map public=0,gen=1 || rc=$?
for O in resp cardio gen; do
  FLEXDP_RELEASES=$R,$K,$G $T2 --owner $O --run-id ${TAG}_merged_$O --expert-map $MAP || rc=$?
done
for O in resp cardio gen; do
  FLEXDP_RELEASES=$R-mc_$TAG,$K-mc_$TAG,$G-mc_$TAG $T2 --owner $O --run-id ${TAG}_mc_merged_$O --expert-map $MAP || rc=$?
done
exit $rc
