# A10G-friendly (24GB): physical batch 16, same logical batch 32 as Gate-1 dev.
set -x
C=configs/gate1_dev.yaml
M="train.batch_size=16 train.grad_accum=2 eval.batch_size=16 train.eval_batch_size=16"
# (b) expert-creep fixes: FIXED negative bias (not trainable) -- learned bias pins at 0 (see NOTES)
python -m flexdp.launch $C $M tag=dev_fixed_m2 gating.bias_mode=fixed gating.bias_init=-2.0
python -m flexdp.launch $C $M tag=dev_fixed_mid gating.bias_mode=fixed gating.bias_init=midpoint
# (c) DP on dev (a priori hyperparams; see configs/dp_dev.yaml)
D=configs/dp_dev.yaml
python -m flexdp.launch $D tag=dev_dp_R2_e8 dp.physical_batch=16 eval.batch_size=16 train.eval_batch_size=16
python -m flexdp.launch $D tag=dev_dp_R1_e8 recipe=R1 owners=[math] dp.physical_batch=16 eval.batch_size=16 train.eval_batch_size=16
python -m flexdp.launch $D tag=dev_dp_R3ref_e8 recipe=R3 owners=[math] router_init.method=dp_ref dp.physical_batch=16 eval.batch_size=16 train.eval_batch_size=16
python -m flexdp.launch $D tag=dev_dp_R2_e1 dp.target_eps=1.0 dp.physical_batch=16 eval.batch_size=16 train.eval_batch_size=16
