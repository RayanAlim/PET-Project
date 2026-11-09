# DP sensitivity on STAND-IN data (exploratory; final-grid hyperparams must come from a public/surrogate domain).
set -x
D=configs/dp_dev.yaml
M="dp.physical_batch=16 eval.batch_size=16 train.eval_batch_size=16 owners=[math] hyperparam_source=exploratory_standin_sensitivity"
python -m flexdp.launch $D $M tag=dev_dp_sens_r8 lora.rank=8 lora.alpha=16
python -m flexdp.launch $D $M tag=dev_dp_sens_ep4 train.epochs=4
python -m flexdp.launch $D $M tag=dev_dp_sens_b1024 dp.logical_batch=1024 train.epochs=4
