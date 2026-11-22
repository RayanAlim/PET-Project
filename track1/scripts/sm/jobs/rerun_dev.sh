# Reruns after the 2026-11-09 infrastructure interruption. Uses the SAME public router each saved release was trained with.
set -x
D=configs/dp_dev.yaml
DOMS='eval.domains={public: standin:public, math: standin:math, code: standin:code}'
M="dp.physical_batch=16 eval.batch_size=16 train.eval_batch_size=16"
# 1) R2 eps=1: train the code expert against the suite2 public router, then evaluate math(saved)+code
PUB1=public_routers/HuggingFaceTB__SmolLM2-135M_c10_suite2.safetensors
python -m flexdp.launch $D $M kind=train_expert owner=code data.train=standin:code dp.target_eps=1.0 tag=dev_dp_R2_e1 \
  router_init.public_router=$PUB1 run_id=train_expert_code_R2_dev_dp_R2_e1_rerun
python -m flexdp.launch $D $M kind=eval tag=dev_dp_R2_e1 router_init.public_router=$PUB1 "$DOMS" run_id=gate1_eval_dev_dp_R2_e1_rerun \
  'releases=[releases/train_expert_math_R2_dev_dp_R2_e1_20261109-023743, releases/train_expert_code_R2_dev_dp_R2_e1_rerun]'
# 2) DP sensitivity ep4: eval only (expert finished before the interruption)
PUB2=public_routers/HuggingFaceTB__SmolLM2-135M_c10_dpsens.safetensors
python -m flexdp.launch $D $M kind=eval tag=dev_dp_sens_ep4 router_init.public_router=$PUB2 "$DOMS" run_id=gate1_eval_dev_dp_sens_ep4_rerun \
  'releases=[releases/train_expert_math_R2_dev_dp_sens_ep4_20261109-022349]'
# 3) DP sensitivity: larger logical batch (never ran)
python -m flexdp.launch $D $M tag=dev_dp_sens_b1024 owners=[math] dp.logical_batch=1024 train.epochs=4 \
  router_init.public_router=$PUB2 hyperparam_source=exploratory_standin_sensitivity
