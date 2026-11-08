# DP smoke + small epsilon sweep on dev (R2: DP LoRA + DP router, non-private init) and R1 (non-private router).
set -x
C=configs/dp_dev.yaml
python -m flexdp.launch $C tag=dev_dp_R2_e8
python -m flexdp.launch $C tag=dev_dp_R1_e8 recipe=R1
python -m flexdp.launch $C tag=dev_dp_R2_e1 dp.target_eps=1.0
