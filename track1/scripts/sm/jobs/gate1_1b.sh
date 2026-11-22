set -x
C=configs/gate1_1b.yaml
python -m flexdp.launch $C tag=olmo1b_c10_b0
python -m flexdp.launch $C tag=olmo1b_c10_mid gating.bias_init=midpoint
