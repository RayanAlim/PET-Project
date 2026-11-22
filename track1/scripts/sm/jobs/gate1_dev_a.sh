# Gate 1 on dev: baseline + bias/scale ablations. Each line = public router (if missing) + 2 experts + eval.
set -x
C=configs/gate1_dev.yaml
python -m flexdp.launch $C tag=dev_c10_b0
python -m flexdp.launch $C tag=dev_c10_mid gating.bias_init=midpoint
python -m flexdp.launch $C tag=dev_c100_b0 router_init.scale=100.0 router_init.public_router=public_routers/HuggingFaceTB__SmolLM2-135M_c100.safetensors
python -m flexdp.launch $C tag=dev_c1_b0 router_init.scale=1.0 router_init.public_router=public_routers/HuggingFaceTB__SmolLM2-135M_c1.safetensors
