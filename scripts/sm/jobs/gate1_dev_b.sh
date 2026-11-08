# Gate 1 on dev: top-k / router-training / rank / full-FFN parity ablations.
set -x
C=configs/gate1_dev.yaml
python -m flexdp.launch $C tag=dev_top1train gating.top_k_train=1
python -m flexdp.launch $C tag=dev_frozenrouter train_router=false
python -m flexdp.launch $C tag=dev_r8 lora.rank=8 lora.alpha=16
python -m flexdp.launch $C tag=dev_fullffn lora.full_ffn=true train.lr=5.0e-5
