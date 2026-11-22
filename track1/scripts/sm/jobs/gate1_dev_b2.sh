# dev-b ablations on a 24GB card (physical batch 16 x accum 2 = logical 32)
set -x
C=configs/gate1_dev.yaml
M="train.batch_size=16 train.grad_accum=2 eval.batch_size=16 train.eval_batch_size=16"
python -m flexdp.launch $C $M tag=dev_frozenrouter train_router=false
python -m flexdp.launch $C $M tag=dev_top1train gating.top_k_train=1
python -m flexdp.launch $C $M tag=dev_r8 lora.rank=8 lora.alpha=16
python -m flexdp.launch $C $M tag=dev_fullffn lora.full_ffn=true train.lr=5.0e-5
