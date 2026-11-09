# Expert-creep follow-up: router lr relative to init scale (c=100 kept public routing at 0.64 vs 0.06 at c=10).
set -x
C=configs/gate1_dev.yaml
M="train.batch_size=16 train.grad_accum=2 eval.batch_size=16 train.eval_batch_size=16"
python -m flexdp.launch $C $M tag=dev_c10_rlr1e-4 train.router_lr=1.0e-4
python -m flexdp.launch $C $M tag=dev_c100_rlr1e-4 train.router_lr=1.0e-4 router_init.scale=100.0 router_init.public_router=public_routers/HuggingFaceTB__SmolLM2-135M_c100.safetensors
