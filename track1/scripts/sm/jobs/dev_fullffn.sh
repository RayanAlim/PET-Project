set -x
C=configs/gate1_dev.yaml
M="train.batch_size=16 train.grad_accum=2 eval.batch_size=16 train.eval_batch_size=16"
python -m flexdp.launch $C $M tag=dev_fullffn lora.full_ffn=true train.lr=5.0e-5
