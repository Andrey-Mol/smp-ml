set -x
python3 train.py --top 4 --lr 3e-5 --epochs 3 --name top4_lr3e-5
python3 train.py --top 2 --lr 3e-5 --epochs 3 --name top2_lr3e-5
python3 train.py --top 4 --lr 1e-4 --epochs 3 --name top4_lr1e-4
python3 train.py --top 4 --lr 3e-5 --epochs 3 --lam 0 --name top4_lr3e-5_nolam
