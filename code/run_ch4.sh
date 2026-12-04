#!/bin/bash
# Run the Appendix E experiments in three queues, one GPU each.
# Train the denoisers first:  python train_ch4.py --part i --nparts 3  (one per GPU).
# Usage: GPUS="0 1 2" bash run_ch4.sh   (PY defaults to python; logs go to ../logs)
set -e
cd "$(dirname "$0")"
PY=${PY:-python}
L=../logs; mkdir -p "$L"
read -r G0 G1 G2 <<< "${GPUS:-0 1 2}"
CUDA_VISIBLE_DEVICES=$G0 nohup $PY exp_ch4.py m2 m3 > $L/ch4_a.log 2>&1 &
CUDA_VISIBLE_DEVICES=$G1 nohup $PY exp_ch4.py m1 a2 a3 t1 t1b > $L/ch4_b.log 2>&1 &
CUDA_VISIBLE_DEVICES=$G2 nohup $PY exp_ch4.py m5 t2 t3 t4 a1 a4 m4 > $L/ch4_c.log 2>&1 &
wait
