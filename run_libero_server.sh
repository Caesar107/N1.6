#!/usr/bin/env bash
set -e

cd /home/ssd/zml/16/Isaac-GR00T

# 激活 conda 环境
source ~/miniconda3/etc/profile.d/conda.sh
conda activate gr00t_n16

python gr00t/eval/run_gr00t_server.py \
  --model-path /home/ssd/zml/16/Isaac-GR00T/output_libero_spatial/checkpoint-16000 \
  --embodiment-tag LIBERO_PANDA \
  --use-sim-policy-wrapper \
  --host 127.0.0.1 \
  --port 6666