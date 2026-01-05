set -x -e

export NUM_GPUS=2

# 添加gr00t_n16环境的lib路径 + PyTorch的lib路径，让torchcodec能找到所有依赖
export LD_LIBRARY_PATH=/home/ssd/miniconda3/envs/gr00t_n16/lib:/home/ssd/miniconda3/envs/gr00t_n16/lib/python3.10/site-packages/torch/lib:$LD_LIBRARY_PATH

torchrun --nproc_per_node=$NUM_GPUS --master_port=29500 \
    gr00t/experiment/launch_finetune.py \
    --base_model_path nvidia/GR00T-N1.6-3B \
    --dataset_path /home/ssd/zml/16/Isaac-GR00T/data_spatial_converted \
    --embodiment_tag LIBERO_PANDA \
    --num_gpus $NUM_GPUS \
    --output_dir /home/ssd/zml/16/Isaac-GR00T/output_libero_spatial \
    --save_steps 1000 \
    --save_total_limit 5 \
    --max_steps 20000 \
    --warmup_ratio 0.05 \
    --weight_decay 1e-5 \
    --learning_rate 1e-4 \
    --use_wandb \
    --global_batch_size 256 \
    --color_jitter_params brightness 0.3 contrast 0.4 saturation 0.5 hue 0.08 \
    --dataloader_num_workers 4
