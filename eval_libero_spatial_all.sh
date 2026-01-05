#!/usr/bin/env bash
set -u  # 只检查未定义变量

cd /home/ssd/zml/16/Isaac-GR00T

# 激活 conda 环境
source ~/miniconda3/etc/profile.d/conda.sh
conda activate gr00t_n16

# 检查服务器是否运行
POLICY_HOST="127.0.0.1"
POLICY_PORT="6666"
echo "检查策略服务器是否在运行 ($POLICY_HOST:$POLICY_PORT)..."
if ! python -c "import socket; s = socket.socket(); s.settimeout(1); result = s.connect_ex(('$POLICY_HOST', $POLICY_PORT)); s.close(); exit(0 if result == 0 else 1)" 2>/dev/null; then
    echo "错误: 策略服务器未运行！"
    echo "请先运行: bash /home/ssd/zml/16/Isaac-GR00T/run_libero_server.sh"
    exit 1
fi
echo "✓ 策略服务器正在运行"

NUM_RUNS=5   # 总共独立实验次数

SPATIAL_ENVS=(
  "libero_sim/pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate"
  "libero_sim/pick_up_the_black_bowl_next_to_the_ramekin_and_place_it_on_the_plate"
  "libero_sim/pick_up_the_black_bowl_from_table_center_and_place_it_on_the_plate"
  "libero_sim/pick_up_the_black_bowl_on_the_cookie_box_and_place_it_on_the_plate"
  "libero_sim/pick_up_the_black_bowl_in_the_top_drawer_of_the_wooden_cabinet_and_place_it_on_the_plate"
  "libero_sim/pick_up_the_black_bowl_on_the_ramekin_and_place_it_on_the_plate"
  "libero_sim/pick_up_the_black_bowl_next_to_the_cookie_box_and_place_it_on_the_plate"
  "libero_sim/pick_up_the_black_bowl_on_the_stove_and_place_it_on_the_plate"
  "libero_sim/pick_up_the_black_bowl_next_to_the_plate_and_place_it_on_the_plate"
  "libero_sim/pick_up_the_black_bowl_on_the_wooden_cabinet_and_place_it_on_the_plate"
)

# 存储每个任务在 NUM_RUNS 次独立实验中的成功率和任务名
declare -a task_names=()
declare -a task_success_sums=()   # 每个任务所有实验成功率之和（方便之后求均值）

# 进行 NUM_RUNS 次独立实验
for run_idx in $(seq 1 "$NUM_RUNS"); do
  echo ""
  echo "=============================="
  echo " 开始第 ${run_idx}/${NUM_RUNS} 次整体评测（每任务 10 episodes）"
  echo "=============================="

  task_idx=0

  for ENV in "${SPATIAL_ENVS[@]}"; do
    # 提取任务名称（最后一部分）
    task_name=$(basename "$ENV")

    # 第一次实验时初始化任务名和成功率累加
    if [ "$run_idx" -eq 1 ]; then
      task_names+=("$task_name")
      task_success_sums+=("0.0")
    fi

    echo ""
    echo "====== [Run $run_idx/$NUM_RUNS] 评测任务: $ENV （10 episodes） ======"

    # 运行评测并捕获输出（LIBERO 环境默认已使用 OffScreenRenderEnv，无需 --headless）
    output=$(python gr00t/eval/rollout_policy.py \
      --n_episodes 10 \
      --policy_client_host 127.0.0.1 \
      --policy_client_port 6666 \
      --max_episode_steps=720 \
      --env_name "$ENV" \
      --n_action_steps 8 \
      --n_envs 1 2>&1) || true

    # 显示输出
    echo "$output"

    # 从输出中提取成功率（格式：成功率: X.XXXX (XX.XX%)）
    success_rate=$(echo "$output" | grep "成功率:" | sed -n 's/.*成功率: \([0-9.]*\) .*/\1/p' | head -1)

    if [ -z "$success_rate" ]; then
      echo "警告: 无法提取任务 $task_name 的成功率，本次记为 0.0"
      success_rate="0.0"
    fi

    # 累加到对应任务的总成功率
    old_sum="${task_success_sums[$task_idx]}"
    new_sum=$(echo "$old_sum + $success_rate" | bc -l)
    task_success_sums[$task_idx]="$new_sum"

    task_idx=$((task_idx + 1))
  done
done

# 计算并输出 5 次独立实验的平均成功率
echo ""
echo "========================================="
echo "        5 次独立实验平均成功率汇总"
echo "========================================="
total_success=0
total_tasks=${#task_names[@]}

for i in "${!task_names[@]}"; do
  task_name="${task_names[$i]}"
  sum_rate="${task_success_sums[$i]}"
  avg_rate=$(echo "scale=6; $sum_rate / $NUM_RUNS" | bc -l)
  percentage=$(echo "$avg_rate * 100" | bc -l)
  printf "%-60s: %6.2f%% (平均 %.4f)\n" "$task_name" "$percentage" "$avg_rate"
  total_success=$(echo "$total_success + $avg_rate" | bc -l)
done

overall_success_rate=$(echo "scale=4; $total_success / $total_tasks" | bc -l)
overall_percentage=$(echo "$overall_success_rate * 100" | bc -l)

echo "========================================="
printf "总任务数: %d\n" "$total_tasks"
printf "每个任务独立实验次数: %d（每次 10 episodes）\n" "$NUM_RUNS"
printf "总体平均成功率: %.2f%% (%.4f)\n" "$overall_percentage" "$overall_success_rate"
echo "========================================="