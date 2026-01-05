#!/usr/bin/env python3
"""测试ReplayPolicy：使用训练数据测试模型能否完成任务"""

import sys
from pathlib import Path

import numpy as np
from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.policy.gr00t_policy import Gr00tPolicy
from gr00t.policy.replay_policy import ReplayPolicy
from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS

# 数据集路径
dataset_path = "/home/ssd/zml/16/Isaac-GR00T/data_spatial_converted"
model_path = "/home/ssd/zml/16/Isaac-GR00T/output_libero_spatial/checkpoint-20000"
embodiment_tag = EmbodimentTag.LIBERO_PANDA

print("=" * 80)
print("测试1: 使用ReplayPolicy（训练数据的动作）")
print("=" * 80)

# 加载modality配置
modality_configs = MODALITY_CONFIGS[embodiment_tag.value]
print(f"Modality configs: {modality_configs}")

# 创建ReplayPolicy
replay_policy = ReplayPolicy(
    dataset_path=dataset_path,
    modality_configs=modality_configs,
    execution_horizon=16,
    video_backend="torchcodec",
)

# 加载数据集
episode_loader = LeRobotEpisodeLoader(
    dataset_path=dataset_path,
    modality_configs=modality_configs,
    video_backend="torchcodec",
)

# 测试第一个episode
episode_index = 0
episode_data = episode_loader[episode_index]
episode_length = len(episode_data)

print(f"\nEpisode {episode_index}:")
print(f"  Length: {episode_length} steps")
print(f"  Task description: {episode_data['language.annotation.human.action.task_description'].iloc[0]}")

# 使用ReplayPolicy获取动作
replay_policy.episode_index = episode_index
replay_policy.episode_data = episode_data
replay_policy.episode_length = episode_length
replay_policy._preload_actions()

# 测试几个步骤
print("\n测试ReplayPolicy动作输出:")
for step in range(min(5, episode_length)):
    # 构造观察（从数据集）
    from gr00t.data.dataset.sharded_single_step_dataset import extract_step_data
    
    step_data = extract_step_data(
        episode_data,
        step_index=step,
        modality_configs=modality_configs,
        embodiment_tag=embodiment_tag,
        allow_padding=False,
    )
    
    obs = {
        "video": {k: np.stack(step_data.images[k])[None] for k in step_data.images},
        "state": {k: step_data.states[k][None] for k in step_data.states},
        "language": {modality_configs["language"].modality_keys[0]: [[step_data.text]]},
    }
    
    replay_policy.current_step = step
    action, info = replay_policy.get_action(obs)
    
    print(f"  Step {step}:")
    for key, value in action.items():
        if isinstance(value, np.ndarray):
            print(f"    {key}: shape={value.shape}, sample={value.flatten()[:3]}")
        else:
            print(f"    {key}: {value}")

print("\n" + "=" * 80)
print("测试2: 使用Gr00tPolicy（模型预测的动作）")
print("=" * 80)

# 创建Gr00tPolicy
gr00t_policy = Gr00tPolicy(
    model_path=model_path,
    embodiment_tag=embodiment_tag,
    device=0,
    strict=True,
)

# 测试几个步骤
print("\n测试Gr00tPolicy动作输出:")
for step in range(min(5, episode_length)):
    # 构造观察（从数据集）
    from gr00t.data.dataset.sharded_single_step_dataset import extract_step_data
    
    step_data = extract_step_data(
        episode_data,
        step_index=step,
        modality_configs=modality_configs,
        embodiment_tag=embodiment_tag,
        allow_padding=False,
    )
    
    obs = {
        "video": {k: np.stack(step_data.images[k])[None] for k in step_data.images},
        "state": {k: step_data.states[k][None] for k in step_data.states},
        "language": {modality_configs["language"].modality_keys[0]: [[step_data.text]]},
    }
    
    action, info = gr00t_policy.get_action(obs)
    
    print(f"  Step {step}:")
    for key, value in action.items():
        if isinstance(value, np.ndarray):
            print(f"    {key}: shape={value.shape}, sample={value.flatten()[:3]}")
        else:
            print(f"    {key}: {value}")

print("\n" + "=" * 80)
print("测试3: 比较ReplayPolicy和Gr00tPolicy的动作差异")
print("=" * 80)

# 比较动作
print("\n动作差异（MSE）:")
for step in range(min(5, episode_length)):
    from gr00t.data.dataset.sharded_single_step_dataset import extract_step_data
    
    step_data = extract_step_data(
        episode_data,
        step_index=step,
        modality_configs=modality_configs,
        embodiment_tag=embodiment_tag,
        allow_padding=False,
    )
    
    obs = {
        "video": {k: np.stack(step_data.images[k])[None] for k in step_data.images},
        "state": {k: step_data.states[k][None] for k in step_data.states},
        "language": {modality_configs["language"].modality_keys[0]: [[step_data.text]]},
    }
    
    replay_policy.current_step = step
    replay_action, _ = replay_policy.get_action(obs)
    gr00t_action, _ = gr00t_policy.get_action(obs)
    
    mse_values = {}
    for key in replay_action.keys():
        if isinstance(replay_action[key], np.ndarray) and isinstance(gr00t_action[key], np.ndarray):
            mse = np.mean((replay_action[key] - gr00t_action[key]) ** 2)
            mse_values[key] = mse
    
    print(f"  Step {step}:")
    for key, mse in mse_values.items():
        print(f"    {key}: MSE = {mse:.6f}")

print("\n测试完成！")

