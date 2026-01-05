#!/usr/bin/env python3
"""使用训练数据测试模型能否完成任务"""

import sys
from pathlib import Path
import numpy as np
from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
from gr00t.data.dataset.sharded_single_step_dataset import extract_step_data
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS
from gr00t.policy.gr00t_policy import Gr00tPolicy
from gr00t.policy.server_client import PolicyClient

# 配置
dataset_path = "/home/ssd/zml/16/Isaac-GR00T/data_spatial_converted"
model_path = "/home/ssd/zml/16/Isaac-GR00T/output_libero_spatial/checkpoint-20000"
embodiment_tag = EmbodimentTag.LIBERO_PANDA
use_server = True  # 使用服务器模式

print("=" * 80)
print("使用训练数据测试模型")
print("=" * 80)

# 加载modality配置
modality_configs = MODALITY_CONFIGS[embodiment_tag.value]

# 创建policy
if use_server:
    policy = PolicyClient(host='127.0.0.1', port=6666)
    print("使用策略服务器")
else:
    policy = Gr00tPolicy(
        model_path=model_path,
        embodiment_tag=embodiment_tag,
        device=0,
        strict=True,
    )
    print("直接加载模型")

# 加载数据集
episode_loader = LeRobotEpisodeLoader(
    dataset_path=dataset_path,
    modality_configs=modality_configs,
    video_backend="torchcodec",
)

# 测试多个episode
n_episodes_to_test = 5
success_count = 0
total_actions = 0
action_errors = []

for ep_idx in range(min(n_episodes_to_test, len(episode_loader))):
    episode_data = episode_loader[ep_idx]
    episode_length = len(episode_data)
    
    print(f"\nEpisode {ep_idx}:")
    print(f"  Length: {episode_length} steps")
    task_desc = episode_data['language.annotation.human.action.task_description'].iloc[0]
    print(f"  Task: {task_desc}")
    
    # 从数据集中获取ground truth actions
    gt_actions = []
    for step_idx in range(episode_length):
        action_dict = {}
        for key in ['x', 'y', 'z', 'roll', 'pitch', 'yaw', 'gripper']:
            action_dict[f'action.{key}'] = np.array(episode_data[f'action.{key}'].iloc[step_idx])
        gt_actions.append(action_dict)
    
    # 使用模型预测动作
    pred_actions = []
    episode_success = True
    
    for step_idx in range(min(episode_length, 50)):  # 限制测试步数
        # 构造观察
        step_data = extract_step_data(
            episode_data,
            step_index=step_idx,
            modality_configs=modality_configs,
            embodiment_tag=embodiment_tag,
            allow_padding=False,
        )
        
        # 构造模型期望的观察格式（服务器使用Gr00tSimPolicyWrapper，期望flat格式）
        # 需要转换为flat格式: video.image, state.x, etc.
        obs = {}
        
        # Video: 需要转换为 (B, T, H, W, C) 格式
        for k in step_data.images.keys():
            img_list = step_data.images[k]
            if isinstance(img_list, list):
                # Stack temporal dimension: (T, H, W, C)
                img_array = np.stack(img_list, axis=0)
            else:
                img_array = np.array(img_list)
            # Add batch dimension: (1, T, H, W, C)
            obs[f"video.{k}"] = img_array[None]
        
        # State: 需要转换为 (B, T, D) 格式
        for k in step_data.states.keys():
            state_array = step_data.states[k]
            if isinstance(state_array, np.ndarray):
                # Add temporal and batch dimensions: (1, T, D)
                if state_array.ndim == 1:
                    state_array = state_array[None, :]
                obs[f"state.{k}"] = state_array[None]
        
        # Language: tuple format
        lang_key = modality_configs["language"].modality_keys[0]
        obs[lang_key] = (step_data.text,)
        
        try:
            # 获取模型预测的动作
            pred_action, info = policy.get_action(obs)
            
            # 获取ground truth动作
            gt_action = gt_actions[step_idx]
            
            # 计算动作误差
            errors = {}
            for key in ['x', 'y', 'z', 'roll', 'pitch', 'yaw', 'gripper']:
                pred = pred_action[f'action.{key}']
                gt = gt_action[f'action.{key}']
                
                # 处理形状差异
                if isinstance(pred, np.ndarray) and isinstance(gt, np.ndarray):
                    if pred.ndim > 1:
                        pred = pred[0, 0] if pred.shape[0] > 0 else pred.flatten()[0]
                    if gt.ndim > 0:
                        gt = gt[0] if gt.shape[0] > 0 else gt
                    
                    error = np.abs(pred - gt)
                    errors[key] = float(error)
            
            action_errors.append(errors)
            total_actions += 1
            
            # 检查动作误差是否过大
            max_error = max(errors.values())
            if max_error > 1.0:  # 如果动作误差过大，认为可能有问题
                print(f"  Step {step_idx}: 动作误差过大 {max_error:.4f}")
                episode_success = False
                
        except Exception as e:
            print(f"  Step {step_idx}: 错误 - {e}")
            episode_success = False
            import traceback
            traceback.print_exc()
    
    if episode_success:
        success_count += 1
        print(f"  ✓ Episode {ep_idx} 通过")
    else:
        print(f"  ✗ Episode {ep_idx} 失败")

# 计算平均动作误差
if action_errors:
    avg_errors = {}
    for key in ['x', 'y', 'z', 'roll', 'pitch', 'yaw', 'gripper']:
        avg_errors[key] = np.mean([e[key] for e in action_errors])
    
    print("\n" + "=" * 80)
    print("平均动作误差:")
    for key, error in avg_errors.items():
        print(f"  {key}: {error:.6f}")
    print(f"\n测试的episodes: {n_episodes_to_test}")
    print(f"成功的episodes: {success_count}")
    print(f"成功率: {success_count / n_episodes_to_test:.2%}")
    print("=" * 80)

