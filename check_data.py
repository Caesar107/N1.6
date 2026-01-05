#!/usr/bin/env python
"""
数据检查脚本 - 训练前检查数据是否符合要求
检查内容：
1. 数据集结构和完整性
2. 输入到VLM的内容（维度和前两个index的数值）
3. 输入到action head的内容（本体状态）
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent))

from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
from gr00t.data.dataset.sharded_single_step_dataset import ShardedSingleStepDataset, extract_step_data
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import ModalityConfig, MessageType
from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS


def check_dataset_structure(dataset_path: Path):
    """检查数据集结构和完整性"""
    print("=" * 80)
    print("1. 检查数据集结构和完整性")
    print("=" * 80)
    
    meta_dir = dataset_path / "meta"
    data_dir = dataset_path / "data"
    videos_dir = dataset_path / "videos"
    
    # 检查必要目录
    print(f"\n数据集路径: {dataset_path}")
    print(f"  - meta目录存在: {meta_dir.exists()}")
    print(f"  - data目录存在: {data_dir.exists()}")
    print(f"  - videos目录存在: {videos_dir.exists()}")
    
    # 检查元数据文件
    required_files = ["info.json", "episodes.jsonl", "tasks.jsonl", "modality.json", "stats.json"]
    print("\n元数据文件检查:")
    for f in required_files:
        file_path = meta_dir / f
        exists = file_path.exists()
        print(f"  - {f}: {'✓ 存在' if exists else '✗ 不存在'}")
    
    # 读取并显示info.json
    info_path = meta_dir / "info.json"
    if info_path.exists():
        with open(info_path, "r") as f:
            info = json.load(f)
        print("\n数据集信息:")
        print(f"  - 代码版本: {info.get('codebase_version', 'N/A')}")
        print(f"  - 机器人类型: {info.get('robot_type', 'N/A')}")
        print(f"  - 总episode数: {info.get('total_episodes', 'N/A')}")
        print(f"  - 总帧数: {info.get('total_frames', 'N/A')}")
        print(f"  - 总任务数: {info.get('total_tasks', 'N/A')}")
        print(f"  - FPS: {info.get('fps', 'N/A')}")
        print(f"  - Chunk数: {info.get('total_chunks', 'N/A')}")
        
        # 显示特征信息
        features = info.get("features", {})
        print("\n特征信息:")
        for key, val in features.items():
            if isinstance(val, dict):
                dtype = val.get("dtype", "N/A")
                shape = val.get("shape", "N/A")
                print(f"  - {key}: dtype={dtype}, shape={shape}")
    
    # 读取modality.json
    modality_path = meta_dir / "modality.json"
    if modality_path.exists():
        with open(modality_path, "r") as f:
            modality = json.load(f)
        print("\n模态配置 (modality.json):")
        for mod_type, mod_config in modality.items():
            print(f"  [{mod_type}]:")
            for key, val in mod_config.items():
                print(f"    - {key}: {val}")
    
    return True


def load_and_check_data(dataset_path: Path, embodiment_tag: str):
    """加载数据并检查VLM和action head输入"""
    print("\n" + "=" * 80)
    print("2. 加载数据并检查模型输入")
    print("=" * 80)
    
    # 使用LIBERO_PANDA的配置
    modality_configs = MODALITY_CONFIGS.get(embodiment_tag.lower())
    if modality_configs is None:
        print(f"警告: 未找到 {embodiment_tag} 的预定义配置，使用默认libero_panda配置")
        modality_configs = MODALITY_CONFIGS["libero_panda"]
    
    print(f"\n使用的embodiment tag: {embodiment_tag}")
    print("\n模态配置:")
    for mod_name, mod_config in modality_configs.items():
        print(f"  [{mod_name}]:")
        print(f"    - delta_indices: {mod_config.delta_indices}")
        print(f"    - modality_keys: {mod_config.modality_keys}")
    
    # 创建episode loader
    print("\n加载数据集...")
    loader = LeRobotEpisodeLoader(
        dataset_path=dataset_path,
        modality_configs=modality_configs,
        video_backend="decord",
    )
    
    print(f"  - 总episode数: {len(loader)}")
    print(f"  - Episode长度列表 (前5个): {loader.episode_lengths[:5]}")
    
    # 加载第一个episode
    print("\n加载第一个episode...")
    episode_data = loader[0]
    print(f"  - Episode DataFrame shape: {episode_data.shape}")
    print(f"  - 列名: {list(episode_data.columns)}")
    
    # 提取第一个step的数据
    print("\n" + "=" * 80)
    print("3. 输入到VLM的内容 (图像和语言)")
    print("=" * 80)
    
    embodiment_tag_enum = EmbodimentTag.LIBERO_PANDA
    
    # 提取step数据
    step_data_0 = extract_step_data(
        episode_data, 0, modality_configs, embodiment_tag_enum
    )
    step_data_1 = extract_step_data(
        episode_data, 1, modality_configs, embodiment_tag_enum
    )
    
    # VLM输入 - 图像
    print("\n[图像输入 - 输入到VLM的视觉编码器]")
    print("-" * 40)
    for view_name, images in step_data_0.images.items():
        print(f"\n视图: {view_name}")
        for i, img in enumerate(images):
            if isinstance(img, np.ndarray):
                print(f"  Index {i}: shape={img.shape}, dtype={img.dtype}")
                print(f"           min={img.min():.4f}, max={img.max():.4f}, mean={img.mean():.4f}")
            else:
                print(f"  Index {i}: type={type(img)}")
    
    # VLM输入 - 语言
    print("\n[语言输入 - 输入到VLM的文本编码器]")
    print("-" * 40)
    print(f"Step 0 文本: \"{step_data_0.text}\"")
    print(f"Step 1 文本: \"{step_data_1.text}\"")
    
    # Action head输入 - 本体状态
    print("\n" + "=" * 80)
    print("4. 输入到Action Head的内容 (本体状态 Proprioceptive State)")
    print("=" * 80)
    
    print("\n[本体状态 - 输入到action head的state encoder]")
    print("-" * 40)
    
    print("\nStep 0 状态:")
    total_state_dim = 0
    for state_key, state_val in step_data_0.states.items():
        print(f"  {state_key}:")
        print(f"    shape: {state_val.shape}")
        print(f"    dtype: {state_val.dtype}")
        print(f"    values: {state_val.flatten()}")
        total_state_dim += state_val.shape[-1]
    print(f"\n  总状态维度: {total_state_dim}")
    
    print("\nStep 1 状态:")
    for state_key, state_val in step_data_1.states.items():
        print(f"  {state_key}:")
        print(f"    values: {state_val.flatten()}")
    
    # 动作数据
    print("\n[动作数据 - action head的目标输出]")
    print("-" * 40)
    
    print("\nStep 0 动作:")
    total_action_dim = 0
    action_horizon = 0
    for action_key, action_val in step_data_0.actions.items():
        print(f"  {action_key}:")
        print(f"    shape: {action_val.shape} (horizon x dim)")
        print(f"    dtype: {action_val.dtype}")
        print(f"    前2步值:\n{action_val[:2]}")
        total_action_dim += action_val.shape[-1]
        action_horizon = action_val.shape[0]
    print(f"\n  动作维度: {total_action_dim}")
    print(f"  动作horizon: {action_horizon}")
    
    # 打印具体数值用于调试
    print("\n" + "=" * 80)
    print("5. 详细数值检查 (前2个step)")
    print("=" * 80)
    
    for step_idx, step_data in enumerate([step_data_0, step_data_1]):
        print(f"\n--- Step {step_idx} ---")
        
        # 状态向量
        state_concat = []
        for state_key in modality_configs["state"].modality_keys:
            state_concat.append(step_data.states[state_key].flatten())
        state_vector = np.concatenate(state_concat)
        print(f"状态向量 (维度 {len(state_vector)}):")
        print(f"  {state_vector}")
        
        # 动作向量 (第一步)
        action_concat = []
        for action_key in modality_configs["action"].modality_keys:
            action_concat.append(step_data.actions[action_key][0])  # 第一个时间步
        action_vector = np.concatenate(action_concat)
        print(f"\n动作向量 - 第一个时间步 (维度 {len(action_vector)}):")
        print(f"  {action_vector}")
    
    return True


def check_with_processor(dataset_path: Path, embodiment_tag: str):
    """使用processor检查完整的数据处理流程"""
    print("\n" + "=" * 80)
    print("6. 使用Processor处理后的数据格式")
    print("=" * 80)
    
    try:
        from gr00t.model.gr00t_n1d6.processing_gr00t_n1d6 import Gr00tN1d6Processor
        
        modality_configs = {embodiment_tag.lower(): MODALITY_CONFIGS.get(embodiment_tag.lower(), MODALITY_CONFIGS["libero_panda"])}
        
        # 创建processor (不加载实际的VLM模型)
        print("\n创建Processor...")
        print("(注意: 这里只检查数据格式，不加载完整的VLM模型)")
        
        # 加载数据集统计信息
        meta_dir = dataset_path / "meta"
        stats_path = meta_dir / "stats.json"
        with open(stats_path, "r") as f:
            raw_stats = json.load(f)
        
        # 构建processor需要的统计信息格式
        modality_path = meta_dir / "modality.json"
        with open(modality_path, "r") as f:
            modality_meta = json.load(f)
        
        # 提取state和action的统计信息
        mapping = {"state": "observation.state", "action": "action"}
        mod_config = modality_configs[embodiment_tag.lower()]
        
        statistics = {embodiment_tag.lower(): {"state": {}, "action": {}}}
        
        for modality in ["state", "action"]:
            for joint_key in mod_config[modality].modality_keys:
                if modality_meta[modality][joint_key].get("original_key", None) is not None:
                    stats_key = modality_meta[modality][joint_key]["original_key"]
                else:
                    stats_key = mapping[modality]
                
                start_idx = modality_meta[modality][joint_key]["start"]
                end_idx = modality_meta[modality][joint_key]["end"]
                
                statistics[embodiment_tag.lower()][modality][joint_key] = {}
                for stat_type in raw_stats[stats_key].keys():
                    statistics[embodiment_tag.lower()][modality][joint_key][stat_type] = \
                        raw_stats[stats_key][stat_type][start_idx:end_idx]
        
        print(f"\n统计信息结构:")
        print(f"  - embodiment: {embodiment_tag.lower()}")
        print(f"  - state keys: {list(statistics[embodiment_tag.lower()]['state'].keys())}")
        print(f"  - action keys: {list(statistics[embodiment_tag.lower()]['action'].keys())}")
        
        # 加载一个样本并模拟处理
        loader = LeRobotEpisodeLoader(
            dataset_path=dataset_path,
            modality_configs=mod_config,
            video_backend="decord",
        )
        
        episode_data = loader[0]
        step_data = extract_step_data(
            episode_data, 0, mod_config, EmbodimentTag.LIBERO_PANDA
        )
        
        print("\n处理后的数据将包含以下字段:")
        print("  - vlm_content: 包含text, images, conversation的字典")
        print("  - state: 归一化后的状态张量 (padding到max_state_dim=29)")
        print("  - action: 归一化后的动作张量 (padding到max_action_dim=29, max_horizon=40)")
        print("  - action_mask: 动作掩码")
        print("  - embodiment_id: embodiment编号")
        
        # 显示原始状态和动作的维度
        print("\n原始数据维度:")
        state_dim = sum(step_data.states[k].shape[-1] for k in mod_config["state"].modality_keys)
        action_dim = sum(step_data.actions[k].shape[-1] for k in mod_config["action"].modality_keys)
        action_horizon = step_data.actions[mod_config["action"].modality_keys[0]].shape[0]
        
        print(f"  - 状态维度: {state_dim}")
        print(f"  - 动作维度: {action_dim}")
        print(f"  - 动作horizon: {action_horizon}")
        print(f"  - 图像视图数: {len(step_data.images)}")
        
        return True
        
    except Exception as e:
        print(f"\n处理器检查失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    # 数据集路径
    dataset_path = Path("/home/ssd/zml/16/Isaac-GR00T/data_spatial_converted")
    embodiment_tag = "LIBERO_PANDA"
    
    print("=" * 80)
    print("GR00T 数据检查工具")
    print("=" * 80)
    print(f"数据集: {dataset_path}")
    print(f"Embodiment: {embodiment_tag}")
    print("=" * 80)
    
    # 1. 检查数据集结构
    check_dataset_structure(dataset_path)
    
    # 2. 加载并检查数据
    load_and_check_data(dataset_path, embodiment_tag)
    
    # 3. 使用processor检查
    check_with_processor(dataset_path, embodiment_tag)
    
    print("\n" + "=" * 80)
    print("检查完成!")
    print("=" * 80)


if __name__ == "__main__":
    main()

