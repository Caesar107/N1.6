import torch
import time

def benchmark_time(device_id=0):
    if not torch.cuda.is_available():
        print("未检测到 CUDA 显卡")
        return
    
    device = torch.device(f"cuda:{device_id}")
    # 尺寸 4096 x 4096，显存占用极低
    size = 4096 
    
    # 使用 bfloat16 (Blackwell 架构优化格式)
    dtype = torch.bfloat16 
    
    # 准备数据
    a = torch.randn(size, size, device=device, dtype=dtype)
    b = torch.randn(size, size, device=device, dtype=dtype)

    # 1. 预热 (必须，否则第一次运行会包含环境初始化时间)
    print(f"正在预热 {torch.cuda.get_device_name(device)}...")
    for _ in range(50):
        torch.mm(a, b)
    torch.cuda.synchronize()

    # 2. 正式测试
    iters = 1000  # 增加到1000次，让对比更明显
    print(f"开始测试 {iters} 次矩阵乘法...")
    
    start_time = time.time()
    for _ in range(iters):
        torch.mm(a, b)
    torch.cuda.synchronize()  # 确保 GPU 计算全部完成
    end_time = time.time()

    # 3. 计算并输出时间
    total_ms = (end_time - start_time) * 1000
    avg_ms = total_ms / iters

    print("\n" + "="*40)
    print(f"设备名称: {torch.cuda.get_device_name(device)}")
    print(f"矩阵大小: {size} x {size}")
    print(f"数据精度: {dtype}")
    print(f"总计耗时: {total_ms:.4f} ms")
    print(f"平均单次耗时: {avg_ms:.4f} ms")
    print("="*40)

if __name__ == "__main__":
    benchmark_time(0)