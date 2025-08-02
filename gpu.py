import torch

print("="*50)
print("PyTorch版本信息:")
print(f"PyTorch版本: {torch.__version__}")
print(f"CUDA可用: {'是' if torch.cuda.is_available() else '否'}")

if torch.cuda.is_available():
    print("\nGPU设备信息:")
    print(f"CUDA版本: {torch.version.cuda}")
    print(f"当前设备: {torch.cuda.current_device()}")
    print(f"设备名称: {torch.cuda.get_device_name(0)}")
    print(f"设备数量: {torch.cuda.device_count()}")

    print("\n计算能力信息:")
    for i in range(torch.cuda.device_count()):
        cap = torch.cuda.get_device_capability(i)
        print(f"设备 {i} - 计算能力: {cap[0]}.{cap[1]}")
else:
    print("\n警告: 未检测到CUDA设备，可能是CPU版本的PyTorch")

print("="*50)