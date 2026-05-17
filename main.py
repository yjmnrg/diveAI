import torch


def get_arch_name(capability):
    major, minor = capability
    arch_map = {
        (1, 0): "Tesla",
        (1, 1): "Tesla",
        (1, 2): "Tesla",
        (1, 3): "Tesla",
        (2, 0): "Fermi",
        (2, 1): "Fermi",
        (3, 0): "Kepler",
        (3, 2): "Kepler",
        (3, 5): "Kepler",
        (3, 7): "Kepler",
        (5, 0): "Maxwell",
        (5, 2): "Maxwell",
        (5, 3): "Maxwell",
        (6, 0): "Pascal",
        (6, 1): "Pascal",
        (6, 2): "Pascal",
        (7, 0): "Volta",
        (7, 2): "Xavier",
        (7, 5): "Turing",
        (8, 0): "Ampere",
        (8, 6): "Ampere",
        (8, 7): "Ampere",
        (8, 9): "Ada Lovelace",
        (9, 0): "Hopper",
    }
    return arch_map.get((major, minor), "未知架构")


def main():
    print("=" * 40)
    print("       PyTorch GPU 环境详情")
    print("=" * 40)

    cuda_available = torch.cuda.is_available()
    print(f"CUDA 是否可用: {cuda_available}")

    if cuda_available:
        print(f"CUDA 编译版本: {torch.version.cuda}")
        device_count = torch.cuda.device_count()
        print(f"检测到 GPU 数量: {device_count}")

        for i in range(device_count):
            props = torch.cuda.get_device_properties(i)
            capability = torch.cuda.get_device_capability(i)
            arch = get_arch_name(capability)

            print(f"\n--- GPU {i} 详情 ---")
            print(f"  设备名l称: {props.name}")
            print(f"  架构代号: {arch} (Compute {capability[0]}.{capability[1]})")
            print(f"  显存总量: {props.total_memory / 1024**2:.0f} MB")
            print(f"  多处理器数量 (SM): {props.multi_processor_count}")

            # 当前显存状态
            allocated = torch.cuda.memory_allocated(i) / 1024**2
            reserved = torch.cuda.memory_reserved(i) / 1024**2
            print(f"  当前已分配显存: {allocated:.2f} MB")
            print(f"  当前已预留显存: {reserved:.2f} MB")
    else:
        print("未检测到可用的 CUDA 设备。")

    print("\n" + "=" * 40)
    print("Hello from diveai!")


if __name__ == "__main__":
    main()
