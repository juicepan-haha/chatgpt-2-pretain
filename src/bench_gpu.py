"""查询当前容器硬件规格并实测 GPU 矩阵算力 (TFLOPS) 与显存带宽 (TB/s)。"""

import argparse
import os
import shutil
import torch


def print_system_info():
    print("=" * 64)
    print("【1/3】系统与软件栈信息")
    print("=" * 64)
    print(f"  PyTorch    : {torch.__version__}")
    print(f"  ROCm / HIP : {torch.version.hip}")
    print(f"  CUDA       : {torch.version.cuda}")
    print(f"  CPU 逻辑核 : {os.cpu_count()}")

    # 容器 cgroup 内存限制
    mem_limit = None
    for p in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        if os.path.exists(p):
            try:
                raw = open(p).read().strip()
                if raw.isdigit():
                    val = int(raw)
                    if val < (1 << 60):
                        mem_limit = f"{val / 1024**3:.1f} GB (cgroup limit)"
                    else:
                        mem_limit = "unlimited"
                else:
                    mem_limit = raw
                break
            except OSError:
                pass
    if mem_limit:
        print(f"  容器内存   : {mem_limit}")

    usage = shutil.disk_usage(".")
    print(f"  当前磁盘   : 可用 {usage.free / 1024**3:.1f} GB / 总计 {usage.total / 1024**3:.1f} GB")


def print_gpu_info():
    print("\n" + "=" * 64)
    print("【2/3】GPU 硬件规格")
    print("=" * 64)
    if not torch.cuda.is_available():
        print("  未检测到可用 GPU！")
        return False

    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        arch = getattr(p, "gcnArchName", None) or f"SM {p.major}.{p.minor}"
        print(f"  GPU[{i}] 名称       : {p.name or '(未报告，常见于 ROCm 容器)'}")
        print(f"  GPU[{i}] 显存       : {p.total_memory / 1024**3:.2f} GB")
        print(f"  GPU[{i}] CU / SM 数 : {p.multi_processor_count}")
        print(f"  GPU[{i}] 架构       : {arch}")
        print(f"  GPU[{i}] BF16 支持  : {torch.cuda.is_bf16_supported()}")
    return True


def bench_gpu(n: int, iters: int, warmup: int, bw_gb: float):
    print("\n" + "=" * 64)
    print(f"【3/3】GPU 算力与显存带宽实测 (GEMM {n}x{n}, iters={iters})")
    print("=" * 64)

    dtypes = [
        ("BF16", torch.bfloat16),
        ("FP16", torch.float16),
        ("FP32", torch.float32),
    ]
    for name, dtype in dtypes:
        try:
            a = torch.randn(n, n, device="cuda", dtype=dtype)
            b = torch.randn(n, n, device="cuda", dtype=dtype)
            for _ in range(warmup):
                _ = a @ b
            torch.cuda.synchronize()

            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(iters):
                _ = a @ b
            end.record()
            torch.cuda.synchronize()

            sec = start.elapsed_time(end) / 1000.0 / iters
            tflops = (2.0 * (n ** 3)) / sec / 1e12
            print(f"  {name:4s} GEMM : {tflops:7.1f} TFLOPS  ({sec * 1000:6.2f} ms/iter)")
            del a, b
        except Exception as e:
            print(f"  {name:4s} GEMM : 跳过 ({e})")

    torch.cuda.empty_cache()

    # 显存读写带宽测试
    num_elems = int(bw_gb * (1024 ** 3) // 4)
    x = torch.empty(num_elems, device="cuda", dtype=torch.float32)
    y = torch.empty_like(x)
    for _ in range(warmup):
        y.copy_(x)
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        y.copy_(x)
    end.record()
    torch.cuda.synchronize()

    sec = start.elapsed_time(end) / 1000.0 / iters
    total_bytes = 2.0 * x.numel() * x.element_size()  # 读 + 写
    bw_gbs = total_bytes / sec / 1e9
    print("-" * 64)
    print(f"  显存实测带宽 ({bw_gb:.1f} GiB 拷贝): {bw_gbs:7.1f} GB/s ({bw_gbs / 1000:.2f} TB/s)")


def parse_args():
    parser = argparse.ArgumentParser(description="Inspect GPU specs and benchmark GEMM TFLOPS & memory bandwidth")
    parser.add_argument("--size", type=int, default=8192, help="矩阵维度 N (N x N)")
    parser.add_argument("--iters", type=int, default=30, help="计时迭代次数")
    parser.add_argument("--warmup", type=int, default=5, help="预热次数")
    parser.add_argument("--bw_gb", type=float, default=1.0, help="带宽测试单张量大小 (GiB)")
    return parser.parse_args()


def main():
    args = parse_args()
    print_system_info()
    if print_gpu_info():
        bench_gpu(args.size, args.iters, args.warmup, args.bw_gb)


if __name__ == "__main__":
    main()
