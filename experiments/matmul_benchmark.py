import time
import torch


def benchmark(size, device, iterations=10):
    a = torch.randn(size, size, device=device)
    b = torch.randn(size, size, device=device)

    for _ in range(3):
        c = a @ b

    if device == "cuda":
        torch.cuda.synchronize()

    start = time.perf_counter()

    for _ in range(iterations):
        c = a @ b

    if device == "cuda":
        torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    return elapsed / iterations * 1000


for size in [32, 128, 512, 1024, 2048, 4096]:
    cpu_time = benchmark(size, "cpu")
    gpu_time = benchmark(size, "cuda")

    print(f"Matrix: {size} x {size}")
    print(f"CPU: {cpu_time:.4f} ms")
    print(f"GPU: {gpu_time:.4f} ms")
    print(f"Speedup: {cpu_time / gpu_time:.2f}x")
    print("-" * 30)
