import time
import torch


def benchmark(size, device, dtype, iterations=10):
    a = torch.randn(size, size, device=device, dtype=dtype)
    b = torch.randn(size, size, device=device, dtype=dtype)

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


for size in [512, 1024, 2048, 4096]:
    fp32 = benchmark(size, "cuda", torch.float32)
    fp16 = benchmark(size, "cuda", torch.float16)

    print(f"Matrix: {size} x {size}")
    print(f"FP32: {fp32:.4f} ms")
    print(f"FP16: {fp16:.4f} ms")
    print(f"Speedup: {fp32 / fp16:.2f}x")
    print("-" * 30)
