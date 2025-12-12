print("============== PyTorch Performance Check ==============")

import time
import torch

# Define the size of the matrices
data_size = 10000 # Large size for performance comparison
loop_count = 1

# Create random matrices on CPU
matrix1_cpu = torch.randn(data_size, data_size)
matrix2_cpu = torch.randn(data_size, data_size)

# Measure time on CPU
print("Executing in CPU... ")
start_time = time.time()
result_cpu = torch.matmul(matrix1_cpu, matrix2_cpu) # on CPU
cpu_time = time.time() - start_time
cpu_tflops = (2 * data_size * data_size * data_size * loop_count) / (cpu_time * 1e12)
print(f"Time:{cpu_time: .4f}s")
print(f"TFLOPS: {cpu_tflops:.2f}")

# Check GPU availability
if not torch.cuda.is_available():
    print("No GPU available!")
    exit()

# Move matrices to GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
matrix1_gpu = matrix1_cpu.to(device)
matrix2_gpu = matrix2_cpu.to(device)

# Measure time on GPU
print(f"Executing in {device}... ")
start_time = time.time()
result_gpu = torch.matmul(matrix1_gpu, matrix2_gpu) # on GPU
torch.cuda.synchronize() # Ensure all GPU operations are complete
gpu_time = time.time() - start_time
gpu_tflops = (2 * data_size * data_size * data_size * loop_count) / (gpu_time * 1e12)
print(f"Time:{gpu_time: .4f}s")
print(f"TFLOPS: {gpu_tflops:.2f}")

# Compare results
ratio = cpu_time / gpu_time
print(f"Speedup Ratio (CPU/GPU): {ratio:.02f}")
