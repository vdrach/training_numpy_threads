import numpy as np
import time
import ctypes
import os
import csv
import sys

num_threads = os.environ.get("OMP_NUM_THREADS", "unknown")

# Parameters
N = int(sys.argv[1])
M = int(sys.argv[2])
suffix=sys.argv[3]
print(f"Running benchmark for N={N} and M={M}")
NUMPY_CNFG=False
if NUMPY_CNFG==True:
    np.__config__.show()

# Setup: generate random arrays
a = np.random.rand(N)
b = np.random.rand(N)



# --- Benchmark 1: Pure Python Loop ---
a = np.random.rand(N)
b = np.random.rand(N)
start = time.time()
c = [a[i] + b[i] for i in range(N)]
end = time.time()
python_loop_time = end - start
print(f"Python loop time: {python_loop_time:.4f} seconds")

# --- Benchmark 2: NumPy Vectorized ---
start = time.time()
c_np = a + b
end = time.time()
numpy_vector_time = end - start
print(f"NumPy vectorized time: {numpy_vector_time:.4f} seconds")

# --- Benchmark 3: Matrix Multiplication ---


A = np.random.rand(M, M)
B = np.random.rand(M, M)
start = time.time()
C = A @ B
end = time.time()
matmul_time = end - start
print(f"Matrix multiplication time: {matmul_time:.4f} seconds")

# --- Append to CSV ---
csv_file = "benchmark_results_"+suffix+"_N"+str(N)+"_M"+str(M)+".csv"
file_exists = os.path.isfile(csv_file)

with open(csv_file, mode="a", newline="") as file:
    writer = csv.writer(file)
    if not file_exists:
        writer.writerow(["Threads", "PythonLoop", "Vectorized", "MatMul"])
    writer.writerow([num_threads, python_loop_time, numpy_vector_time, matmul_time])


