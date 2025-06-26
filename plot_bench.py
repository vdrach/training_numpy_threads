import numpy as np 
import pandas as pd
import matplotlib.pyplot as plt

# Filenames
file_spack = "benchmark_results_spack_numpy_N10000000_M10000.csv"
file_mkl = "benchmark_results_numpy_mkl_N10000000_M10000.csv"

# Load CSVs
df_spack = pd.read_csv(file_spack)
df_mkl = pd.read_csv(file_mkl)

# Plot settings
plt.figure(figsize=(10, 6))

# Plot for Spack NumPy
plt.plot(df_spack["Threads"], df_spack["PythonLoop"], 'o--', label="OpenBlas NumPy - PythonLoop")
plt.plot(df_spack["Threads"], df_spack["Vectorized"], 'o-', label="OpenBlas NumPy - Vectorized")
plt.plot(df_spack["Threads"], df_spack["MatMul"], 'o-.', label="OpenBlas NumPy - MatMul")

# Plot for MKL NumPy
plt.plot(df_mkl["Threads"], df_mkl["PythonLoop"], 's--', label="MKL NumPy - PythonLoop")
plt.plot(df_mkl["Threads"], df_mkl["Vectorized"], 's-', label="MKL NumPy - Vectorized")
plt.plot(df_mkl["Threads"], df_mkl["MatMul"], 's-.', label="MKL NumPy - MatMul")

# Labels and title
plt.xlabel("Number of Threads")
plt.ylabel("Execution Time (s)")
plt.title("Benchmark: OpenBlas vs MKL NumPy")
plt.legend()
plt.grid(True)
plt.tight_layout()


# Save or show
plt.savefig("benchmark_comparison_plot.png", dpi=300)
plt.show()

# plto speed up for MatMul
plt.figure(figsize=(10, 6))
plt.plot(df_spack["Threads"], (df_spack["MatMul"].iloc[0])/df_spack["MatMul"], 'o-.', label="OpenBlas NumPy - MatMul")
plt.plot(df_mkl["Threads"], df_mkl["MatMul"].iloc[0]/df_mkl["MatMul"], 's-.', label="MKL NumPy - MatMul")


# Ideal speedup line
ideal_threads = np.unique(sorted(df_spack["Threads"].tolist() + df_mkl["Threads"].tolist()))
plt.plot(ideal_threads, ideal_threads, 'k--', label="Ideal Speedup (S(p) = p)")

# Labels and title
plt.xlabel("Number of Threads")
plt.ylabel("Speedup")
plt.title("Benchmark: OpenBlas vs MKL NumPy")
plt.legend()
plt.grid(True)
plt.tight_layout()


# Save or show
plt.savefig("speedup_matmul_comparison_plot.png", dpi=300)
plt.show()




# plto efficiency for MatMul
# Plot settings
plt.figure(figsize=(10, 6))
plt.plot(df_spack["Threads"], 100*(df_spack["MatMul"].iloc[0])/(df_spack["Threads"]*df_spack["MatMul"]), 'o-.', label="OpenBlas NumPy - MatMul")
plt.plot(df_mkl["Threads"], 100*df_mkl["MatMul"].iloc[0]/(df_mkl["Threads"]*df_mkl["MatMul"]), 's-.', label="MKL NumPy - MatMul")
# Labels and title
plt.xlabel("Number of Threads")
plt.ylabel("Efficiency (%)")
plt.title("Benchmark: OpenBlas vs MKL NumPy")
plt.legend()
plt.grid(True)
plt.tight_layout()


# Save or show
plt.savefig("efficiency_matmul_comparison_plot.png", dpi=300)
plt.show()



