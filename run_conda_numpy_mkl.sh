module purge
module load conda

conda env list

conda activate numpy_mkl


N=10000000
M=10000

for t in 1 $(seq 2 2 64); do
  echo
  echo "Running with OMP_NUM_THREADS=$t"
  export OMP_NUM_THREADS=$t
  python basic.py $N $M numpy_mkl
done
