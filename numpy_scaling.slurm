#!/bin/bash

#SBATCH -J numpy_scaling              # Job name
#SBATCH -o job.%j.out         # Name of stdout output file (%j expands to jobId)
#SBATCH -p cpu            # To use the cpu_shared queue
#SBATCH -N 1                  # Total number of nodes requested
#SBATCH -n 64                # Total number of mpi tasks requested
                                  #  for the training  event. The line should be deleted in 
#SBATCH -t 00:10:00           # Run time (hh:mm:ss) - here 5 minutes


echo "batch script in:"
pwd

echo "Date /time is :"
date

ls -ltr



N=10000000
M=10000

module purge
module load conda

conda env list

conda activate numpy_mkl


for t in 1 $(seq 2 2 64); do
  echo
  echo "Running with OMP_NUM_THREADS=$t"
  export OMP_NUM_THREADS=$t
#  python basic.py $N $M numpy_mkl
done

source ./module_load

for t in 1 $(seq 2 2 64); do
  echo
  echo "Running with OMP_NUM_THREADS=$t"
  export OMP_NUM_THREADS=$t
  python basic.py $N $M  spack_numpy
 done

