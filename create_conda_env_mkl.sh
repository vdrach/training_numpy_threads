module purge
module load conda

conda create -n numpy_mkl python=3.11 
conda activate numpy_mkl
conda install numpy

