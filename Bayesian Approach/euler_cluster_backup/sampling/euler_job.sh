#!/bin/bash
#SBATCH --time=10:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=3G
#SBATCH --output=job_%j.out
#SBATCH --error=job_%j.err
#SBATCH --job-name="sampling_${SLURM_CPUS_PER_TASK}_chains"


module purge
# module load stack/2024-06 gcc/12.2.0 python/3.11.6
module load stack/2024-06 python/3.12.8
source yeasian/bin/activate

# 2. Prevent 16x16 thread oversubscription & C-library races
export JAX_PLATFORMS=cpu
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=${SLURM_CPUS_PER_TASK}"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export JAX_COMPILATION_CACHE_DIR="/cluster/scratch/mklemm/jax_cache"


# Print job information
echo "=========================================="
echo "Job started on: $(date)"
echo "Job ID: $SLURM_JOB_ID"
echo "Running on node: $SLURMD_NODENAME"
echo "Number of CPUs: $SLURM_CPUS_PER_TASK"
echo "Working directory: $PWD"
echo "=========================================="

# Print system information
echo "System information:"
echo "Hostname: $(hostname)"
echo "Operating System: $(uname -a)"
echo "CPU info: $(lscpu | grep 'Model name' | head -1)"
echo "Memory info: $(free -h | grep 'Mem:')"
echo ""

# Do some simple calculations
echo "Sampling..."
ulimit -s unlimited
python -v
python -u -X faulthandler sample_job.py > "python_${SLURM_JOB_ID}.log"


echo "Job completed successfully" > status.txt

# List files in current directory
echo ""
echo "Files created:"
ls -la *.nc
ls -la *.csv

echo ""
echo "=========================================="
echo "Job completed on: $(date)"
echo "Total runtime: $SECONDS seconds"
echo "=========================================="
