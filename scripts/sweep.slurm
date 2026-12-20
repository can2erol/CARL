#!/bin/bash
#SBATCH --job-name=carl_sweep
#SBATCH --output=results/slurm_%A_%a.out
#SBATCH --error=results/slurm_%A_%a.err
#SBATCH --array=0-1004
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:30:00
#SBATCH --partition=day

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1

mkdir -p results
python3 scripts/run_sweep.py --task-id "${SLURM_ARRAY_TASK_ID}"
