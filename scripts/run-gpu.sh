#!/bin/bash
#SBATCH --job-name=relay-gpu
#SBATCH --account=csstaff
#SBATCH --partition=normal
#SBATCH --time=00:25:00
#SBATCH --nodes=32
#SBATCH --ntasks-per-node=4
#SBATCH --exclusive
#SBATCH --uenv=prgenv-gnu/26.9:3103280092
#SBATCH --view=default
#SBATCH --output=logs/%x.out

# Submit from the repository root. Arguments: binary, then arguments passed to it.
# GPU test on 4, 8, ... nodes up to the allocation (P 16 up), 4 ranks per node with one GPU each.
# NODES overrides the node counts, e.g. NODES="3 4 5 6 8" sbatch scripts/run-gpu.sh
# GPU messages within a node of 512 B and more go through CUDA IPC. The default threshold (1024 B) makes
# 512-1023 B slow (gromacs 784 B values), IPC below 512 B is slow too (29 us per message), so 512.
export MPICH_GPU_IPC_THRESHOLD=512

BIN=${1:-build/test_global_exchange_gromacs_gpu}
shift

NODES=${NODES:-$(for ((n = 4; n <= SLURM_JOB_NUM_NODES; n *= 2)); do echo $n; done)}
for n in $NODES; do
    srun -N$n --ntasks-per-node=4 --gpus-per-task=1 --cpus-per-task=72 -t3 "$BIN" "$@"
done
