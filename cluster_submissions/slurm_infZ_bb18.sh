#!/bin/bash
#SBATCH --job-name=infZ_bb18
#SBATCH --nodes=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=128G
#SBATCH --account=sayandip_vt
#SBATCH --time=4-00:00:00
#SBATCH --output=slurm_logs/infZ_bb18_%j.out
#SBATCH --error=slurm_logs/infZ_bb18_%j.err
#SBATCH --open-mode=append

set -eo pipefail

echo "Job started on $(hostname) at $(date)"
echo "SLURM_JOB_ID: $SLURM_JOB_ID"
echo "------------------------------------------------"

# --- Environment setup ---
module load Miniconda3
eval "$(conda shell.bash hook)"
conda activate /home/sayandip/.conda/envs/QLDPC_env
echo "Activated env: $CONDA_DEFAULT_ENV → $(which python)"
echo "------------------------------------------------"

export PYTHONUNBUFFERED=1

echo "Generating matrices if they don't exist..."
python generate_all_matrices.py bb18

echo "Launching infinite_bias_sim.py for bb18 (concurrent arrays)..."
stdbuf -oL -eL python -u infinite_bias_sim.py bb18_Lx31_Ly4 --runs 100000 --run_number $SLURM_JOB_ID &
stdbuf -oL -eL python -u infinite_bias_sim.py bb18_Lx46_Ly6 --runs 100000 --run_number $SLURM_JOB_ID &
stdbuf -oL -eL python -u infinite_bias_sim.py bb18_Lx62_Ly8 --runs 100000 --run_number $SLURM_JOB_ID &
stdbuf -oL -eL python -u infinite_bias_sim.py bb18_Lx77_Ly10 --runs 100000 --run_number $SLURM_JOB_ID &
stdbuf -oL -eL python -u infinite_bias_sim.py bb18_Lx93_Ly12 --runs 100000 --run_number $SLURM_JOB_ID &
stdbuf -oL -eL python -u infinite_bias_sim.py bb18_Lx108_Ly14 --runs 100000 --run_number $SLURM_JOB_ID &

wait
echo "------------------------------------------------"
echo "Finished at $(date)"
