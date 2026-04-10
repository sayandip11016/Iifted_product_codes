#!/bin/bash
#SBATCH --job-name=infZ_lp37_24
#SBATCH --nodes=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=128G
#SBATCH --account=sayandip_vt
#SBATCH --time=4-00:00:00
#SBATCH --output=slurm_logs/infZ_lp37_24_%j.out
#SBATCH --error=slurm_logs/infZ_lp37_24_%j.err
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
python generate_all_matrices.py lp37_24

echo "Launching infinite_bias_sim.py for lp37_24 (concurrent arrays)..."
stdbuf -oL -eL python -u infinite_bias_sim.py lp3_7_24_L91 --runs 100000 --run_number $SLURM_JOB_ID &
stdbuf -oL -eL python -u infinite_bias_sim.py lp3_7_24_L105 --runs 100000 --run_number $SLURM_JOB_ID &
stdbuf -oL -eL python -u infinite_bias_sim.py lp3_7_24_L119 --runs 100000 --run_number $SLURM_JOB_ID &
stdbuf -oL -eL python -u infinite_bias_sim.py lp3_7_24_L133 --runs 100000 --run_number $SLURM_JOB_ID &
stdbuf -oL -eL python -u infinite_bias_sim.py lp3_7_24_L147 --runs 100000 --run_number $SLURM_JOB_ID &
stdbuf -oL -eL python -u infinite_bias_sim.py lp3_7_24_L161 --runs 100000 --run_number $SLURM_JOB_ID &

wait
echo "------------------------------------------------"
echo "Finished at $(date)"
