import os

families = {
    'lp35_20': ['lp3_5_20_L33', 'lp3_5_20_L44', 'lp3_5_20_L55', 'lp3_5_20_L66', 'lp3_5_20_L77', 'lp3_5_20_L88'],
    'lp37_16': ['lp3_7_16_L45', 'lp3_7_16_L60', 'lp3_7_16_L75', 'lp3_7_16_L90', 'lp3_7_16_L105', 'lp3_7_16_L120'],
    'lp37_20': ['lp3_7_20_L75', 'lp3_7_20_L90', 'lp3_7_20_L105', 'lp3_7_20_L120', 'lp3_7_20_L135', 'lp3_7_20_L150'],
    'lp37_24': ['lp3_7_24_L91', 'lp3_7_24_L105', 'lp3_7_24_L119', 'lp3_7_24_L133', 'lp3_7_24_L147', 'lp3_7_24_L161'],
    'bb18': ['bb18_Lx31_Ly4', 'bb18_Lx46_Ly6', 'bb18_Lx62_Ly8', 'bb18_Lx77_Ly10', 'bb18_Lx93_Ly12', 'bb18_Lx108_Ly14']
}

template = """#!/bin/bash
#SBATCH --job-name=infZ_{fam}
#SBATCH --nodes=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=128G
#SBATCH --account=sayandip_vt
#SBATCH --time=4-00:00:00
#SBATCH --output=slurm_logs/infZ_{fam}_%j.out
#SBATCH --error=slurm_logs/infZ_{fam}_%j.err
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
python generate_all_matrices.py {fam}

echo "Launching infinite_bias_sim.py for {fam} (concurrent arrays)..."
"""

for fam, codes in families.items():
    with open(f"slurm_infZ_{fam}.sh", 'w') as f:
        f.write(template.format(fam=fam))
        for code in codes:
            f.write(f"stdbuf -oL -eL python -u infinite_bias_sim.py {code} --runs 100000 --run_number $SLURM_JOB_ID &\n")
        f.write("\nwait\necho \"------------------------------------------------\"\necho \"Finished at $(date)\"\n")

print("Generated all 5 SLURM batch scripts.")
