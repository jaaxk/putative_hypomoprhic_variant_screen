#!/bin/bash
#SBATCH --account=torch_pr_800_cds
#SBATCH --time=1:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --chdir=/home/jv2807/dms_side_projects/identify_true_hypomorphs
#SBATCH --output=/home/jv2807/dms_side_projects/identify_true_hypomorphs/slurm/logs/%j.out
#SBATCH --job-name=purity_screen
#SBATCH --mail-user=jv2807@nyu.edu
#SBATCH --mail-type=ALL

# CPU-only (numpy/pandas/scipy/sklearn). Reuses the dms_contrastive Singularity overlay
# since it already has every dependency this repo needs (numpy, pandas, scipy,
# scikit-learn, pyarrow, matplotlib, pyyaml, pytest) -- no GPU, no model loading.
#
# Usage: sbatch slurm/run_purity_screen.sh [config_path]
CONFIG="${1:-configs/brca2_panelC.yaml}"

mkdir -p /home/jv2807/dms_side_projects/identify_true_hypomorphs/slurm/logs
exec > >(tee "/home/jv2807/dms_side_projects/identify_true_hypomorphs/slurm/logs/purity_screen_$(basename "${CONFIG}" .yaml).log") 2>&1

SINGULARITY_OVERLAY="/scratch/jv2807/dms_singularity/dms_contrastive.ext3"
SINGULARITY_IMAGE="/share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif"
SIF_CMD="singularity exec --overlay ${SINGULARITY_OVERLAY}:ro ${SINGULARITY_IMAGE} /bin/bash -c"

echo "Config: ${CONFIG}"
$SIF_CMD "source /ext3/env.sh && cd /home/jv2807/dms_side_projects/identify_true_hypomorphs && \
    python scripts/run_purity_screen.py --config ${CONFIG}" \
    || { echo "Purity screen FAILED"; exit 1; }

echo ""; echo "Done."
