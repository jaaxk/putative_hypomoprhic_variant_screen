#!/bin/bash
#SBATCH --account=torch_pr_800_cds
#SBATCH --gres=gpu:h200:1
#SBATCH --time=3:00:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#SBATCH --chdir=/home/jv2807/dms_side_projects/identify_true_hypomorphs
#SBATCH --output=/home/jv2807/dms_side_projects/identify_true_hypomorphs/slurm/logs/%j.out
#SBATCH --job-name=hypo_train_emb
#SBATCH --mail-user=jv2807@nyu.edu
#SBATCH --mail-type=ALL

# STAGE 1b (GPU): fresh ESM-C deltas for the subsampled multi-gene training data
# (ClinVar + 5 selection types), consumed by build_training_artifacts.py.
#
# Usage: sbatch slurm/extract_training_embeddings.sbatch [config_path] [--force]
CONFIG="${1:-configs/brca2_panelC.yaml}"; shift || true
EXTRA_ARGS="$@"

REPO=/home/jv2807/dms_side_projects/identify_true_hypomorphs
mkdir -p "${REPO}/slurm/logs"
exec > >(tee "${REPO}/slurm/logs/train_emb_$(basename "${CONFIG}" .yaml).log") 2>&1

SINGULARITY_OVERLAY="/scratch/jv2807/dms_singularity/dms_contrastive.ext3"
SINGULARITY_IMAGE="/share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif"
SIF_CMD="singularity exec --nv --overlay ${SINGULARITY_OVERLAY}:ro ${SINGULARITY_IMAGE} /bin/bash -c"

echo "Config: ${CONFIG}   Extra: ${EXTRA_ARGS}"
$SIF_CMD "source /ext3/env.sh && cd ${REPO} && \
    python scripts/extract_training_embeddings.py --config ${CONFIG} ${EXTRA_ARGS}" \
    || { echo "Training embedding extraction FAILED"; exit 1; }

echo ""; echo "Done."
