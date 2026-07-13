#!/bin/bash
#SBATCH --account=torch_pr_800_cds
#SBATCH --time=2:00:00
#SBATCH --mem=48G
#SBATCH --cpus-per-task=8
#SBATCH --chdir=/home/jv2807/dms_side_projects/identify_true_hypomorphs
#SBATCH --output=/home/jv2807/dms_side_projects/identify_true_hypomorphs/slurm/logs/%j.out
#SBATCH --job-name=hypo_analysis
#SBATCH --mail-user=jv2807@nyu.edu
#SBATCH --mail-type=ALL

# STAGE 2 (CPU): fit readout models (2a) then run the band-purity screen (2b).
# Requires the two GPU outputs (features_gpu.pkl, training_embeddings.pkl) to exist.
#
# Usage: sbatch slurm/run_analysis.sbatch [config_path] [--force]
CONFIG="${1:-configs/brca2_panelC.yaml}"; shift || true
EXTRA_ARGS="$@"

REPO=/home/jv2807/dms_side_projects/identify_true_hypomorphs
mkdir -p "${REPO}/slurm/logs"
exec > >(tee "${REPO}/slurm/logs/analysis_$(basename "${CONFIG}" .yaml).log") 2>&1

SINGULARITY_OVERLAY="/scratch/jv2807/dms_singularity/dms_contrastive.ext3"
SINGULARITY_IMAGE="/share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif"
SIF_CMD="singularity exec --overlay ${SINGULARITY_OVERLAY}:ro ${SINGULARITY_IMAGE} /bin/bash -c"

echo "=== Stage 2a: build training artifacts ==="
$SIF_CMD "source /ext3/env.sh && cd ${REPO} && \
    python scripts/build_training_artifacts.py --config ${CONFIG} ${EXTRA_ARGS}" \
    || { echo "Stage 2a FAILED"; exit 1; }

echo ""; echo "=== Stage 2b: band-purity screen ==="
$SIF_CMD "source /ext3/env.sh && cd ${REPO} && \
    python scripts/run_hypomorph_screen.py --config ${CONFIG}" \
    || { echo "Stage 2b FAILED"; exit 1; }

echo ""; echo "Done."
