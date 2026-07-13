#!/bin/bash
#SBATCH --account=torch_pr_800_cds
#SBATCH --gres=gpu:h200:1
#SBATCH --time=4:00:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#SBATCH --chdir=/home/jv2807/dms_side_projects/identify_true_hypomorphs
#SBATCH --output=/home/jv2807/dms_side_projects/identify_true_hypomorphs/slurm/logs/%j.out
#SBATCH --job-name=hypo_extract
#SBATCH --mail-user=jv2807@nyu.edu
#SBATCH --mail-type=ALL

# STAGE 1 (GPU): extract ESM-C/ESM2/ESM-1b embeddings + LLR + ESM-C projection for the
# BRCA2 feature set (3-class universe + OF-assay variants). Downloads facebook/esm2 and
# facebook/esm1b to the HF cache on first run (compute nodes have internet).
#
# Usage: sbatch slurm/extract_embeddings.sbatch [config_path] [--force|--limit N]
CONFIG="${1:-configs/brca2_panelC.yaml}"; shift || true
EXTRA_ARGS="$@"

REPO=/home/jv2807/dms_side_projects/identify_true_hypomorphs
mkdir -p "${REPO}/slurm/logs"
exec > >(tee "${REPO}/slurm/logs/extract_$(basename "${CONFIG}" .yaml).log") 2>&1

SINGULARITY_OVERLAY="/scratch/jv2807/dms_singularity/dms_contrastive.ext3"
SINGULARITY_IMAGE="/share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif"
SIF_CMD="singularity exec --nv --overlay ${SINGULARITY_OVERLAY}:ro ${SINGULARITY_IMAGE} /bin/bash -c"

echo "Config: ${CONFIG}   Extra: ${EXTRA_ARGS}"
$SIF_CMD "source /ext3/env.sh && cd ${REPO} && \
    python scripts/extract_variant_features.py --config ${CONFIG} ${EXTRA_ARGS}" \
    || { echo "Extraction FAILED"; exit 1; }

echo ""; echo "Done."
