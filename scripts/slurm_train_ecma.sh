#!/bin/bash -l
#SBATCH --partition=gpudev
#SBATCH --ntasks=1
#SBATCH --constraint=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=18
#SBATCH --mem=125000
#SBATCH --time=00:15:00
#SBATCH --job-name=ecma-align
#SBATCH --output=/raven/u/jiya/projects/matsam3-vl/logs/%x-%j.out
#SBATCH --error=/raven/u/jiya/projects/matsam3-vl/logs/%x-%j.err
set -euxo pipefail
cd "${SLURM_SUBMIT_DIR:-/raven/u/jiya/projects/matsam3-vl}"
PY=/raven/u/jiya/conda-envs/topometa-sam2/bin/python
PYTHONPATH=.:sam3 "$PY" scripts/train_ecma_alignment.py \
  --manifest data/manifests/aachen_image.jsonl \
  --checkpoint checkpoints/sam3/sam3.pt \
  --output checkpoints/ecma_aachen.pt \
  --steps "${STEPS:-20}" --max-samples "${MAX_SAMPLES:-8}"
