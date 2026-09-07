#!/bin/bash -l
#SBATCH --partition=gpudev
#SBATCH --ntasks=1
#SBATCH --constraint=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=18
#SBATCH --mem=125000
#SBATCH --time=00:15:00
#SBATCH --job-name=matsam3-oracle
#SBATCH --output=/raven/u/jiya/projects/matsam3-vl/logs/%x-%j.out
#SBATCH --error=/raven/u/jiya/projects/matsam3-vl/logs/%x-%j.err

set -euo pipefail
PROJECT=${PROJECT:-/raven/u/jiya/projects/matsam3-vl}
PY=${PY:-/raven/u/jiya/conda-envs/topometa-sam2/bin/python}
MANIFEST=${MANIFEST:?Set MANIFEST to a JSONL dataset manifest}
CHECKPOINT=${CHECKPOINT:-$PROJECT/checkpoints/sam3/sam3.pt}
OUTPUT_DIR=${OUTPUT_DIR:-$PROJECT/results/oracle_box_${SLURM_JOB_ID}}
THRESHOLD=${THRESHOLD:-0.1}

cd "$PROJECT"
mkdir -p logs "$OUTPUT_DIR"
export PYTHONPATH="$PROJECT:$PROJECT/sam3${PYTHONPATH:+:$PYTHONPATH}"
"$PY" scripts/eval_oracle_box.py \
  --manifest "$MANIFEST" \
  --checkpoint "$CHECKPOINT" \
  --output-dir "$OUTPUT_DIR" \
  --threshold "$THRESHOLD"
