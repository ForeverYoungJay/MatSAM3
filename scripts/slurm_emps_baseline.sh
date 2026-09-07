#!/bin/bash -l
#SBATCH --partition=gpudev
#SBATCH --ntasks=1
#SBATCH --constraint=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=18
#SBATCH --mem=125000
#SBATCH --time=00:15:00
#SBATCH --job-name=emps-sam3
#SBATCH --output=/raven/u/jiya/projects/matsam3-vl/logs/%x-%j.out
#SBATCH --error=/raven/u/jiya/projects/matsam3-vl/logs/%x-%j.err

set -euxo pipefail
cd "${SLURM_SUBMIT_DIR:-/raven/u/jiya/projects/matsam3-vl}"
PY=/raven/u/jiya/conda-envs/topometa-sam2/bin/python
MODE=${MODE:-text}
PROMPT=${PROMPT:-particle}
MATERIAL_CONCEPT=${MATERIAL_CONCEPT:-}
PROMPT_VARIANT=${PROMPT_VARIANT:-0}
ENSEMBLE_PROMPTS=${ENSEMBLE_PROMPTS:-}
LLM_MANIFEST=${LLM_MANIFEST:-}
MAX_SAMPLES=${MAX_SAMPLES:-1}
THRESHOLD=${THRESHOLD:-0.3}
MANIFEST=${MANIFEST:-data/manifests/emps.jsonl}
SPLIT=${SPLIT:-}
OUTPUT_DIR=${OUTPUT_DIR:-results/emps_${MODE}_${SLURM_JOB_ID}}
ECMA_CHECKPOINT=${ECMA_CHECKPOINT:-}
PROPOSAL_TOPK=${PROPOSAL_TOPK:-1}
PROPOSAL_BOX_SIZE=${PROPOSAL_BOX_SIZE:-0.08}
PROPOSAL_SCORE_THRESHOLD=${PROPOSAL_SCORE_THRESHOLD:--1.0}
PROPOSAL_NMS_IOU=${PROPOSAL_NMS_IOU:-1.0}
STRUCTURE_CATEGORY=${STRUCTURE_CATEGORY:-multiphase}
STRUCTURE_GRID_SIDE=${STRUCTURE_GRID_SIDE:-3}
STRUCTURE_MAX_REGIONS=${STRUCTURE_MAX_REGIONS:-8}
STRUCTURE_MIN_AREA_FRACTION=${STRUCTURE_MIN_AREA_FRACTION:-0.002}
INCLUDE_STRUCTURE_PROPOSALS=${INCLUDE_STRUCTURE_PROPOSALS:-0}
CONSENSUS_IOU=${CONSENSUS_IOU:-0.5}
CONSENSUS_MIN_SUPPORT=${CONSENSUS_MIN_SUPPORT:-1}
CONSENSUS_SCORE_THRESHOLD=${CONSENSUS_SCORE_THRESHOLD:-0.0}
CONSENSUS_MIN_AREA_FRACTION=${CONSENSUS_MIN_AREA_FRACTION:-0.0001}
CONSENSUS_MAX_AREA_FRACTION=${CONSENSUS_MAX_AREA_FRACTION:-0.35}

PYTHONPATH=.:sam3 "$PY" scripts/run_emps_baseline.py \
  --manifest "$MANIFEST" \
  --checkpoint checkpoints/sam3/sam3.pt \
  --output-dir "$OUTPUT_DIR" \
  --mode "$MODE" \
  --prompt "$PROMPT" \
  ${MATERIAL_CONCEPT:+--material-concept "$MATERIAL_CONCEPT"} \
  --prompt-variant "$PROMPT_VARIANT" \
  ${ENSEMBLE_PROMPTS:+--ensemble-prompts "$ENSEMBLE_PROMPTS"} \
  ${LLM_MANIFEST:+--llm-manifest "$LLM_MANIFEST"} \
  --threshold "$THRESHOLD" \
  --max-samples "$MAX_SAMPLES" \
  ${SPLIT:+--split "$SPLIT"} \
  --proposal-topk "$PROPOSAL_TOPK" \
  --proposal-box-size "$PROPOSAL_BOX_SIZE" \
  --proposal-score-threshold "$PROPOSAL_SCORE_THRESHOLD" \
  --proposal-nms-iou "$PROPOSAL_NMS_IOU" \
  --structure-category "$STRUCTURE_CATEGORY" \
  --structure-grid-side "$STRUCTURE_GRID_SIDE" \
  --structure-max-regions "$STRUCTURE_MAX_REGIONS" \
  --structure-min-area-fraction "$STRUCTURE_MIN_AREA_FRACTION" \
  --consensus-iou "$CONSENSUS_IOU" \
  --consensus-min-support "$CONSENSUS_MIN_SUPPORT" \
  --consensus-score-threshold "$CONSENSUS_SCORE_THRESHOLD" \
  --consensus-min-area-fraction "$CONSENSUS_MIN_AREA_FRACTION" \
  --consensus-max-area-fraction "$CONSENSUS_MAX_AREA_FRACTION" \
  ${INCLUDE_STRUCTURE_PROPOSALS:+$( [ "$INCLUDE_STRUCTURE_PROPOSALS" = 1 ] && echo --include-structure-proposals )} \
  ${ECMA_CHECKPOINT:+--ecma-checkpoint "$ECMA_CHECKPOINT"}
