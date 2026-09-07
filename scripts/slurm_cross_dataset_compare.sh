#!/bin/bash -l
#SBATCH --partition=gpu
#SBATCH --ntasks=1
#SBATCH --constraint=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=18
#SBATCH --mem=125000
#SBATCH --time=04:00:00
#SBATCH --job-name=matsam3-xdataset
#SBATCH --output=/raven/u/jiya/projects/matsam3-vl/logs/%x-%j.out
#SBATCH --error=/raven/u/jiya/projects/matsam3-vl/logs/%x-%j.err

set -euo pipefail
cd /raven/u/jiya/projects/matsam3-vl
PY=/raven/u/jiya/conda-envs/topometa-sam2/bin/python
STAMP=${SLURM_JOB_ID}
MAX_SAMPLES=${MAX_SAMPLES:-50}
THRESHOLD=${THRESHOLD:-0.3}
ROOT=${OUTPUT_ROOT:-results/cross_dataset_${STAMP}}
mkdir -p "$ROOT"

declare -A MANIFESTS=(
  [aachen]=data/manifests/aachen_image.jsonl
  [metaldam]=data/manifests/metaldam_austenite.jsonl
  [emps]=data/manifests/emps.jsonl
)

declare -A LLM_MANIFESTS=(
  [aachen]=data/manifests/aachen_llm_50_v2.jsonl
  [metaldam]=data/manifests/metaldam_austenite_llm_full_v2.jsonl
  [emps]=data/manifests/emps_llm_50_v2.jsonl
)

declare -A FIXED_PROMPTS=(
  [aachen]=martensite
  [metaldam]=austenite
  [emps]=particle
)

for name in aachen metaldam emps; do
  manifest=${MANIFESTS[$name]}
  [[ -f "$manifest" ]] || { echo "skip missing $manifest"; continue; }
  llm=${LLM_MANIFESTS[$name]}
  [[ -f "$llm" ]] || { echo "missing LLM manifest $llm"; exit 2; }
  for method in fixed llm structure hybrid; do
    out="$ROOT/${name}_${method}"
    mode=text
    [[ "$method" == structure ]] && mode=structure-ensemble
    args=(--manifest "$manifest" --checkpoint checkpoints/sam3/sam3.pt
          --output-dir "$out" --mode "$mode" --threshold "$THRESHOLD"
          --max-samples "$MAX_SAMPLES" --structure-category multiphase
          --structure-grid-side 3 --structure-max-regions 8
          --consensus-iou 0.5 --consensus-min-support 1
          --consensus-min-area-fraction 0.0001 --consensus-max-area-fraction 0.35)
    [[ "$method" == fixed ]] && args+=(--prompt "${FIXED_PROMPTS[$name]}")
    [[ "$method" == llm || "$method" == hybrid ]] && args+=(--llm-manifest "$llm")
    [[ "$method" == hybrid ]] && args+=(--include-structure-proposals)
    [[ "$method" == structure || "$method" == hybrid ]] && args+=(--consensus-min-support 2 --consensus-score-threshold 0.6)
    PYTHONPATH=.:sam3 "$PY" scripts/run_emps_baseline.py "${args[@]}"
  done
done

"$PY" scripts/summarize_cross_dataset.py "$ROOT"
