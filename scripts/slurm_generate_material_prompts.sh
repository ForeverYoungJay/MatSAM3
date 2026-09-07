#!/bin/bash -l
#SBATCH --partition=gpu
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=90000
#SBATCH --time=01:00:00
#SBATCH --job-name=material-vlm
#SBATCH --output=/raven/u/jiya/projects/matsam3-vl/logs/%x-%j.out
#SBATCH --error=/raven/u/jiya/projects/matsam3-vl/logs/%x-%j.err
set -euxo pipefail
cd /raven/u/jiya/projects/matsam3-vl
PY=/raven/u/jiya/conda-envs/topometa-sam2/bin/python
PYTHONPATH=.:sam3 "$PY" scripts/generate_material_prompts.py \
  --manifest "${MANIFEST:-data/manifests/metaldam_austenite.jsonl}" \
  --output "${OUTPUT:-data/manifests/metaldam_austenite_llm.jsonl}" \
  --model "${MODEL:-Qwen/Qwen2.5-VL-3B-Instruct}" \
  --max-samples "${MAX_SAMPLES:-4}"
