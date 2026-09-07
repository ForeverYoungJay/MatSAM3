#!/bin/bash -l
# Submit from raven2 login node: sbatch scripts/slurm_import_check.sh
# This checks the upstream import on a real A100 node without downloading a checkpoint.
#SBATCH --partition=gpudev
#SBATCH --ntasks=1
#SBATCH --constraint=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=18
#SBATCH --mem=125000
#SBATCH --time=00:10:00
#SBATCH --job-name=matsam3-import
#SBATCH --output=/raven/u/jiya/projects/matsam3-vl/logs/%x-%j.out
#SBATCH --error=/raven/u/jiya/projects/matsam3-vl/logs/%x-%j.err

set -euxo pipefail
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
mkdir -p logs
PY=/raven/u/jiya/conda-envs/topometa-sam2/bin/python
echo "host=$(hostname)"
$PY -c 'import sys; print("python", sys.executable); print(sys.version)'
$PY - <<'PY'
import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
print("gpu", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")
PY
PYTHONPATH=. $PY scripts/smoke_ecma.py
PYTHONPATH=sam3 $PY - <<'PY'
import sam3
from sam3.model_builder import build_sam3_image_model
print("upstream sam3 import ok", sam3.__file__)
print("builder symbol ok", build_sam3_image_model)
ckpt = "/raven/u/jiya/projects/matsam3-vl/checkpoints/sam3/sam3.pt"
import os
if os.path.exists(ckpt):
    print("building SAM3 image model from checkpoint")
    model = build_sam3_image_model(
        checkpoint_path=ckpt,
        load_from_HF=False,
        device="cuda",
        eval_mode=True,
        compile=False,
    )
    print("SAM3 checkpoint build ok", type(model).__name__)
else:
    print("checkpoint absent; import-only check")
PY
