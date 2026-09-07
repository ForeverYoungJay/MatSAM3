# MatSAM3

Diagnostic-driven adaptation of SAM3 for promptable concept segmentation in
materials micrographs.

MatSAM3 separates two failure modes that ordinary segmentation benchmarks mix
together:

1. **terminology grounding** — whether a scientific phase name activates the
   correct visual concept; and
2. **mask capacity** — whether SAM3 can delineate the phase once its location
   or appearance is known.

The current evidence supports a shared Materials Semantic Adapter, followed by
a conditional morphology-aware refiner for thin boundary phases. Compact
reprecipitated-carbide instances reach a GT-box oracle IoU of 0.7985, whereas
thin carbide dilution bands reach only 0.5490.

## Milestone 0: terminology-gap benchmark

The concept dictionary stores scientific terms and matched observable visual
descriptions. The benchmark evaluates both prompt families on every image and
reports paired visual-minus-scientific IoU with an independent-unit bootstrap:

```bash
PYTHONPATH=.:sam3 python scripts/eval_terminology_gap.py \
  --manifest data/manifests/metaldam_austenite.jsonl \
  --concepts configs/materials_concepts.yaml \
  --checkpoint checkpoints/sam3/sam3.pt \
  --output-dir results/terminology_gap_austenite \
  --split val
```

For overlapping crops, pass `--resampling-unit specimen_id` so augmented fields
of view are not counted as independent observations. The benchmark also
reports an all-foreground quality guard and threshold-free top-1 diagnostics.

## Oracle mask-capacity diagnostic

Use a GT-derived positive exemplar box to separate local mask quality from
whole-image concept retrieval:

```bash
PYTHONPATH=.:sam3 python scripts/eval_oracle_box.py \
  --manifest data/manifests/niwc_dilution-band.jsonl \
  --checkpoint checkpoints/sam3/sam3.pt \
  --output-dir results/niwc_dilution_band_oracle
```

| Concept | Visual-text IoU | Best boxed-component IoU | Diagnosis |
|---|---:|---:|---|
| Carbide dilution band | 0.2105 | 0.5490 | grounding and boundary-mask bottlenecks |
| Reprecipitated carbide | 0.0710 | 0.7985 | primarily grounding/retrieval bottleneck |

Full decision notes are in
[`results/MILESTONE_0_DECISION.md`](results/MILESTONE_0_DECISION.md).

## Current modules

The repository currently contains:

1. frozen-backbone SAM3 interfaces and baselines;
2. scientific-term versus visual-description benchmarking;
3. a shape-safe gated `MaterialsSemanticAdapter`;
4. visual-exemplar and GT-box oracle diagnostics;
5. dataset conversion with provenance and independence metadata;
6. historical ECMA, prototype, consensus, and structure-prompt ablations.

The current MatSAM-inspired extension adds a fifth, training-free proposal
channel: Canny/OTSU structure-aware regions plus a small recovery grid can be
fused with LLM text prompts.  This is available as `--mode structure-ensemble`
or by adding `--include-structure-proposals` to the normal `text` mode.

The adapter is not yet wired into the default SAM3 inference path. The next
milestone is a frozen-SAM3 adapter experiment on the compact
reprecipitated-carbide class.

## Layout

```text
configs/       experiment YAML files
data/          manifest specifications and conversion tools
matsam3/       project modules
scripts/       smoke tests and training entry points
sam3/          upstream SAM3 checkout (not vendored)
```

## Data and upstream code

SAM3 checkpoints, the upstream SAM3 checkout, and third-party datasets are not
committed. Dataset manifests are generated locally because they contain
machine-specific absolute paths. See [`data/MANIFEST.md`](data/MANIFEST.md) and
[`scripts/convert_datasets.py`](scripts/convert_datasets.py).

The Ni-WC pilot uses Zenodo record `10.5281/zenodo.17315241` under CC BY 4.0.
Its 405 released pairs derive from four parent images, 45 overlapping crops,
and nine augmentations; the evaluation retains one augmentation and aggregates
at the parent-image level.

## MatSAM-inspired hybrid inference

On a converted manifest, run the material-LLM visual prompts together with
structure-aware geometric proposals:

```bash
python scripts/run_emps_baseline.py \
  --manifest data/manifests/metaldam_austenite.jsonl \
  --llm-manifest data/manifests/metaldam_austenite_llm_v2.jsonl \
  --checkpoint checkpoints/sam3/sam3.pt \
  --output-dir outputs/metaldam_hybrid \
  --mode text --include-structure-proposals \
  --structure-category multiphase --structure-grid-side 3 \
  --structure-max-regions 8 --max-samples 42
```

The geometric proposals are not treated as labels: their masks are fused with
the LLM prompt ensemble and remain available for later consensus and
materials-level validation.
