# MatSAM3

Diagnostic-driven adaptation of SAM3 for promptable concept segmentation in
materials micrographs.

MatSAM3 separates two failure modes that ordinary segmentation benchmarks mix
together:

1. **terminology grounding** — whether a scientific phase name activates the
   correct visual concept; and
2. **mask capacity** — whether SAM3 can delineate the phase once its location
   or appearance is known.

## Method

![Proposed MatSAM3 architecture. MatSciBERT and Qwen2.5-VL feed a gated semantic adapter, followed by frozen SAM3, prototype retrieval and boundary refinement.](figures/MatSAM3_architecture.png)

[Vector PDF](figures/MatSAM3_architecture.pdf) · [Editable SVG](figures/MatSAM3_architecture.svg) · [Drawing script](figures/architecture.py)

**Proposed architecture.** MatSciBERT encodes the phase name. Qwen2.5-VL
takes the same name and the micrograph and describes visible features.
For example, a carbide dilution band might appear as a jagged gray rim
around a bright grain. The wording, microstructures and masks in the diagram
are illustrations. The full pipeline has yet to be evaluated.

| Module | Role | Current status |
| --- | --- | --- |
| **01 · MSA** — Materials Semantic Adapter | Gate the projected material embedding and add it to the SAM3 text tokens for the visual description. | [Adapter](matsam3/semantic_adapter.py) implemented separately. MatSciBERT integration proposed. |
| **02 · PCR** — Prototype-based Concept Retrieval | Use a confident region as a prototype to find similar regions in the dense image features and prompt SAM3 again. | [Exemplar-based proposal code](matsam3/prototype_prompt.py) exists. Automatic seed selection proposed. |
| **03 · MAR** — Morphology-aware Refinement | Refine thin boundaries where a coarse mask misses the contour. | Proposed for boundary-like phases. |

<details>
<summary>Existing frozen-SAM3 workflow and Aachen example</summary>

![Aachen micrograph encoded by frozen SAM3 with separate text and box inputs, followed by a schematic of the proposed gated adapter](figures/MatSAM3_visual.png)

**Top · Frozen SAM3.** The two paths show separate runs on Aachen IMG_00001.
Dashed yellow contours trace the annotation. The text run gives an empty
mask (upper right). The visual prompt recovers part of the phase in turquoise
(lower right). The box illustrates the reference extent. The overlays use
archived previews and the feature grids are schematic.

**Bottom · Proposed integration.** A material embedding feeds a projection
and a sigmoid gate. Their elementwise product is added to each valid text
token before SAM3 inference. The [adapter](matsam3/semantic_adapter.py)
is implemented separately. The predictions above use the original model.

[PDF](figures/MatSAM3_visual.pdf) · [Editable SVG](figures/MatSAM3_visual.svg) · [Labeled version](figures/MatSAM3_method.pdf) · [Baseline inference](scripts/run_emps_baseline.py)

</details>

## Microscopy segmentation

![Aachen IMG_00001 with its annotation and five segmentation outputs](figures/Aachen_comparison.png)

**Aachen · IMG_00001.** White pixels mark foreground. The box and visual
prompts recover much of the elongated region but miss the small detached
region above it. The prototype prediction includes scattered regions
outside the annotation. Text and ECMA show no visible foreground.

These are archived previews from separate runs with different prompt inputs.
The SAM2-style box uses SAM3’s interactive predictor. Box and exemplar modes
can use annotation-derived guidance, so this example illustrates behavior
under different inputs rather than a controlled ranking.

<details>
<summary>MetalDAM · When predictions cover almost none or all of the image</summary>

![MetalDAM micrograph 39 with the austenite label and three nearly uniform predictions](figures/MetalDAM_comparison.png)

**Micrograph 39.** Percentages give the fraction of foreground pixels in
each mask, not IoU. The fixed prompt gives an empty mask, the VLM ensemble
covers 99.72% of the field, and the box prediction covers the entire field.
The reference shows austenite (class 1) over the same 1,024 × 703 pixels.
The instrument footer is outside the labeled region.

</details>

## Quantitative results

These pilot experiments evaluate **frozen SAM3**. The proposed materials
adapter and morphology refiner have not been evaluated in these runs.

[Four quantitative figures (PDF)](figures/MatSAM3_figures.pdf) · [Figures and data](figures/README.md) · [Experiment notes](results/MILESTONE_0_DECISION.md)

### How well does a box identify the rest of the phase?

For reprecipitated carbide, the highest-scoring mask reached **0.7903 IoU**
against the boxed particle and **0.1348 IoU** against all particles of that
class in the crop. For dilution bands, even selecting the best candidate
using the reference mask yielded only **0.5490 local IoU**.

![Local and full-class IoU for each Ni–WC parent image under a ground-truth box prompt](figures/Fig3_box_diagnostic.png)

Each box encloses the largest annotated component. The four parent images
contribute equally to the mean. The 45 overlapping crops per target come
from those four images, so the results are exploratory. Both the box and
the best-candidate score use ground truth.

### When do visual descriptions help?

On MetalDAM austenite, visual descriptions improved mean IoU by **0.1749**
over scientific names. Even the best description per image fell **0.1926**
below the baseline that labels every pixel as foreground.

![Paired prompt differences and comparison with an all-foreground mask, with bootstrap intervals](figures/Fig1_prompt_effects.png)

<details>
<summary>See the exact prompts and their scores on Ni–WC</summary>

For each target, only one of the three visual descriptions produced
nonzero overlap at a score threshold of 0.1. Each column represents a
parent image, with IoU averaged across its crops.

![Prompt wording and mean IoU by parent image for two carbide targets](figures/Fig2_prompt_sensitivity.png)

</details>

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

| Concept | Best visual IoU per parent | Best boxed-component IoU | Diagnosis |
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
