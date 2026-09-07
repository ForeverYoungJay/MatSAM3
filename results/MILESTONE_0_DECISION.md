# Milestone 0 decision: terminology–visual grounding gap

Date: 2026-09-04

Execution host: Raven A100

Checkpoint: `checkpoints/sam3/sam3.pt`

Dataset: MetalDAM, 42 images

Inference threshold: 0.1

## Pre-registered decision rule

Proceed to residual-adapter training only when both conditions hold:

1. the 95% paired bootstrap confidence interval for visual-prompt IoU minus
   scientific-term IoU is entirely above zero; and
2. the best visual prompt beats an all-foreground trivial mask, again with a
   95% paired bootstrap confidence interval entirely above zero.

At least 10 positive paired images are required.

## Results

| Pilot | Positive images | Scientific mean IoU | Visual mean IoU | Gap 95% CI | Best visual IoU | All-foreground IoU | Quality improvement 95% CI | Decision |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Austenite | 42 | 0.0000 | 0.1749 | [0.1256, 0.2256] | 0.3610 | 0.5536 | [-0.2713, -0.1174] | Fail quality guard |
| Precipitate, descriptive v1 | 17 | 0.00421 | 0.00030 | [-0.00683, -0.00163] | 0.00089 | 0.00606 | [-0.00957, -0.00193] | Fail |
| Precipitate, short noun phrases v2 | 17 | 0.0000 | 0.0000 | [0.0000, 0.0000] | 0.0000 | 0.00606 | [-0.01028, -0.00298] | Fail |

## Interpretation

The austenite result contains a response gap, but not useful segmentation:
many visual prompts produce nearly full-frame masks. The apparent gain is
therefore not evidence that visual terminology correctly grounds austenite.

Precipitate is a stronger test because it occupies only about 0.6% of a
positive image. Neither long descriptive prompts nor SAM3-style short noun
phrases establish the proposed visual-over-scientific gap. The short-phrase
test produces no masks at threshold 0.1 for either prompt family.

## Decision

**Milestone 0 does not pass on MetalDAM. Do not begin adapter training from
these prompts and labels.** Doing so would test whether a learned module can
force SAM3 to fit MetalDAM, not whether it repairs an independently observed
terminology-to-visual grounding gap.

The next admissible experiment is a threshold-free diagnostic that records
maximum concept presence score and top-ranked mask IoU for every prompt. If
that also lacks a visual-over-scientific separation, the hypothesis should be
tested on a dataset with explicit named phase annotations (for example,
gamma-prime versus gamma-double-prime) or rejected in its current form.

## Threshold-free diagnostic

The diagnostic retained all 200 SAM3 queries per prompt before applying the
0.1 operating threshold. It confirms that thresholding is not hiding the
proposed effect:

| Diagnostic | Scientific | Visual | Visual minus scientific, 95% CI |
|---|---:|---:|---:|
| Mean maximum presence score | 0.04001 | 0.00271 | [-0.04541, -0.03029] |
| Mean top-1 mask IoU | 0.00528 | 0.00455 | [-0.00149, -0.00009] |

Both differences favor the scientific terms, although neither prompt family
segments precipitates usefully. The next experiment must therefore change the
evidence base, not tune the adapter: obtain a named-phase dataset on which a
human visual phrase already gives SAM3 a reproducible advantage.

## Raven jobs

- `29925580`: austenite, 42 images, completed
- `29925617`: precipitate descriptive v1, 17 positive images, completed
- `29925658`: precipitate short noun phrases v2, 17 positive images, completed
- `29925730`: threshold-free precipitate diagnostic, 17 positive images, completed

## External named-phase pilot: Ni-WC SEM

The follow-up used the CC BY 4.0 dataset at
<https://doi.org/10.5281/zenodo.17315241>. Its 405 released pairs are not 405
independent observations: they derive from four parent SEM images, 45
overlapping crops, and nine augmentations per crop. We retained one
augmentation for each crop and aggregated results at the parent-image level.

| Concept | Independent parent images | Scientific IoU | Visual IoU | Gap 95% CI | Best visual vs all-foreground 95% CI | Threshold decision |
|---|---:|---:|---:|---:|---:|---|
| Carbide dilution band | 4 | 0.0280 | 0.0702 | [0.0186, 0.0658] | [0.0610, 0.1189] | Exploratory pass |
| Reprecipitated carbide | 4 | 0.0362 | 0.0237 | [-0.0203, -0.0057] | [-0.0969, -0.0428] | Fail |

For dilution band, all four parent images have a positive average gap. The
useful response is nevertheless concentrated in one visual phrase (`jagged
gray halo surrounding large white regions`); the other two visual phrases
produce no masks at threshold 0.1. The threshold-free top-1 gap is +0.1172,
but its four-image bootstrap interval crosses zero, [-0.0084, 0.2774]. Prompt
robustness is therefore still weak.

This is a candidate signal, not confirmation of Milestone 0. It does not meet
the original minimum of ten independent units, and the four magnifications may
not represent independent physical specimens. Adapter training should remain
an exploratory engineering run until an unaugmented dataset with at least ten
independent images/specimens confirms the dilution-band result.

- `29926447`: dilution band, completed
- `29926448`: reprecipitated carbide, completed

## Oracle visual-exemplar box diagnostic

For each crop, the tight box of the largest GT connected component was supplied
as one positive geometric/visual exemplar. `best component IoU` selects the
best returned candidate against that boxed component and therefore estimates
local mask capacity separately from whole-image concept retrieval.

| Concept | Thresholded full-class union IoU | Top-1 full-class IoU | Top-1 boxed-component IoU | Best boxed-component IoU |
|---|---:|---:|---:|---:|
| Carbide dilution band | 0.2159 | 0.3822 | 0.4666 | 0.5490 |
| Reprecipitated carbide | 0.3156 | 0.1348 | 0.7903 | 0.7985 |

The results separate two failure modes:

- Reprecipitated carbide has strong local mask capacity (0.7985) but poor
  whole-class retrieval. Its primary bottleneck is semantic/concept grounding,
  so a Semantic Adapter and exemplar retrieval are justified.
- Dilution band remains only moderate even with GT localization (0.5490). It
  needs both semantic alignment and a boundary/morphology-aware mask refiner.

The original claim that SAM3's mask capability is already sufficient is valid
for compact reprecipitated carbide instances, but not for thin dilution bands.
The revised MatSAM3 architecture should therefore use a shared Semantic
Adapter plus a conditional morphology refiner for boundary-like phases.

- `29926896`: dilution-band GT-box oracle, completed
- `29926897`: reprecipitated-carbide GT-box oracle, completed
