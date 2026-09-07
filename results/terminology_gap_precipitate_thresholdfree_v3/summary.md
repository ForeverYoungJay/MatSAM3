# SAM3 terminology-gap pilot

**Decision: NOT YET SUPPORTED**

| Paired samples | Scientific IoU | Visual IoU | Gap | Bootstrap 95% CI |
|---:|---:|---:|---:|---:|
| 17 | 0.0000 | 0.0000 | 0.0000 | [0.0000, 0.0000] |

## Trivial-mask quality guard

| Best visual IoU | All-foreground IoU | Improvement | Bootstrap 95% CI |
|---:|---:|---:|---:|
| 0.0000 | 0.0061 | -0.0061 | [-0.0103, -0.0030] |

The decision rule is deliberately strict: the sample-level paired bootstrap interval for visual-minus-scientific IoU must be entirely above zero.

## Prompt-family robustness

| Concept | Family | N prompts | Mean IoU | Within-image prompt SD |
|---|---|---:|---:|---:|
| precipitate | scientific | 3 | 0.0000 | 0.0000 |
| precipitate | visual | 3 | 0.0000 | 0.0000 |
