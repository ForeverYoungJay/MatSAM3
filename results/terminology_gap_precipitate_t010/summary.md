# SAM3 terminology-gap pilot

**Decision: NOT YET SUPPORTED**

| Paired samples | Scientific IoU | Visual IoU | Gap | Bootstrap 95% CI |
|---:|---:|---:|---:|---:|
| 17 | 0.0042 | 0.0003 | -0.0039 | [-0.0068, -0.0016] |

## Trivial-mask quality guard

| Best visual IoU | All-foreground IoU | Improvement | Bootstrap 95% CI |
|---:|---:|---:|---:|
| 0.0009 | 0.0061 | -0.0052 | [-0.0096, -0.0019] |

The decision rule is deliberately strict: the sample-level paired bootstrap interval for visual-minus-scientific IoU must be entirely above zero.

## Prompt-family robustness

| Concept | Family | N prompts | Mean IoU | Within-image prompt SD |
|---|---|---:|---:|---:|
| precipitate | scientific | 3 | 0.0042 | 0.0024 |
| precipitate | visual | 3 | 0.0003 | 0.0004 |
