# SAM3 terminology-gap pilot

**Decision: SUPPORTED**

| Paired samples | Scientific IoU | Visual IoU | Gap | Bootstrap 95% CI |
|---:|---:|---:|---:|---:|
| 4 | 0.0280 | 0.0702 | 0.0422 | [0.0186, 0.0658] |

## Threshold-free top-1 diagnostic

| Independent units | Scientific top-1 IoU | Visual top-1 IoU | Gap | Bootstrap 95% CI |
|---:|---:|---:|---:|---:|
| 4 | 0.1206 | 0.2378 | 0.1172 | [-0.0084, 0.2774] |

## Trivial-mask quality guard

| Best visual IoU | All-foreground IoU | Improvement | Bootstrap 95% CI |
|---:|---:|---:|---:|
| 0.2105 | 0.1168 | 0.0938 | [0.0610, 0.1189] |

The decision rule is deliberately strict: the sample-level paired bootstrap interval for visual-minus-scientific IoU must be entirely above zero.

## Prompt-family robustness

| Concept | Family | N prompts | Mean IoU | Within-image prompt SD |
|---|---|---:|---:|---:|
| dilution-band | scientific | 3 | 0.0287 | 0.0406 |
| dilution-band | visual | 3 | 0.0696 | 0.0984 |
