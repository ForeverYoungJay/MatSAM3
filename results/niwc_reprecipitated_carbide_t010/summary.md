# SAM3 terminology-gap pilot

**Decision: NOT YET SUPPORTED**

| Paired samples | Scientific IoU | Visual IoU | Gap | Bootstrap 95% CI |
|---:|---:|---:|---:|---:|
| 4 | 0.0362 | 0.0237 | -0.0126 | [-0.0203, -0.0057] |

## Threshold-free top-1 diagnostic

| Independent units | Scientific top-1 IoU | Visual top-1 IoU | Gap | Bootstrap 95% CI |
|---:|---:|---:|---:|---:|
| 4 | 0.0965 | 0.0813 | -0.0152 | [-0.0489, 0.0186] |

## Trivial-mask quality guard

| Best visual IoU | All-foreground IoU | Improvement | Bootstrap 95% CI |
|---:|---:|---:|---:|
| 0.0710 | 0.1409 | -0.0698 | [-0.0969, -0.0428] |

The decision rule is deliberately strict: the sample-level paired bootstrap interval for visual-minus-scientific IoU must be entirely above zero.

## Prompt-family robustness

| Concept | Family | N prompts | Mean IoU | Within-image prompt SD |
|---|---|---:|---:|---:|
| reprecipitated-carbide | scientific | 3 | 0.0348 | 0.0493 |
| reprecipitated-carbide | visual | 3 | 0.0231 | 0.0326 |
