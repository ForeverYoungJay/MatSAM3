# SAM3 terminology-gap pilot

**Decision: SUPPORTED**

| Paired samples | Scientific IoU | Visual IoU | Gap | Bootstrap 95% CI |
|---:|---:|---:|---:|---:|
| 42 | 0.0000 | 0.1749 | 0.1749 | [0.1256, 0.2256] |

The decision rule is deliberately strict: the sample-level paired bootstrap interval for visual-minus-scientific IoU must be entirely above zero.

## Prompt-family robustness

| Concept | Family | N prompts | Mean IoU | Within-image prompt SD |
|---|---|---:|---:|---:|
| austenite | scientific | 3 | 0.0000 | 0.0000 |
| austenite | visual | 3 | 0.1749 | 0.1569 |
