# Ni-WC reprecipitated-carbide GT-box oracle

The tight box of the largest target component was supplied as one positive
visual exemplar. Values are averaged within each of four parent SEM images
before aggregation.

| Metric | Mean | Parent-image bootstrap 95% CI |
|---|---:|---:|
| Thresholded full-class union IoU | 0.3156 | [0.2992, 0.3432] |
| Top-1 full-class IoU | 0.1348 | [0.0961, 0.1763] |
| Top-1 boxed-component IoU | 0.7903 | [0.7350, 0.8309] |
| Best boxed-component IoU | 0.7985 | [0.7368, 0.8375] |

Interpretation: SAM3 can delineate a localized compact carbide instance, but
does not retrieve the full class reliably. The dominant bottleneck is semantic
grounding/concept retrieval.
