# Ni-WC dilution-band GT-box oracle

The tight box of the largest target component was supplied as one positive
visual exemplar. Values are averaged within each of four parent SEM images
before aggregation.

| Metric | Mean | Parent-image bootstrap 95% CI |
|---|---:|---:|
| Thresholded full-class union IoU | 0.2159 | [0.1988, 0.2417] |
| Top-1 full-class IoU | 0.3822 | [0.2721, 0.4604] |
| Top-1 boxed-component IoU | 0.4666 | [0.3466, 0.5619] |
| Best boxed-component IoU | 0.5490 | [0.4740, 0.6240] |

Interpretation: localization improves the result substantially, but the local
mask ceiling remains moderate. Dilution bands need both semantic alignment and
boundary-aware mask refinement.
