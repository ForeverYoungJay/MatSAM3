# Ni-WC external terminology benchmark: dataset audit

- Source: Zenodo record `10.5281/zenodo.17315241`, CC BY 4.0.
- Files: 405 image/mask pairs, 512 x 512 BMP.
- Provenance: four parent SEM-BSE images at 600x, 700x, 800x, and 1000x.
- Dependence: 45 overlapping crops (50% overlap), each repeated with nine augmentations.
- Integration rule: retain only `HorizontalFlip`, yielding 45 distinct fields of view.
- Statistical rule: average crops within each parent image and bootstrap four parent-image pairs.
- Evidence level: small-sample external pilot. The 45 crops and 405 augmentations must not be
  reported as independent specimens.

## Raw mask values

| Raw value | Class |
|---:|---|
| 1 | matrix |
| 2 | porosity |
| 3 | carbide particle |
| 4 | dilution band |
| 5 | reprecipitated carbide |

The mapping follows the paper's five-class order. Its MMSegmentation pipeline uses
`reduce_zero_label=True`, which converts these stored values to zero-indexed class IDs;
the paper explicitly identifies porosity as index 1 after conversion.
