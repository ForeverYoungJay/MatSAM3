# MatSAM3 | Figure plan and manuscript legends

## Proposed MatSAM3 method

![Phase encoding and image-conditioned visual description fused by a gated semantic adapter](MatSAM3_method.png)

[PDF](MatSAM3_method.pdf) · [SVG](MatSAM3_method.svg) · [Source](method.py)

Run `python figures/method.py --export` with NumPy, Matplotlib and Pillow.
The purple path pools MatSciBERT token embeddings for the phase name.
The green path uses Qwen2.5-VL to describe the target in the micrograph,
then encodes that description with SAM3. The projected material vector
is gated and added to the valid text tokens. The lower path supplies
image features to frozen SAM3. The input, detail and overlays use the archived Aachen IMG_00001 comparison.
The target follows the project label in `scripts/prepare_aachen_masks.py`.
Yellow shows the reference annotation and turquoise shows the SAM3 visual-prompt
baseline. The token grids and example wording are illustrative. No output from
the proposed combined model is shown.

## Qualitative examples and method

[Aachen comparison (PDF)](Aachen_comparison.pdf) · [MetalDAM comparison (PDF)](MetalDAM_comparison.pdf)

[Visual overview](MatSAM3_visual.png) · [PDF](MatSAM3_visual.pdf) · [SVG](MatSAM3_visual.svg)

Run `python figures/baseline.py --export` to regenerate the historical baseline diagram from the tracked Aachen montage. The foreground outlines and masks are display overlays derived from the archived panels at half intensity. The box illustrates the annotation extent. Token grids, network widths and colors are schematic. The dashed section depicts a proposed integration, with no adapter predictions shown.

[showcase.py](showcase.py) also draws the two comparison panels. The comparisons require the local archived inputs in `preview/` and `compare/`, excluded from Git. The Aachen prediction panels come from a JPEG montage and are for visual inspection only. The MetalDAM panel uses the original binary predictions and the class-1 reference. Its percentages measure foreground area over the annotated field.

## Quantitative figures

| Figure | Vector | Plot data |
|---|---|---|
| [1 · Prompt effects](Fig1_prompt_effects.png) | [SVG](Fig1_prompt_effects.svg) | [CSV](fig1_units.csv) |
| [2 · Prompt sensitivity](Fig2_prompt_sensitivity.png) | [SVG](Fig2_prompt_sensitivity.svg) | [CSV](fig2_prompts.csv) |
| [3 · Box diagnostic](Fig3_box_diagnostic.png) | [SVG](Fig3_box_diagnostic.svg) | [CSV](fig3_oracle.csv) |
| [S1 · Threshold-free top-1 masks](FigS1_top1.png) | [SVG](FigS1_top1.svg) | [CSV](figS1_top1.csv) |

[Download the four figures as a single PDF](MatSAM3_figures.pdf)

## 论文配图安排

本组编号用于诊断实验部分。建议以“材料术语、定位与轮廓分割分别在哪里失败”为主线。每张主图回答一个问题，补图检验排名最高的候选掩膜是否也呈现相同现象。若改为方法论文，建议在这组结果之前加入任务示例和模型结构，随后补全以下证据。

| 拟补图 | 建议内容 | 所需证据 |
|---|---|---|
| 任务与定性对照 | 同一视场依次放原图、专家标注、术语预测、视觉描述预测、真实框预测。保留原始比例尺，放大细带与颗粒边界 | 两类 Ni–WC 对应样本的原始图、标注和逐提示预测，注明样本选择规则 |
| 方法结构 | 区分冻结的 SAM3、可训练语义残差、形貌细化和只在评估时使用的真实框 | 适配器接入后的实际数据流，细化模块的实现与触发规则 |
| 方法比较与消融 | 同一测试集对照冻结模型、仅适配器、仅细化、完整模型。逐试样报告全类 IoU 与边界 F1 | 独立划分、相同提示预算、边界容差与多次训练记录 |
| 外部验证 | 按数据来源、目标形貌分层，展示泛化与失败案例 | 未参与调参的独立试样，核对母图与物理试样映射 |

## Manuscript legends

**Figure 1 | Visual descriptions improve overlap for some targets but can still underperform an all-foreground mask.** a, Mean intersection over union (IoU) across three visual descriptions minus mean IoU across three scientific prompts. b, The highest visual-prompt IoU within each evaluation unit minus the IoU obtained by predicting every pixel as foreground. This comparison uses the reference mask to select the best prompt separately for each unit and is therefore optimistic. Masks were evaluated at a score threshold of 0.1. MetalDAM included 42 austenite images and 17 precipitate-positive images evaluated with both descriptive (v1) and short (v2) prompts. Each Ni–WC target included 45 crops from four parent images. Prompt scores were averaged over crops within each parent before selecting the best prompt. Diamonds and horizontal lines show equally weighted means and paired percentile bootstrap 95% intervals (5,000 resamples of images or parents, seed 2026). Narrow intervals can lie inside the markers. Open circles show individual Ni–WC parents, offset vertically for visibility. Four parents provide exploratory evidence only.

**Figure 2 | Ni–WC segmentation depends on individual prompt wording.** Each cell gives the mean IoU of the predicted mask union at a score threshold of 0.1 across crops from one parent image for carbide dilution bands (a) or reprecipitated carbides (b). Each panel covers 45 overlapping crops from the same four parent images. Rows reproduce the exact prompts. Only one of three formulations in each family achieved nonzero overlap for each target. Zero indicates zero overlap and does not by itself distinguish an empty prediction from a misplaced mask.

**Figure 3 | Local delineation and full-class coverage under a ground-truth box prompt.** A tight positive box enclosed the largest annotated connected component in each crop. Circles and diamonds show IoU against this component for the highest-scoring candidate and the candidate with the highest reference IoU, respectively. Squares and triangles show IoU against all annotated pixels of the class in the crop for the highest-scoring candidate and the union of candidates scoring at least 0.1. Each row averages the crops of one parent image. The shaded row weights the four parents equally (45 crops per target). The highest-scoring mask for reprecipitated carbides (b) reached 0.790 local IoU and 0.135 full-class IoU. For dilution bands (a), even reference-guided candidate selection yielded 0.549 mean local IoU. Both localization and best-candidate selection use ground truth. These results cannot estimate autonomous segmentation performance.

**Supplementary Figure S1 | Top-ranked masks before score filtering.** Each point compares mean top-ranked mask IoU across three scientific and three visual prompts for one MetalDAM image (a, 17 precipitate-positive images, v3 run) or one Ni–WC parent (b,c, four parents per target). Symbols identify the same parents in b and c. The dashed diagonal denotes equal IoU. Values below the axes report mean visual minus scientific IoU. Panel a uses a finer scale, and near-zero observations overlap. In b, SEM1000 contributes the largest positive difference. The comparison changes both score filtering and mask aggregation relative to Figure 1.

## Reproduction and provenance

The included CSV files contain the plotted values. To regenerate the figures with [draw.py](draw.py), first restore the original evaluation outputs under `results/` (per-prompt or per-sample CSVs and summary JSON files are excluded from Git). Run from the repository using Python 3.12 with matplotlib, numpy, pandas and Pillow. Arial was used for the original export. The local SciPilot scripts enable additional layout checks when installed.

```sh
python figures/draw.py
python figures/draw.py --export
```

The first command writes previews, unit-level CSVs and grayscale checks. The second also exports individual 183 mm PDF, editable SVG and 600 dpi PNG files. The combined PDF is a reading copy. Figure 1 uses the five thresholded prompt runs, Figure 2 the two Ni–WC text runs, Figure 3 the two oracle runs, and S1 the v3 and Ni–WC text runs. The script reads results/*/per_prompt.csv or per_sample.csv and cross-checks the primary estimates against summary.json. No inference was rerun. Ni–WC data source as recorded by the project, [Zenodo 17315241](https://doi.org/10.5281/zenodo.17315241), CC BY 4.0. Parent IDs do not establish physically independent specimens.

The austenite quality interval recomputed from the CSV is [−0.2714, −0.1177]. The milestone note lists [−0.2713, −0.1174]. The archived austenite JSON lacks a quality interval. Figure 1 consistently uses the same resampling procedure for all rows. No significance tests or multiplicity corrections were applied. The font checker flagged possible missing fonts. Direct inspection found embedded TrueType streams for all PDF fonts (qa/fonts.txt).
