# HPatches synthetic RawFeat evaluation

- Protocol: `rawfeat.hpatches.synthetic_raw.v1`
- Pairs per condition: **580**
- Conditions: `clean, ratio1, ratio4, ratio16, ratio64, ratio100`
- RawFeat checkpoint SHA256: `f6510b3c31931462c66cfd849ef082bc902b04ac70f993b26629d09d63336a6b`
- SuperPoint checkpoint SHA256: `52b6708629640ca883673b5d5c097c4ddad37d8048b33f09c8ca0d69db12c40e`
- Full protocol: **True**
- Single-image inference: **True** (`batch_size=1`)
- Visualization count: **96**
- Pair/method rows with homography failure: **2**

## Main H-AUC@5

| condition | RawFeat H-AUC@5 | SuperPoint H-AUC@5 | difference | RawFeat failures | SuperPoint failures |
|---|---:|---:|---:|---:|---:|
| clean | 64.41% | 66.60% | -2.19 pp | 0 | 0 |
| ratio1 | 63.06% | 63.60% | -0.54 pp | 0 | 0 |
| ratio4 | 60.29% | 60.72% | -0.43 pp | 0 | 0 |
| ratio16 | 53.23% | 51.51% | +1.72 pp | 0 | 0 |
| ratio64 | 38.93% | 34.98% | +3.95 pp | 0 | 0 |
| ratio100 | 33.17% | 27.81% | +5.36 pp | 1 | 1 |
| **noisy mean** | **49.73%** | **47.72%** | **+2.01 pp** | — | — |

The noisy mean excludes `clean`; it averages `ratio1`, `ratio4`, `ratio16`, `ratio64`, and `ratio100` equally. H-AUC and threshold success are reported separately.

## Sequence-cluster bootstrap for RawFeat − SuperPoint noisy H-AUC@5

| group | estimate | 95% interval | sequences | positive/negative |
|---|---:|---:|---:|---:|
| all | +2.01 pp | [0.66%, 3.36%] | 116 | 68/48 |
| illumination | +2.87 pp | [1.05%, 4.79%] | 57 | 35/22 |
| viewpoint | +1.18 pp | [-0.79%, 3.20%] | 59 | 33/26 |

Bootstrap seed: `20261007`, iterations: `10000`.

## Runtime and latency

- Total wall-clock: **715.787 s (11.93 min)**; cache generation included: **False**.
- Source: `image_inference.jsonl`; each row is **one actual image inference**; `batch_size=1`; stage: `network_forward_and_full_single_image_pipeline`.
- Network-only forward and the complete single-image pipeline are reported separately. SuperPoint MeanAD/demosaic preprocessing is included in total inference.

| method | condition | images | total mean ms | total median ms | p10 ms | p90 ms | std ms | network mean ms | feature mean ms | images/s | peak allocated MiB | peak reserved MiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RawFeat | clean | 696 | 7.148 | 3.983 | 2.945 | 20.247 | 6.330 | 0.971 | 4.946 | 139.89 | 29.5 | 48.0 |
| RawFeat | ratio1 | 696 | 7.948 | 4.713 | 2.989 | 20.487 | 6.635 | 0.970 | 5.642 | 125.81 | 29.5 | 200.0 |
| RawFeat | ratio100 | 696 | 7.350 | 4.114 | 2.934 | 20.351 | 6.545 | 0.965 | 5.111 | 136.06 | 29.5 | 200.0 |
| RawFeat | ratio16 | 696 | 7.298 | 4.084 | 2.971 | 20.332 | 6.448 | 0.975 | 5.057 | 137.03 | 29.5 | 200.0 |
| RawFeat | ratio4 | 696 | 7.787 | 3.610 | 2.703 | 20.446 | 7.081 | 0.974 | 5.503 | 128.42 | 29.5 | 200.0 |
| RawFeat | ratio64 | 696 | 7.359 | 4.248 | 2.967 | 20.274 | 6.402 | 0.968 | 5.087 | 135.90 | 29.5 | 200.0 |
| SuperPoint | clean | 696 | 46.480 | 43.160 | 38.571 | 57.158 | 7.368 | 4.601 | 7.751 | 21.51 | 160.4 | 200.0 |
| SuperPoint | ratio1 | 696 | 36.126 | 32.874 | 27.811 | 45.892 | 7.428 | 4.654 | 8.120 | 27.68 | 160.4 | 200.0 |
| SuperPoint | ratio100 | 696 | 34.713 | 30.911 | 27.329 | 45.843 | 7.474 | 4.519 | 7.233 | 28.81 | 160.4 | 200.0 |
| SuperPoint | ratio16 | 696 | 35.495 | 31.829 | 28.130 | 46.554 | 7.474 | 4.550 | 7.425 | 28.17 | 160.4 | 200.0 |
| SuperPoint | ratio4 | 696 | 36.133 | 32.862 | 27.832 | 46.389 | 7.451 | 4.719 | 8.079 | 27.68 | 160.4 | 200.0 |
| SuperPoint | ratio64 | 696 | 35.612 | 31.972 | 28.320 | 46.373 | 7.271 | 4.566 | 7.416 | 28.08 | 160.4 | 200.0 |

## All / illumination / viewpoint details

| group | condition | method | H-AUC@1 | H-AUC@3 | H-AUC@5 | success≤5 | failures | MNN | correct | precision | points A/B | repeatability | localization px | corner median/p95 | >20px |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| all | clean | RawFeat | 18.79% | 50.37% | 64.41% | 89.66% | 0 | 408.2 | 292.1 | 65.73% | 711.1/693.6 | 59.59% | 1.21 | 1.21/17.76 | 28 |
| all | clean | SuperPoint | 19.51% | 52.47% | 66.60% | 91.38% | 0 | 505.3 | 362.4 | 66.42% | 886.5/876.5 | 56.19% | 1.25 | 1.16/8.75 | 21 |
| all | ratio1 | RawFeat | 17.44% | 48.42% | 63.06% | 88.28% | 0 | 398.9 | 278.8 | 64.05% | 702.1/684.3 | 57.39% | 1.26 | 1.31/12.68 | 25 |
| all | ratio1 | SuperPoint | 15.60% | 48.90% | 63.60% | 89.14% | 0 | 431.8 | 306.0 | 65.28% | 780.0/762.2 | 54.20% | 1.29 | 1.26/11.51 | 22 |
| all | ratio4 | RawFeat | 14.44% | 45.59% | 60.29% | 86.38% | 0 | 387.6 | 261.2 | 61.35% | 692.5/671.3 | 54.18% | 1.31 | 1.43/19.09 | 29 |
| all | ratio4 | SuperPoint | 12.92% | 45.59% | 60.72% | 88.28% | 0 | 385.9 | 265.0 | 62.62% | 722.9/690.8 | 51.22% | 1.33 | 1.43/16.95 | 27 |
| all | ratio16 | RawFeat | 8.09% | 37.00% | 53.23% | 82.93% | 0 | 352.5 | 214.1 | 54.54% | 658.6/636.3 | 46.55% | 1.42 | 1.80/37.27 | 37 |
| all | ratio16 | SuperPoint | 7.63% | 35.74% | 51.51% | 80.52% | 0 | 295.2 | 185.2 | 55.02% | 602.7/575.6 | 43.52% | 1.42 | 1.86/52.12 | 35 |
| all | ratio64 | RawFeat | 2.44% | 22.84% | 38.93% | 71.38% | 0 | 294.0 | 150.6 | 44.29% | 581.2/573.7 | 36.32% | 1.56 | 2.84/348.13 | 60 |
| all | ratio64 | SuperPoint | 2.25% | 21.29% | 34.98% | 63.10% | 0 | 187.6 | 102.0 | 42.81% | 427.8/424.6 | 33.38% | 1.55 | 3.36/585.43 | 103 |
| all | ratio100 | RawFeat | 1.67% | 18.32% | 33.17% | 62.41% | 1 | 265.1 | 125.1 | 39.68% | 564.2/526.7 | 32.33% | 1.61 | 3.30/277.38 | 78 |
| all | ratio100 | SuperPoint | 1.89% | 16.14% | 27.81% | 53.10% | 1 | 153.5 | 75.5 | 36.08% | 406.1/352.2 | 28.46% | 1.58 | 4.56/616.93 | 155 |
| illumination | clean | RawFeat | 25.54% | 61.74% | 74.43% | 95.79% | 0 | 383.0 | 278.0 | 67.34% | 630.2/624.3 | 59.58% | 1.14 | 0.95/4.81 | 8 |
| illumination | clean | SuperPoint | 25.43% | 61.74% | 75.39% | 98.60% | 0 | 518.0 | 375.1 | 68.29% | 851.1/847.3 | 55.95% | 1.21 | 0.92/3.72 | 1 |
| illumination | ratio1 | RawFeat | 23.06% | 58.08% | 72.09% | 94.74% | 0 | 370.9 | 261.8 | 65.40% | 619.5/612.0 | 56.94% | 1.21 | 1.02/5.71 | 6 |
| illumination | ratio1 | SuperPoint | 19.93% | 57.87% | 71.98% | 95.44% | 0 | 411.6 | 294.2 | 66.81% | 700.2/693.6 | 53.01% | 1.26 | 1.01/4.74 | 3 |
| illumination | ratio4 | RawFeat | 18.94% | 54.91% | 69.05% | 92.98% | 0 | 356.8 | 241.3 | 62.17% | 607.4/597.2 | 53.10% | 1.27 | 1.12/6.08 | 9 |
| illumination | ratio4 | SuperPoint | 15.29% | 52.09% | 67.65% | 95.44% | 0 | 356.0 | 244.1 | 63.78% | 637.5/616.4 | 49.30% | 1.31 | 1.19/4.91 | 4 |
| illumination | ratio16 | RawFeat | 10.11% | 42.43% | 58.88% | 88.42% | 0 | 318.6 | 195.0 | 55.33% | 565.6/566.1 | 45.36% | 1.38 | 1.51/13.97 | 12 |
| illumination | ratio16 | SuperPoint | 9.62% | 40.55% | 56.07% | 84.91% | 0 | 271.5 | 170.5 | 55.82% | 527.5/521.5 | 41.55% | 1.40 | 1.62/15.02 | 14 |
| illumination | ratio64 | RawFeat | 2.79% | 25.67% | 43.42% | 77.54% | 0 | 260.7 | 135.8 | 45.09% | 496.4/505.1 | 35.06% | 1.53 | 2.53/425.52 | 25 |
| illumination | ratio64 | SuperPoint | 2.61% | 25.00% | 39.56% | 67.72% | 0 | 176.0 | 95.2 | 43.83% | 381.7/396.9 | 31.70% | 1.54 | 2.86/506.08 | 45 |
| illumination | ratio100 | RawFeat | 1.54% | 19.23% | 34.42% | 64.21% | 1 | 224.7 | 107.4 | 39.69% | 454.9/448.8 | 30.46% | 1.60 | 3.21/206.12 | 38 |
| illumination | ratio100 | SuperPoint | 1.93% | 16.55% | 28.24% | 52.98% | 1 | 136.4 | 67.3 | 36.15% | 332.9/312.6 | 26.03% | 1.58 | 4.48/666.96 | 72 |
| viewpoint | clean | RawFeat | 12.26% | 39.38% | 54.73% | 83.73% | 0 | 432.6 | 305.7 | 64.17% | 789.1/760.6 | 59.60% | 1.28 | 1.83/34.72 | 20 |
| viewpoint | clean | SuperPoint | 13.79% | 43.53% | 58.11% | 84.41% | 0 | 493.0 | 350.0 | 64.60% | 920.7/904.7 | 56.43% | 1.30 | 1.49/158.50 | 20 |
| viewpoint | ratio1 | RawFeat | 12.02% | 39.09% | 54.34% | 82.03% | 0 | 425.9 | 295.2 | 62.74% | 781.9/754.2 | 57.81% | 1.31 | 1.81/26.01 | 19 |
| viewpoint | ratio1 | SuperPoint | 11.41% | 40.24% | 55.50% | 83.05% | 0 | 451.4 | 317.4 | 63.81% | 857.0/828.5 | 55.35% | 1.32 | 1.61/27.89 | 19 |
| viewpoint | ratio4 | RawFeat | 10.10% | 36.59% | 51.82% | 80.00% | 0 | 417.4 | 280.4 | 60.55% | 774.7/742.9 | 55.22% | 1.35 | 1.87/38.10 | 20 |
| viewpoint | ratio4 | SuperPoint | 10.63% | 39.31% | 54.03% | 81.36% | 0 | 414.8 | 285.1 | 61.49% | 805.4/762.7 | 53.08% | 1.36 | 1.74/56.85 | 23 |
| viewpoint | ratio16 | RawFeat | 6.14% | 31.76% | 47.77% | 77.63% | 0 | 385.3 | 232.5 | 53.77% | 748.4/704.1 | 47.69% | 1.45 | 2.10/117.41 | 25 |
| viewpoint | ratio16 | SuperPoint | 5.71% | 31.08% | 47.10% | 76.27% | 0 | 318.1 | 199.5 | 54.25% | 675.4/627.9 | 45.43% | 1.44 | 2.17/146.36 | 21 |
| viewpoint | ratio64 | RawFeat | 2.10% | 20.10% | 34.59% | 65.42% | 0 | 326.1 | 165.0 | 43.52% | 663.1/639.9 | 37.54% | 1.59 | 3.25/222.54 | 35 |
| viewpoint | ratio64 | SuperPoint | 1.91% | 17.71% | 30.55% | 58.64% | 0 | 198.8 | 108.7 | 41.82% | 472.3/451.4 | 35.00% | 1.57 | 4.05/710.19 | 58 |
| viewpoint | ratio100 | RawFeat | 1.79% | 17.44% | 31.97% | 60.68% | 0 | 304.1 | 142.1 | 39.68% | 669.7/602.0 | 34.14% | 1.63 | 3.45/297.86 | 40 |
| viewpoint | ratio100 | SuperPoint | 1.85% | 15.73% | 27.40% | 53.22% | 0 | 170.1 | 83.3 | 36.01% | 476.9/390.3 | 30.80% | 1.57 | 4.58/589.19 | 83 |

## Visualizations

- [HTML report](report.html)
- [Summary CSV](summary.csv)
- [Per-pair browser](pairs.html)
- [Per-pair CSV](pairs.csv)
- [Failure rows](failures.jsonl)
- [Latency summary](latency_summary.json)
- [Latency CSV](latency.csv)
- [Single-image timing records](../image_inference.jsonl)
- [All per-pair rows](../per_pair.jsonl)
- [Visualization index](../visualizations/index.html)
- [RawFeat/SuperPoint comparison](../visualizations/rawfeat_superpoint.html)
- [Six-condition overview](../visualizations/contact_sheet.html)
- Condition pages: [clean](../visualizations/condition_clean.html) · [ratio1](../visualizations/condition_ratio1.html) · [ratio4](../visualizations/condition_ratio4.html) · [ratio16](../visualizations/condition_ratio16.html) · [ratio64](../visualizations/condition_ratio64.html) · [ratio100](../visualizations/condition_ratio100.html)

- ![rawfeat_i_ajuntament_2_clean](../visualizations/rawfeat_i_ajuntament_2_clean.png)
- ![rawfeat_i_ajuntament_2_ratio1](../visualizations/rawfeat_i_ajuntament_2_ratio1.png)
- ![rawfeat_i_ajuntament_2_ratio100](../visualizations/rawfeat_i_ajuntament_2_ratio100.png)
- ![rawfeat_i_ajuntament_2_ratio16](../visualizations/rawfeat_i_ajuntament_2_ratio16.png)
- ![rawfeat_i_ajuntament_2_ratio4](../visualizations/rawfeat_i_ajuntament_2_ratio4.png)
- ![rawfeat_i_ajuntament_2_ratio64](../visualizations/rawfeat_i_ajuntament_2_ratio64.png)
- ![rawfeat_i_ajuntament_3_clean](../visualizations/rawfeat_i_ajuntament_3_clean.png)
- ![rawfeat_i_ajuntament_3_ratio1](../visualizations/rawfeat_i_ajuntament_3_ratio1.png)
- ![rawfeat_i_ajuntament_3_ratio100](../visualizations/rawfeat_i_ajuntament_3_ratio100.png)
- ![rawfeat_i_ajuntament_3_ratio16](../visualizations/rawfeat_i_ajuntament_3_ratio16.png)
- ![rawfeat_i_ajuntament_3_ratio4](../visualizations/rawfeat_i_ajuntament_3_ratio4.png)
- ![rawfeat_i_ajuntament_3_ratio64](../visualizations/rawfeat_i_ajuntament_3_ratio64.png)
- ![rawfeat_i_autannes_2_clean](../visualizations/rawfeat_i_autannes_2_clean.png)
- ![rawfeat_i_autannes_2_ratio1](../visualizations/rawfeat_i_autannes_2_ratio1.png)
- ![rawfeat_i_autannes_2_ratio100](../visualizations/rawfeat_i_autannes_2_ratio100.png)
- ![rawfeat_i_autannes_2_ratio16](../visualizations/rawfeat_i_autannes_2_ratio16.png)
- ![rawfeat_i_autannes_2_ratio4](../visualizations/rawfeat_i_autannes_2_ratio4.png)
- ![rawfeat_i_autannes_2_ratio64](../visualizations/rawfeat_i_autannes_2_ratio64.png)
- ![rawfeat_i_autannes_3_clean](../visualizations/rawfeat_i_autannes_3_clean.png)
- ![rawfeat_i_autannes_3_ratio1](../visualizations/rawfeat_i_autannes_3_ratio1.png)
- ![rawfeat_i_autannes_3_ratio100](../visualizations/rawfeat_i_autannes_3_ratio100.png)
- ![rawfeat_i_autannes_3_ratio16](../visualizations/rawfeat_i_autannes_3_ratio16.png)
- ![rawfeat_i_autannes_3_ratio4](../visualizations/rawfeat_i_autannes_3_ratio4.png)
- ![rawfeat_i_autannes_3_ratio64](../visualizations/rawfeat_i_autannes_3_ratio64.png)
- ![rawfeat_v_abstract_2_clean](../visualizations/rawfeat_v_abstract_2_clean.png)
- ![rawfeat_v_abstract_2_ratio1](../visualizations/rawfeat_v_abstract_2_ratio1.png)
- ![rawfeat_v_abstract_2_ratio100](../visualizations/rawfeat_v_abstract_2_ratio100.png)
- ![rawfeat_v_abstract_2_ratio16](../visualizations/rawfeat_v_abstract_2_ratio16.png)
- ![rawfeat_v_abstract_2_ratio4](../visualizations/rawfeat_v_abstract_2_ratio4.png)
- ![rawfeat_v_abstract_2_ratio64](../visualizations/rawfeat_v_abstract_2_ratio64.png)
- ![rawfeat_v_abstract_3_clean](../visualizations/rawfeat_v_abstract_3_clean.png)
- ![rawfeat_v_abstract_3_ratio1](../visualizations/rawfeat_v_abstract_3_ratio1.png)
- ![rawfeat_v_abstract_3_ratio100](../visualizations/rawfeat_v_abstract_3_ratio100.png)
- ![rawfeat_v_abstract_3_ratio16](../visualizations/rawfeat_v_abstract_3_ratio16.png)
- ![rawfeat_v_abstract_3_ratio4](../visualizations/rawfeat_v_abstract_3_ratio4.png)
- ![rawfeat_v_abstract_3_ratio64](../visualizations/rawfeat_v_abstract_3_ratio64.png)
- ![rawfeat_v_adam_2_clean](../visualizations/rawfeat_v_adam_2_clean.png)
- ![rawfeat_v_adam_2_ratio1](../visualizations/rawfeat_v_adam_2_ratio1.png)
- ![rawfeat_v_adam_2_ratio100](../visualizations/rawfeat_v_adam_2_ratio100.png)
- ![rawfeat_v_adam_2_ratio16](../visualizations/rawfeat_v_adam_2_ratio16.png)
- ![rawfeat_v_adam_2_ratio4](../visualizations/rawfeat_v_adam_2_ratio4.png)
- ![rawfeat_v_adam_2_ratio64](../visualizations/rawfeat_v_adam_2_ratio64.png)
- ![rawfeat_v_adam_3_clean](../visualizations/rawfeat_v_adam_3_clean.png)
- ![rawfeat_v_adam_3_ratio1](../visualizations/rawfeat_v_adam_3_ratio1.png)
- ![rawfeat_v_adam_3_ratio100](../visualizations/rawfeat_v_adam_3_ratio100.png)
- ![rawfeat_v_adam_3_ratio16](../visualizations/rawfeat_v_adam_3_ratio16.png)
- ![rawfeat_v_adam_3_ratio4](../visualizations/rawfeat_v_adam_3_ratio4.png)
- ![rawfeat_v_adam_3_ratio64](../visualizations/rawfeat_v_adam_3_ratio64.png)
- ![superpoint_i_ajuntament_2_clean](../visualizations/superpoint_i_ajuntament_2_clean.png)
- ![superpoint_i_ajuntament_2_ratio1](../visualizations/superpoint_i_ajuntament_2_ratio1.png)
- ![superpoint_i_ajuntament_2_ratio100](../visualizations/superpoint_i_ajuntament_2_ratio100.png)
- ![superpoint_i_ajuntament_2_ratio16](../visualizations/superpoint_i_ajuntament_2_ratio16.png)
- ![superpoint_i_ajuntament_2_ratio4](../visualizations/superpoint_i_ajuntament_2_ratio4.png)
- ![superpoint_i_ajuntament_2_ratio64](../visualizations/superpoint_i_ajuntament_2_ratio64.png)
- ![superpoint_i_ajuntament_3_clean](../visualizations/superpoint_i_ajuntament_3_clean.png)
- ![superpoint_i_ajuntament_3_ratio1](../visualizations/superpoint_i_ajuntament_3_ratio1.png)
- ![superpoint_i_ajuntament_3_ratio100](../visualizations/superpoint_i_ajuntament_3_ratio100.png)
- ![superpoint_i_ajuntament_3_ratio16](../visualizations/superpoint_i_ajuntament_3_ratio16.png)
- ![superpoint_i_ajuntament_3_ratio4](../visualizations/superpoint_i_ajuntament_3_ratio4.png)
- ![superpoint_i_ajuntament_3_ratio64](../visualizations/superpoint_i_ajuntament_3_ratio64.png)
- ![superpoint_i_autannes_2_clean](../visualizations/superpoint_i_autannes_2_clean.png)
- ![superpoint_i_autannes_2_ratio1](../visualizations/superpoint_i_autannes_2_ratio1.png)
- ![superpoint_i_autannes_2_ratio100](../visualizations/superpoint_i_autannes_2_ratio100.png)
- ![superpoint_i_autannes_2_ratio16](../visualizations/superpoint_i_autannes_2_ratio16.png)
- ![superpoint_i_autannes_2_ratio4](../visualizations/superpoint_i_autannes_2_ratio4.png)
- ![superpoint_i_autannes_2_ratio64](../visualizations/superpoint_i_autannes_2_ratio64.png)
- ![superpoint_i_autannes_3_clean](../visualizations/superpoint_i_autannes_3_clean.png)
- ![superpoint_i_autannes_3_ratio1](../visualizations/superpoint_i_autannes_3_ratio1.png)
- ![superpoint_i_autannes_3_ratio100](../visualizations/superpoint_i_autannes_3_ratio100.png)
- ![superpoint_i_autannes_3_ratio16](../visualizations/superpoint_i_autannes_3_ratio16.png)
- ![superpoint_i_autannes_3_ratio4](../visualizations/superpoint_i_autannes_3_ratio4.png)
- ![superpoint_i_autannes_3_ratio64](../visualizations/superpoint_i_autannes_3_ratio64.png)
- ![superpoint_v_abstract_2_clean](../visualizations/superpoint_v_abstract_2_clean.png)
- ![superpoint_v_abstract_2_ratio1](../visualizations/superpoint_v_abstract_2_ratio1.png)
- ![superpoint_v_abstract_2_ratio100](../visualizations/superpoint_v_abstract_2_ratio100.png)
- ![superpoint_v_abstract_2_ratio16](../visualizations/superpoint_v_abstract_2_ratio16.png)
- ![superpoint_v_abstract_2_ratio4](../visualizations/superpoint_v_abstract_2_ratio4.png)
- ![superpoint_v_abstract_2_ratio64](../visualizations/superpoint_v_abstract_2_ratio64.png)
- ![superpoint_v_abstract_3_clean](../visualizations/superpoint_v_abstract_3_clean.png)
- ![superpoint_v_abstract_3_ratio1](../visualizations/superpoint_v_abstract_3_ratio1.png)
- ![superpoint_v_abstract_3_ratio100](../visualizations/superpoint_v_abstract_3_ratio100.png)
- ![superpoint_v_abstract_3_ratio16](../visualizations/superpoint_v_abstract_3_ratio16.png)
- ![superpoint_v_abstract_3_ratio4](../visualizations/superpoint_v_abstract_3_ratio4.png)
- ![superpoint_v_abstract_3_ratio64](../visualizations/superpoint_v_abstract_3_ratio64.png)
- ![superpoint_v_adam_2_clean](../visualizations/superpoint_v_adam_2_clean.png)
- ![superpoint_v_adam_2_ratio1](../visualizations/superpoint_v_adam_2_ratio1.png)
- ![superpoint_v_adam_2_ratio100](../visualizations/superpoint_v_adam_2_ratio100.png)
- ![superpoint_v_adam_2_ratio16](../visualizations/superpoint_v_adam_2_ratio16.png)
- ![superpoint_v_adam_2_ratio4](../visualizations/superpoint_v_adam_2_ratio4.png)
- ![superpoint_v_adam_2_ratio64](../visualizations/superpoint_v_adam_2_ratio64.png)
- ![superpoint_v_adam_3_clean](../visualizations/superpoint_v_adam_3_clean.png)
- ![superpoint_v_adam_3_ratio1](../visualizations/superpoint_v_adam_3_ratio1.png)
- ![superpoint_v_adam_3_ratio100](../visualizations/superpoint_v_adam_3_ratio100.png)
- ![superpoint_v_adam_3_ratio16](../visualizations/superpoint_v_adam_3_ratio16.png)
- ![superpoint_v_adam_3_ratio4](../visualizations/superpoint_v_adam_3_ratio4.png)
- ![superpoint_v_adam_3_ratio64](../visualizations/superpoint_v_adam_3_ratio64.png)
