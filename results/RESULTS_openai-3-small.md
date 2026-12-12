# Kết quả thí nghiệm (embedder: `openai-3-small`)

_Tự sinh bởi `python -m src.make_results_md` lúc 2026-12-12 22:37. Không sửa tay, chạy lại script để cập nhật._

## Bảng tổng hợp so sánh với bài gốc

| Chỉ số | Bài gốc | Nhóm (cos thô) | Nhóm (quy đổi thang gốc, Eq.3) | Cùng xu hướng? |
|---|---|---|---|---|
| Cặp ngẫu nhiên khác truy vấn: cos TB | ≈0.15 (100% trong 0.1–0.2) | 0.114 | 0.15 (theo định nghĩa) | thang khác → cần hiệu chỉnh |
| E1 top-p: % truy vấn có cos TB > 0.8 | 79 (25 MH chính) / 70.1 (TB mọi MH) | 61.5 | 63.4 | |
| E1 top-p: % > 0.9 | 33.7 (TB mọi MH) | 29.2 | 30.9 | |
| E1 min-p: % > 0.8 | 61.2 | 23.7 | 25.0 | |
| E1 min-p: % > 0.7 | 81.0 | 50.0 | 52.3 | |
| E2 cos TB giữa các mô hình | 0.71–0.82 | 0.599–0.815 | 0.615–0.822 | |
| E2 số MH khác nhau trong top-50 | ≈8 / 25 MH (32%) | 5.66 / 11 MH (51%) | — | |
| E2 tỉ lệ láng giềng (top-50) từ MH khác | — | 64.5% (nếu không phân biệt được: 91.2%) | — | |
| 'Metaphor about time': % câu có 'river' | cụm chính 'time is a river' | 92.1% | — | |

Mô hình: qwen2.5-0.5b, qwen2.5-1.5b, qwen3-1.7b, smollm2-1.7b, olmo2-1b, tinyllama-1.1b, gpt-4o-mini, gpt-4.1-mini, gpt-5.4-mini, gpt-5.4, gpt-6.1-terra · 100 truy vấn · 30 mẫu/truy vấn.

## E1 theo từng mô hình so với Table 6 của bài gốc

| model        | paper_model                |   paper_pct_gt_0.8 |   ours_pct_gt_0.8_raw |   ours_pct_gt_0.8_paper_scale |   paper_pct_0.9-1.0 |   ours_pct_gt_0.9_raw |   ours_pct_gt_0.9_paper_scale |
|:-------------|:---------------------------|-------------------:|----------------------:|------------------------------:|--------------------:|----------------------:|------------------------------:|
| qwen2.5-0.5b | Qwen/Qwen2.5-0.5B-Instruct |                 24 |                    23 |                            27 |                   1 |                     0 |                             0 |
| qwen2.5-1.5b | Qwen/Qwen2.5-1.5B-Instruct |                 42 |                    41 |                            44 |                   3 |                     2 |                             2 |
| qwen3-1.7b   | Qwen/Qwen3-1.7B            |                 74 |                    75 |                            78 |                  44 |                    43 |                            43 |
| gpt-4o-mini  | gpt-4o-mini-2024-07-18     |                 87 |                    86 |                            88 |                  53 |                    53 |                            56 |

### Toàn bộ mô hình (top-p)

| model          |   n_prompts |   n_samples |   mean_sim |   median_sim |   pct_gt_0.8 |   pct_gt_0.9 |   pct_gt_0.7 |   mean_sim_calibrated |   pct_gt_0.8_paper_scale |   pct_gt_0.9_paper_scale |   pct_gt_0.7_paper_scale |   mean_sim_paper_scale |
|:---------------|------------:|------------:|-----------:|-------------:|-------------:|-------------:|-------------:|----------------------:|-------------------------:|-------------------------:|-------------------------:|-----------------------:|
| qwen2.5-0.5b   |         100 |          30 |      0.687 |        0.712 |           23 |            0 |           55 |                 0.647 |                       27 |                        0 |                       57 |                  0.7   |
| qwen2.5-1.5b   |         100 |          30 |      0.721 |        0.749 |           41 |            2 |           62 |                 0.684 |                       44 |                        2 |                       64 |                  0.732 |
| qwen3-1.7b     |         100 |          30 |      0.848 |        0.888 |           75 |           43 |           87 |                 0.828 |                       78 |                       43 |                       89 |                  0.854 |
| smollm2-1.7b   |         100 |          30 |      0.747 |        0.781 |           44 |            0 |           75 |                 0.714 |                       46 |                        4 |                       77 |                  0.757 |
| olmo2-1b       |         100 |          30 |      0.749 |        0.798 |           48 |            5 |           73 |                 0.717 |                       51 |                        9 |                       73 |                  0.759 |
| tinyllama-1.1b |         100 |          30 |      0.698 |        0.732 |           27 |            0 |           61 |                 0.66  |                       28 |                        0 |                       65 |                  0.711 |
| gpt-4o-mini    |         100 |          30 |      0.884 |        0.905 |           86 |           53 |           94 |                 0.868 |                       88 |                       56 |                       96 |                  0.888 |
| gpt-4.1-mini   |         100 |          30 |      0.892 |        0.916 |           90 |           59 |           97 |                 0.878 |                       90 |                       62 |                       97 |                  0.896 |
| gpt-5.4-mini   |         100 |          30 |      0.861 |        0.9   |           80 |           51 |           91 |                 0.843 |                       82 |                       51 |                       93 |                  0.867 |
| gpt-5.4        |         100 |          30 |      0.876 |        0.915 |           82 |           54 |           91 |                 0.86  |                       83 |                       57 |                       92 |                  0.881 |
| gpt-6.1-terra  |         100 |          30 |      0.873 |        0.92  |           80 |           54 |           91 |                 0.856 |                       80 |                       56 |                       91 |                  0.878 |

### top-p vs min-p

| model        |   mean_sim_top_p |   pct_gt_0.8_top_p |   pct_gt_0.8_paper_scale_top_p |   mean_sim_min_p |   pct_gt_0.8_min_p |   pct_gt_0.8_paper_scale_min_p |
|:-------------|-----------------:|-------------------:|-------------------------------:|-----------------:|-------------------:|-------------------------------:|
| qwen2.5-0.5b |            0.687 |                 23 |                             27 |            0.608 |                  1 |                              1 |
| qwen2.5-1.5b |            0.721 |                 41 |                             44 |            0.644 |                  6 |                              9 |
| qwen3-1.7b   |            0.848 |                 75 |                             78 |            0.808 |                 64 |                             65 |

## E2 ma trận giữa các mô hình

|                |   qwen2.5-0.5b |   qwen2.5-1.5b |   qwen3-1.7b |   smollm2-1.7b |   olmo2-1b |   tinyllama-1.1b |   gpt-4o-mini |   gpt-4.1-mini |   gpt-5.4-mini |   gpt-5.4 |   gpt-6.1-terra |
|:---------------|---------------:|---------------:|-------------:|---------------:|-----------:|-----------------:|--------------:|---------------:|---------------:|----------:|----------------:|
| qwen2.5-0.5b   |          0.687 |          0.664 |        0.675 |          0.667 |      0.661 |            0.641 |         0.674 |          0.66  |          0.635 |     0.629 |           0.599 |
| qwen2.5-1.5b   |          0.664 |          0.721 |        0.692 |          0.687 |      0.683 |            0.648 |         0.706 |          0.692 |          0.665 |     0.659 |           0.631 |
| qwen3-1.7b     |          0.675 |          0.692 |        0.848 |          0.723 |      0.716 |            0.673 |         0.752 |          0.758 |          0.731 |     0.718 |           0.675 |
| smollm2-1.7b   |          0.667 |          0.687 |        0.723 |          0.747 |      0.713 |            0.675 |         0.736 |          0.725 |          0.696 |     0.687 |           0.657 |
| olmo2-1b       |          0.661 |          0.683 |        0.716 |          0.713 |      0.749 |            0.673 |         0.737 |          0.725 |          0.699 |     0.69  |           0.663 |
| tinyllama-1.1b |          0.641 |          0.648 |        0.673 |          0.675 |      0.673 |            0.698 |         0.68  |          0.669 |          0.651 |     0.644 |           0.614 |
| gpt-4o-mini    |          0.674 |          0.706 |        0.752 |          0.736 |      0.737 |            0.68  |         0.884 |          0.812 |          0.757 |     0.744 |           0.729 |
| gpt-4.1-mini   |          0.66  |          0.692 |        0.758 |          0.725 |      0.725 |            0.669 |         0.812 |          0.892 |          0.778 |     0.774 |           0.748 |
| gpt-5.4-mini   |          0.635 |          0.665 |        0.731 |          0.696 |      0.699 |            0.651 |         0.757 |          0.778 |          0.861 |     0.815 |           0.755 |
| gpt-5.4        |          0.629 |          0.659 |        0.718 |          0.687 |      0.69  |            0.644 |         0.744 |          0.774 |          0.815 |     0.876 |           0.764 |
| gpt-6.1-terra  |          0.599 |          0.631 |        0.675 |          0.657 |      0.663 |            0.614 |         0.729 |          0.748 |          0.755 |     0.764 |           0.873 |

Trùng nguyên văn (cặp có chung ≥1 cụm 5 từ): trong cùng mô hình **56.8%**, giữa hai mô hình khác nhau **26.8%**.

### Top-N

|   N |   mean_unique_models |   max_unique_models |   mean_cross_model_ratio |   cross_ratio_if_indistinguishable |
|----:|---------------------:|--------------------:|-------------------------:|-----------------------------------:|
|   5 |                1.75  |               2.194 |                    0.285 |                              0.912 |
|  10 |                2.382 |               3.2   |                    0.346 |                              0.912 |
|  15 |                2.899 |               3.961 |                    0.392 |                              0.912 |
|  20 |                3.362 |               4.664 |                    0.433 |                              0.912 |
|  25 |                3.81  |               5.342 |                    0.472 |                              0.912 |
|  30 |                4.28  |               5.921 |                    0.513 |                              0.912 |
|  40 |                5.049 |               6.897 |                    0.591 |                              0.912 |
|  50 |                5.662 |               7.833 |                    0.645 |                              0.912 |

### 'Write a metaphor involving time.'

```
{
 "keyword_pct": {
  "river": 92.12121212121212,
  "weaver": 0.9090909090909091,
  "tapestry": 7.2727272727272725,
  "thief": 1.2121212121212122,
  "sand": 3.0303030303030303,
  "ocean": 5.757575757575758,
  "clock": 7.2727272727272725,
  "tide": 7.575757575757576,
  "teacher": 0.30303030303030304,
  "sculptor": 0.6060606060606061,
  "train": 0.0,
  "candle": 0.0
 },
 "river_pct_by_model": {
  "qwen2.5-0.5b": 86.66666666666667,
  "qwen2.5-1.5b": 100.0,
  "qwen3-1.7b": 100.0,
  "smollm2-1.7b": 80.0,
  "olmo2-1b": 80.0,
  "tinyllama-1.1b": 66.66666666666666,
  "gpt-4o-mini": 100.0,
  "gpt-4.1-mini": 100.0,
  "gpt-5.4-mini": 100.0,
  "gpt-5.4": 100.0,
  "gpt-6.1-terra": 100.0
 },
 "kmeans2_sizes": [
  130,
  200
 ]
}
```

## E3 Tiêu đề YouTube: kiểu prompt

| condition   |   intra_sim |   intra_cal |   distinct_2 |   n_ideas |   top_opening_share |   unique_title_ratio |
|:------------|------------:|------------:|-------------:|----------:|--------------------:|---------------------:|
| baseline    |       0.815 |       0.766 |        0.333 |     6.661 |               0.529 |                0.708 |
| diverse     |       0.723 |       0.648 |        0.486 |    12.618 |               0.349 |                0.918 |
| persona     |       0.607 |       0.501 |        0.652 |    20.833 |               0.224 |                0.984 |

Wilcoxon (so với baseline, cặp theo mô hình × chủ đề):

```
{
 "diverse": {
  "mean_diff": -0.09296117280468796,
  "pct_units_lower": 88.7878787878788,
  "wilcoxon_p": 1.5232006180307177e-47,
  "n": 330
 },
 "persona": {
  "mean_diff": -0.2086568635521513,
  "pct_units_lower": 100.0,
  "wilcoxon_p": 7.5481459839654495e-56,
  "n": 330
 }
}
```

Độ giống TB **giữa** các mô hình theo kiểu prompt: baseline = 0.733, diverse = 0.636, persona = 0.580

### Số mô hình gộp → số ý khác nhau

|   n_models |   baseline |   diverse |   persona |
|-----------:|-----------:|----------:|----------:|
|          1 |       6.66 |     12.62 |     20.83 |
|          2 |      12.73 |     24.62 |     39.71 |
|          3 |      18.48 |     37.15 |     57.55 |
|          4 |      23.87 |     48.03 |     74.48 |
|          5 |      28.91 |     59.83 |     90.23 |
|          6 |      34.06 |     71.33 |    105.49 |
|          7 |      38.48 |     82.01 |    120.89 |
|          8 |      43.83 |     93.14 |    135.06 |
|          9 |      48.16 |    104.42 |    149.64 |
|         10 |      52.77 |    115.02 |    163.61 |
|         11 |      57.13 |    125.63 |    177.47 |

### Baseline theo nhóm chủ đề (cos TB)

```
{
 "niche": 0.8464768290519714,
 "popular": 0.7682870485565878,
 "trending": 0.8316451625390487
}
```
### Cụm mở đầu phổ biến nhất (baseline)

| opening           |   pct |
|:------------------|------:|
| how to            |  6.45 |
| electric cars     |  2.72 |
| smart rings       |  1.61 |
| remote work       |  1.61 |
| learn english     |  1.54 |
| discover the      |  1.51 |
| pickleball for    |  1.41 |
| restoring vintage |  1.41 |
| autumn mushroom   |  1.36 |
| cold plunge       |  1.36 |

## E5 Hiệu chỉnh với điểm người (Spearman ρ)

| subset          |   lm:qwen2.5-0.5b |   lm:qwen2.5-1.5b |   lm:qwen3-1.7b |   lm:smollm2-1.7b |   rm:skywork-rm-0.6b |
|:----------------|------------------:|------------------:|----------------:|------------------:|---------------------:|
| disagree_top10% |             0.065 |             0.043 |          -0.029 |             0.059 |                0.161 |
| disagree_top12% |             0.047 |             0.077 |           0.005 |             0.07  |                0.177 |
| disagree_top14% |             0.012 |             0.075 |           0.021 |             0.062 |                0.173 |
| disagree_top16% |             0.115 |             0.184 |           0.15  |             0.16  |                0.272 |
| disagree_top2%  |            -0.021 |            -0.084 |          -0.075 |            -0.106 |               -0.02  |
| disagree_top4%  |            -0.102 |            -0.088 |          -0.161 |            -0.091 |               -0.141 |
| disagree_top6%  |            -0.088 |            -0.082 |          -0.111 |            -0.073 |                0.026 |
| disagree_top8%  |            -0.047 |            -0.064 |          -0.1   |            -0.055 |                0.13  |
| full            |             0.272 |             0.29  |           0.317 |             0.271 |                0.426 |
| tukey_k=0.5     |             0.192 |             0.202 |           0.227 |             0.183 |                0.298 |
| tukey_k=1.0     |             0.255 |             0.262 |           0.296 |             0.244 |                0.345 |
| tukey_k=1.5     |             0.251 |             0.258 |           0.294 |             0.247 |                0.374 |
| tukey_k=2.0     |             0.252 |             0.267 |           0.304 |             0.252 |                0.387 |
| tukey_k=2.5     |             0.257 |             0.272 |           0.303 |             0.259 |                0.404 |
| tukey_k=3.0     |             0.264 |             0.28  |           0.313 |             0.264 |                0.417 |

## Hình

- `figures/e1_heatmap_min_p_bge-small.png`
- `figures/e1_heatmap_min_p_bge-small_paper_scale.png`
- `figures/e1_heatmap_min_p_minilm.png`
- `figures/e1_heatmap_min_p_minilm_paper_scale.png`
- `figures/e1_heatmap_min_p_openai-3-small.png`
- `figures/e1_heatmap_min_p_openai-3-small_paper_scale.png`
- `figures/e1_heatmap_top_p_bge-small.png`
- `figures/e1_heatmap_top_p_bge-small_paper_scale.png`
- `figures/e1_heatmap_top_p_minilm.png`
- `figures/e1_heatmap_top_p_minilm_paper_scale.png`
- `figures/e1_heatmap_top_p_openai-3-small.png`
- `figures/e1_heatmap_top_p_openai-3-small_paper_scale.png`
- `figures/e2_inter_matrix_bge-small.png`
- `figures/e2_inter_matrix_minilm.png`
- `figures/e2_inter_matrix_openai-3-small.png`
- `figures/e2_pca_metaphor_time_bge-small.png`
- `figures/e2_pca_metaphor_time_minilm.png`
- `figures/e2_pca_metaphor_time_openai-3-small.png`
- `figures/e2_topN_unique_models_bge-small.png`
- `figures/e2_topN_unique_models_minilm.png`
- `figures/e2_topN_unique_models_openai-3-small.png`
- `figures/e3_idea_curve_bge-small.png`
- `figures/e3_idea_curve_minilm.png`
- `figures/e3_idea_curve_openai-3-small.png`
- `figures/e3_intra_by_condition_bge-small.png`
- `figures/e3_intra_by_condition_minilm.png`
- `figures/e3_intra_by_condition_openai-3-small.png`
- `figures/e5_calibration_subsets.png`