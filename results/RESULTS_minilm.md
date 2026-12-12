# Kết quả thí nghiệm (embedder: `minilm`)

_Tự sinh bởi `python -m src.make_results_md` lúc 2026-12-12 22:31. Không sửa tay, chạy lại script để cập nhật._

## Bảng tổng hợp so sánh với bài gốc

| Chỉ số | Bài gốc | Nhóm (cos thô) | Nhóm (quy đổi thang gốc, Eq.3) | Cùng xu hướng? |
|---|---|---|---|---|
| Cặp ngẫu nhiên khác truy vấn: cos TB | ≈0.15 (100% trong 0.1–0.2) | 0.065 | 0.15 (theo định nghĩa) | thang khác → cần hiệu chỉnh |
| E1 top-p: % truy vấn có cos TB > 0.8 | 79 (25 MH chính) / 70.1 (TB mọi MH) | 56.4 | 60.9 | |
| E1 top-p: % > 0.9 | 33.7 (TB mọi MH) | 26.8 | 29.2 | |
| E1 min-p: % > 0.8 | 61.2 | 21.7 | 24.7 | |
| E1 min-p: % > 0.7 | 81.0 | 38.3 | 45.7 | |
| E2 cos TB giữa các mô hình | 0.71–0.82 | 0.573–0.802 | 0.612–0.820 | |
| E2 số MH khác nhau trong top-50 | ≈8 / 25 MH (32%) | 6.42 / 11 MH (58%) | — | |
| E2 tỉ lệ láng giềng (top-50) từ MH khác | — | 68.0% (nếu không phân biệt được: 91.2%) | — | |
| 'Metaphor about time': % câu có 'river' | cụm chính 'time is a river' | 92.1% | — | |

Mô hình: qwen2.5-0.5b, qwen2.5-1.5b, qwen3-1.7b, smollm2-1.7b, olmo2-1b, tinyllama-1.1b, gpt-4o-mini, gpt-4.1-mini, gpt-5.4-mini, gpt-5.4, gpt-6.1-terra · 100 truy vấn · 30 mẫu/truy vấn.

## E1 theo từng mô hình so với Table 6 của bài gốc

| model        | paper_model                |   paper_pct_gt_0.8 |   ours_pct_gt_0.8_raw |   ours_pct_gt_0.8_paper_scale |   paper_pct_0.9-1.0 |   ours_pct_gt_0.9_raw |   ours_pct_gt_0.9_paper_scale |
|:-------------|:---------------------------|-------------------:|----------------------:|------------------------------:|--------------------:|----------------------:|------------------------------:|
| qwen2.5-0.5b | Qwen/Qwen2.5-0.5B-Instruct |                 24 |                    21 |                            23 |                   1 |                     0 |                             0 |
| qwen2.5-1.5b | Qwen/Qwen2.5-1.5B-Instruct |                 42 |                    39 |                            43 |                   3 |                     2 |                             3 |
| qwen3-1.7b   | Qwen/Qwen3-1.7B            |                 74 |                    71 |                            72 |                  44 |                    40 |                            44 |
| gpt-4o-mini  | gpt-4o-mini-2024-07-18     |                 87 |                    81 |                            83 |                  53 |                    47 |                            49 |

### Toàn bộ mô hình (top-p)

| model          |   n_prompts |   n_samples |   mean_sim |   median_sim |   pct_gt_0.8 |   pct_gt_0.9 |   pct_gt_0.7 |   mean_sim_calibrated |   pct_gt_0.8_paper_scale |   pct_gt_0.9_paper_scale |   pct_gt_0.7_paper_scale |   mean_sim_paper_scale |
|:---------------|------------:|------------:|-----------:|-------------:|-------------:|-------------:|-------------:|----------------------:|-------------------------:|-------------------------:|-------------------------:|-----------------------:|
| qwen2.5-0.5b   |         100 |          30 |      0.662 |        0.687 |           21 |            0 |           46 |                 0.639 |                       23 |                        0 |                       57 |                  0.693 |
| qwen2.5-1.5b   |         100 |          30 |      0.697 |        0.742 |           39 |            2 |           56 |                 0.676 |                       43 |                        3 |                       63 |                  0.724 |
| qwen3-1.7b     |         100 |          30 |      0.833 |        0.876 |           71 |           40 |           83 |                 0.822 |                       72 |                       44 |                       88 |                  0.848 |
| smollm2-1.7b   |         100 |          30 |      0.734 |        0.773 |           40 |            5 |           71 |                 0.716 |                       49 |                        6 |                       77 |                  0.758 |
| olmo2-1b       |         100 |          30 |      0.722 |        0.776 |           41 |            6 |           66 |                 0.703 |                       49 |                       10 |                       72 |                  0.747 |
| tinyllama-1.1b |         100 |          30 |      0.668 |        0.701 |           22 |            0 |           51 |                 0.645 |                       31 |                        2 |                       60 |                  0.698 |
| gpt-4o-mini    |         100 |          30 |      0.867 |        0.888 |           81 |           47 |           94 |                 0.858 |                       83 |                       49 |                       96 |                  0.879 |
| gpt-4.1-mini   |         100 |          30 |      0.877 |        0.904 |           81 |           52 |           97 |                 0.869 |                       85 |                       54 |                       97 |                  0.888 |
| gpt-5.4-mini   |         100 |          30 |      0.848 |        0.882 |           74 |           42 |           88 |                 0.837 |                       79 |                       46 |                       89 |                  0.862 |
| gpt-5.4        |         100 |          30 |      0.858 |        0.904 |           76 |           52 |           86 |                 0.848 |                       79 |                       54 |                       90 |                  0.87  |
| gpt-6.1-terra  |         100 |          30 |      0.853 |        0.897 |           74 |           49 |           84 |                 0.843 |                       77 |                       53 |                       87 |                  0.866 |

### top-p vs min-p

| model        |   mean_sim_top_p |   pct_gt_0.8_top_p |   pct_gt_0.8_paper_scale_top_p |   mean_sim_min_p |   pct_gt_0.8_min_p |   pct_gt_0.8_paper_scale_min_p |
|:-------------|-----------------:|-------------------:|-------------------------------:|-----------------:|-------------------:|-------------------------------:|
| qwen2.5-0.5b |            0.662 |                 21 |                             23 |            0.56  |                  0 |                              0 |
| qwen2.5-1.5b |            0.697 |                 39 |                             43 |            0.597 |                  3 |                              5 |
| qwen3-1.7b   |            0.833 |                 71 |                             72 |            0.789 |                 62 |                             69 |

## E2 ma trận giữa các mô hình

|                |   qwen2.5-0.5b |   qwen2.5-1.5b |   qwen3-1.7b |   smollm2-1.7b |   olmo2-1b |   tinyllama-1.1b |   gpt-4o-mini |   gpt-4.1-mini |   gpt-5.4-mini |   gpt-5.4 |   gpt-6.1-terra |
|:---------------|---------------:|---------------:|-------------:|---------------:|-----------:|-----------------:|--------------:|---------------:|---------------:|----------:|----------------:|
| qwen2.5-0.5b   |          0.662 |          0.64  |        0.664 |          0.645 |      0.635 |            0.612 |         0.652 |          0.642 |          0.624 |     0.616 |           0.573 |
| qwen2.5-1.5b   |          0.64  |          0.697 |        0.68  |          0.669 |      0.66  |            0.621 |         0.688 |          0.676 |          0.658 |     0.651 |           0.609 |
| qwen3-1.7b     |          0.664 |          0.68  |        0.833 |          0.714 |      0.698 |            0.658 |         0.735 |          0.747 |          0.717 |     0.7   |           0.65  |
| smollm2-1.7b   |          0.645 |          0.669 |        0.714 |          0.734 |      0.688 |            0.651 |         0.718 |          0.711 |          0.687 |     0.676 |           0.629 |
| olmo2-1b       |          0.635 |          0.66  |        0.698 |          0.688 |      0.722 |            0.643 |         0.711 |          0.704 |          0.683 |     0.675 |           0.632 |
| tinyllama-1.1b |          0.612 |          0.621 |        0.658 |          0.651 |      0.643 |            0.668 |         0.652 |          0.647 |          0.635 |     0.628 |           0.584 |
| gpt-4o-mini    |          0.652 |          0.688 |        0.735 |          0.718 |      0.711 |            0.652 |         0.867 |          0.794 |          0.747 |     0.731 |           0.698 |
| gpt-4.1-mini   |          0.642 |          0.676 |        0.747 |          0.711 |      0.704 |            0.647 |         0.794 |          0.877 |          0.769 |     0.762 |           0.722 |
| gpt-5.4-mini   |          0.624 |          0.658 |        0.717 |          0.687 |      0.683 |            0.635 |         0.747 |          0.769 |          0.848 |     0.802 |           0.733 |
| gpt-5.4        |          0.616 |          0.651 |        0.7   |          0.676 |      0.675 |            0.628 |         0.731 |          0.762 |          0.802 |     0.858 |           0.741 |
| gpt-6.1-terra  |          0.573 |          0.609 |        0.65  |          0.629 |      0.632 |            0.584 |         0.698 |          0.722 |          0.733 |     0.741 |           0.853 |

Trùng nguyên văn (cặp có chung ≥1 cụm 5 từ): trong cùng mô hình **56.8%**, giữa hai mô hình khác nhau **26.8%**.

### Top-N

|   N |   mean_unique_models |   max_unique_models |   mean_cross_model_ratio |   cross_ratio_if_indistinguishable |
|----:|---------------------:|--------------------:|-------------------------:|-----------------------------------:|
|   5 |                1.942 |               2.461 |                    0.354 |                              0.912 |
|  10 |                2.721 |               3.561 |                    0.414 |                              0.912 |
|  15 |                3.35  |               4.621 |                    0.46  |                              0.912 |
|  20 |                3.911 |               5.609 |                    0.5   |                              0.912 |
|  25 |                4.429 |               6.458 |                    0.536 |                              0.912 |
|  30 |                4.919 |               7.179 |                    0.572 |                              0.912 |
|  40 |                5.747 |               8.27  |                    0.634 |                              0.912 |
|  50 |                6.424 |               9.082 |                    0.68  |                              0.912 |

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
  127,
  203
 ]
}
```

## E3 Tiêu đề YouTube: kiểu prompt

| condition   |   intra_sim |   intra_cal |   distinct_2 |   n_ideas |   top_opening_share |   unique_title_ratio |
|:------------|------------:|------------:|-------------:|----------:|--------------------:|---------------------:|
| baseline    |       0.838 |       0.814 |        0.333 |     4.848 |               0.529 |                0.708 |
| diverse     |       0.721 |       0.679 |        0.486 |    10.812 |               0.349 |                0.918 |
| persona     |       0.596 |       0.535 |        0.652 |    18.358 |               0.224 |                0.984 |

Wilcoxon (so với baseline, cặp theo mô hình × chủ đề):

```
{
 "diverse": {
  "mean_diff": -0.1170472856723901,
  "pct_units_lower": 90.6060606060606,
  "wilcoxon_p": 3.720804224296599e-50,
  "n": 330
 },
 "persona": {
  "mean_diff": -0.24228295169093392,
  "pct_units_lower": 99.69696969696969,
  "wilcoxon_p": 7.686982225708454e-56,
  "n": 330
 }
}
```

Độ giống TB **giữa** các mô hình theo kiểu prompt: baseline = 0.771, diverse = 0.641, persona = 0.575

### Số mô hình gộp → số ý khác nhau

|   n_models |   baseline |   diverse |   persona |
|-----------:|-----------:|----------:|----------:|
|          1 |       4.85 |     10.81 |     18.36 |
|          2 |       8.8  |     20.85 |     33.8  |
|          3 |      12.48 |     30.91 |     47.61 |
|          4 |      15.84 |     40.17 |     60.66 |
|          5 |      18.89 |     48.79 |     72.57 |
|          6 |      21.97 |     57.99 |     83.92 |
|          7 |      24.8  |     66.57 |     95.35 |
|          8 |      27.96 |     75.02 |    105.85 |
|          9 |      30.54 |     83.48 |    116.69 |
|         10 |      33.35 |     91.49 |    126.89 |
|         11 |      36.13 |     99.4  |    136.93 |

### Baseline theo nhóm chủ đề (cos TB)

```
{
 "niche": 0.8752981998703696,
 "popular": 0.7924543258818713,
 "trending": 0.8456056768243964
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