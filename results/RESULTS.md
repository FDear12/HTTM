# Kết quả thí nghiệm (embedder: `bge-small`)

_Tự sinh bởi `python -m src.make_results_md` lúc 2026-12-12 22:30. Không sửa tay, chạy lại script để cập nhật._

## Bảng tổng hợp so sánh với bài gốc

| Chỉ số | Bài gốc | Nhóm (cos thô) | Nhóm (quy đổi thang gốc, Eq.3) | Cùng xu hướng? |
|---|---|---|---|---|
| Cặp ngẫu nhiên khác truy vấn: cos TB | ≈0.15 (100% trong 0.1–0.2) | 0.457 | 0.15 (theo định nghĩa) | thang khác → cần hiệu chỉnh |
| E1 top-p: % truy vấn có cos TB > 0.8 | 79 (25 MH chính) / 70.1 (TB mọi MH) | 83.4 | 64.4 | |
| E1 top-p: % > 0.9 | 33.7 (TB mọi MH) | 53.5 | 33.1 | |
| E1 min-p: % > 0.8 | 61.2 | 59.0 | 27.0 | |
| E1 min-p: % > 0.7 | 81.0 | 86.7 | 55.0 | |
| E2 cos TB giữa các mô hình | 0.71–0.82 | 0.762–0.889 | 0.628–0.826 | |
| E2 số MH khác nhau trong top-50 | ≈8 / 25 MH (32%) | 6.18 / 11 MH (56%) | — | |
| E2 tỉ lệ láng giềng (top-50) từ MH khác | — | 67.1% (nếu không phân biệt được: 91.2%) | — | |
| 'Metaphor about time': % câu có 'river' | cụm chính 'time is a river' | 92.1% | — | |

Mô hình: qwen2.5-0.5b, qwen2.5-1.5b, qwen3-1.7b, smollm2-1.7b, olmo2-1b, tinyllama-1.1b, gpt-4o-mini, gpt-4.1-mini, gpt-5.4-mini, gpt-5.4, gpt-6.1-terra · 100 truy vấn · 30 mẫu/truy vấn.

## E1 theo từng mô hình so với Table 6 của bài gốc

| model        | paper_model                |   paper_pct_gt_0.8 |   ours_pct_gt_0.8_raw |   ours_pct_gt_0.8_paper_scale |   paper_pct_0.9-1.0 |   ours_pct_gt_0.9_raw |   ours_pct_gt_0.9_paper_scale |
|:-------------|:---------------------------|-------------------:|----------------------:|------------------------------:|--------------------:|----------------------:|------------------------------:|
| qwen2.5-0.5b | Qwen/Qwen2.5-0.5B-Instruct |                 24 |                    66 |                            35 |                   1 |                    14 |                             1 |
| qwen2.5-1.5b | Qwen/Qwen2.5-1.5B-Instruct |                 42 |                    70 |                            50 |                   3 |                    37 |                             4 |
| qwen3-1.7b   | Qwen/Qwen3-1.7B            |                 74 |                    91 |                            76 |                  44 |                    71 |                            53 |
| gpt-4o-mini  | gpt-4o-mini-2024-07-18     |                 87 |                    97 |                            82 |                  53 |                    77 |                            56 |

### Toàn bộ mô hình (top-p)

| model          |   n_prompts |   n_samples |   mean_sim |   median_sim |   pct_gt_0.8 |   pct_gt_0.9 |   pct_gt_0.7 |   mean_sim_calibrated |   pct_gt_0.8_paper_scale |   pct_gt_0.9_paper_scale |   pct_gt_0.7_paper_scale |   mean_sim_paper_scale |
|:---------------|------------:|------------:|-----------:|-------------:|-------------:|-------------:|-------------:|----------------------:|-------------------------:|-------------------------:|-------------------------:|-----------------------:|
| qwen2.5-0.5b   |         100 |          30 |      0.818 |        0.842 |           66 |           14 |           91 |                 0.665 |                       35 |                        1 |                       63 |                  0.716 |
| qwen2.5-1.5b   |         100 |          30 |      0.836 |        0.87  |           70 |           37 |           89 |                 0.697 |                       50 |                        4 |                       65 |                  0.742 |
| qwen3-1.7b     |         100 |          30 |      0.912 |        0.943 |           91 |           71 |           97 |                 0.839 |                       76 |                       53 |                       88 |                  0.863 |
| smollm2-1.7b   |         100 |          30 |      0.851 |        0.882 |           80 |           43 |           94 |                 0.726 |                       53 |                        4 |                       76 |                  0.767 |
| olmo2-1b       |         100 |          30 |      0.844 |        0.884 |           71 |           37 |           90 |                 0.712 |                       54 |                       10 |                       70 |                  0.756 |
| tinyllama-1.1b |         100 |          30 |      0.818 |        0.839 |           67 |           16 |           90 |                 0.665 |                       35 |                        2 |                       63 |                  0.715 |
| gpt-4o-mini    |         100 |          30 |      0.927 |        0.94  |           97 |           77 |          100 |                 0.865 |                       82 |                       56 |                       97 |                  0.885 |
| gpt-4.1-mini   |         100 |          30 |      0.934 |        0.95  |           98 |           80 |           99 |                 0.878 |                       89 |                       63 |                       98 |                  0.896 |
| gpt-5.4-mini   |         100 |          30 |      0.915 |        0.943 |           92 |           68 |           98 |                 0.844 |                       79 |                       54 |                       91 |                  0.867 |
| gpt-5.4        |         100 |          30 |      0.921 |        0.948 |           92 |           74 |          100 |                 0.855 |                       78 |                       57 |                       92 |                  0.877 |
| gpt-6.1-terra  |         100 |          30 |      0.921 |        0.952 |           93 |           72 |           99 |                 0.854 |                       77 |                       60 |                       88 |                  0.876 |

### top-p vs min-p

| model        |   mean_sim_top_p |   pct_gt_0.8_top_p |   pct_gt_0.8_paper_scale_top_p |   mean_sim_min_p |   pct_gt_0.8_min_p |   pct_gt_0.8_paper_scale_min_p |
|:-------------|-----------------:|-------------------:|-------------------------------:|-----------------:|-------------------:|-------------------------------:|
| qwen2.5-0.5b |            0.818 |                 66 |                             35 |            0.769 |                 38 |                              2 |
| qwen2.5-1.5b |            0.836 |                 70 |                             50 |            0.784 |                 55 |                              8 |
| qwen3-1.7b   |            0.912 |                 91 |                             76 |            0.887 |                 84 |                             71 |

## E2 ma trận giữa các mô hình

|                |   qwen2.5-0.5b |   qwen2.5-1.5b |   qwen3-1.7b |   smollm2-1.7b |   olmo2-1b |   tinyllama-1.1b |   gpt-4o-mini |   gpt-4.1-mini |   gpt-5.4-mini |   gpt-5.4 |   gpt-6.1-terra |
|:---------------|---------------:|---------------:|-------------:|---------------:|-----------:|-----------------:|--------------:|---------------:|---------------:|----------:|----------------:|
| qwen2.5-0.5b   |          0.818 |          0.803 |        0.817 |          0.805 |      0.799 |            0.786 |         0.806 |          0.801 |          0.786 |     0.782 |           0.762 |
| qwen2.5-1.5b   |          0.803 |          0.836 |        0.825 |          0.815 |      0.809 |            0.788 |         0.825 |          0.818 |          0.804 |     0.8   |           0.782 |
| qwen3-1.7b     |          0.817 |          0.825 |        0.912 |          0.843 |      0.835 |            0.812 |         0.855 |          0.86  |          0.843 |     0.835 |           0.808 |
| smollm2-1.7b   |          0.805 |          0.815 |        0.843 |          0.851 |      0.827 |            0.806 |         0.841 |          0.839 |          0.821 |     0.816 |           0.794 |
| olmo2-1b       |          0.799 |          0.809 |        0.835 |          0.827 |      0.844 |            0.8   |         0.837 |          0.836 |          0.818 |     0.814 |           0.794 |
| tinyllama-1.1b |          0.786 |          0.788 |        0.812 |          0.806 |      0.8   |            0.818 |         0.802 |          0.802 |          0.792 |     0.788 |           0.767 |
| gpt-4o-mini    |          0.806 |          0.825 |        0.855 |          0.841 |      0.837 |            0.802 |         0.927 |          0.888 |          0.856 |     0.849 |           0.836 |
| gpt-4.1-mini   |          0.801 |          0.818 |        0.86  |          0.839 |      0.836 |            0.802 |         0.888 |          0.934 |          0.869 |     0.868 |           0.848 |
| gpt-5.4-mini   |          0.786 |          0.804 |        0.843 |          0.821 |      0.818 |            0.792 |         0.856 |          0.869 |          0.915 |     0.889 |           0.854 |
| gpt-5.4        |          0.782 |          0.8   |        0.835 |          0.816 |      0.814 |            0.788 |         0.849 |          0.868 |          0.889 |     0.921 |           0.858 |
| gpt-6.1-terra  |          0.762 |          0.782 |        0.808 |          0.794 |      0.794 |            0.767 |         0.836 |          0.848 |          0.854 |     0.858 |           0.921 |

Trùng nguyên văn (cặp có chung ≥1 cụm 5 từ): trong cùng mô hình **56.8%**, giữa hai mô hình khác nhau **26.8%**.

### Top-N

|   N |   mean_unique_models |   max_unique_models |   mean_cross_model_ratio |   cross_ratio_if_indistinguishable |
|----:|---------------------:|--------------------:|-------------------------:|-----------------------------------:|
|   5 |                1.872 |               2.627 |                    0.336 |                              0.912 |
|  10 |                2.588 |               3.961 |                    0.393 |                              0.912 |
|  15 |                3.187 |               4.821 |                    0.44  |                              0.912 |
|  20 |                3.717 |               5.579 |                    0.48  |                              0.912 |
|  25 |                4.209 |               6.185 |                    0.517 |                              0.912 |
|  30 |                4.694 |               6.73  |                    0.555 |                              0.912 |
|  40 |                5.509 |               7.976 |                    0.622 |                              0.912 |
|  50 |                6.176 |               8.797 |                    0.671 |                              0.912 |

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
  179,
  151
 ]
}
```

## E3 Tiêu đề YouTube: kiểu prompt

| condition   |   intra_sim |   intra_cal |   distinct_2 |   n_ideas |   top_opening_share |   unique_title_ratio |
|:------------|------------:|------------:|-------------:|----------:|--------------------:|---------------------:|
| baseline    |       0.915 |       0.809 |        0.333 |     1.588 |               0.529 |                0.708 |
| diverse     |       0.869 |       0.705 |        0.486 |     2.639 |               0.349 |                0.918 |
| persona     |       0.8   |       0.55  |        0.652 |     6.585 |               0.224 |                0.984 |

Wilcoxon (so với baseline, cặp theo mô hình × chủ đề):

```
{
 "diverse": {
  "mean_diff": -0.046216003822557854,
  "pct_units_lower": 83.03030303030303,
  "wilcoxon_p": 4.2492218301338555e-40,
  "n": 330
 },
 "persona": {
  "mean_diff": -0.11495158130472356,
  "pct_units_lower": 98.7878787878788,
  "wilcoxon_p": 1.1579891726958351e-55,
  "n": 330
 }
}
```

Độ giống TB **giữa** các mô hình theo kiểu prompt: baseline = 0.876, diverse = 0.823, persona = 0.788

### Số mô hình gộp → số ý khác nhau

|   n_models |   baseline |   diverse |   persona |
|-----------:|-----------:|----------:|----------:|
|          1 |       1.59 |      2.64 |      6.58 |
|          2 |       2.17 |      4.58 |     10.61 |
|          3 |       2.79 |      6.45 |     13.67 |
|          4 |       3.3  |      8.16 |     16.59 |
|          5 |       3.71 |      9.71 |     19.01 |
|          6 |       4.19 |     11.53 |     20.98 |
|          7 |       4.68 |     13.19 |     23.69 |
|          8 |       5.17 |     14.61 |     25.43 |
|          9 |       5.48 |     16.23 |     27.58 |
|         10 |       5.91 |     17.71 |     29.59 |
|         11 |       6.23 |     19.1  |     31.7  |

### Baseline theo nhóm chủ đề (cos TB)

```
{
 "niche": 0.9382181991230357,
 "popular": 0.8817335296760905,
 "trending": 0.9251606263897635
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