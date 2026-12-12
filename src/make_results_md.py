"""Gom các summary_*.json thành results/RESULTS.md (bảng so sánh với bài gốc).

  python -m src.make_results_md [--embedder bge-small]
"""
import argparse
import json
import time

import pandas as pd

from src.config import DEFAULT_EMBEDDER, PAPER, RESULTS, TAB


def f(x, d=1):
    return "—" if x is None else (f"{x:.{d}f}" if isinstance(x, (int, float)) else str(x))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--embedder", default=DEFAULT_EMBEDDER)
    a = ap.parse_args()
    L = [f"# Kết quả thí nghiệm (embedder: `{a.embedder}`)\n",
         f"_Tự sinh bởi `python -m src.make_results_md` lúc {time.strftime('%Y-%m-%d %H:%M')}. "
         "Không sửa tay, chạy lại script để cập nhật._\n"]
    s12 = RESULTS / f"summary_e1e2_{a.embedder}.json"
    if s12.exists():
        S = json.loads(s12.read_text(encoding="utf-8"))
        e1, rp = S["e1_top_p"], S["random_pair"]
        e1m, e2 = S.get("e1_min_p"), S.get("e2", {})
        L += ["## Bảng tổng hợp so sánh với bài gốc\n",
              "| Chỉ số | Bài gốc | Nhóm (cos thô) | Nhóm (quy đổi thang gốc, Eq.3) | Cùng xu hướng? |", "|---|---|---|---|---|",
              f"| Cặp ngẫu nhiên khác truy vấn: cos TB | ≈0.15 (100% trong 0.1–0.2) | {f(rp['mean'], 3)} | 0.15 (theo định nghĩa) | thang khác → cần hiệu chỉnh |",
              f"| E1 top-p: % truy vấn có cos TB > 0.8 | 79 (25 MH chính) / 70.1 (TB mọi MH) | {f(e1['avg_pct_gt_0.8'])} | {f(e1['avg_pct_gt_0.8_paper_scale'])} | |",
              f"| E1 top-p: % > 0.9 | 33.7 (TB mọi MH) | {f(e1['avg_pct_gt_0.9'])} | {f(e1['avg_pct_gt_0.9_paper_scale'])} | |"]
        if e1m:
            L += [f"| E1 min-p: % > 0.8 | 61.2 | {f(e1m['avg_pct_gt_0.8'])} | {f(e1m['avg_pct_gt_0.8_paper_scale'])} | |",
                  f"| E1 min-p: % > 0.7 | 81.0 | {f(e1m['avg_pct_gt_0.7'])} | {f(e1m['avg_pct_gt_0.7_paper_scale'])} | |"]
        if e2:
            b0, b = PAPER["random_pair_mean_assumed"], rp["mean"]
            ps = lambda v: b0 + (v - b) / (1 - b) * (1 - b0)
            top50 = next((r for r in e2["topN"] if r["N"] == 50), e2["topN"][-1])
            L += [f"| E2 cos TB giữa các mô hình | 0.71–0.82 | {f(e2['inter_min'], 3)}–{f(e2['inter_max'], 3)} | {f(ps(e2['inter_min']), 3)}–{f(ps(e2['inter_max']), 3)} | |",
                  f"| E2 số MH khác nhau trong top-50 | ≈8 / 25 MH (32%) | {f(top50['mean_unique_models'], 2)} / {len(e1['models'])} MH ({f(top50['mean_unique_models'] / len(e1['models']) * 100, 0)}%) | — | |",
                  f"| E2 tỉ lệ láng giềng (top-50) từ MH khác | — | {f(top50['mean_cross_model_ratio'] * 100)}% (nếu không phân biệt được: {f(top50['cross_ratio_if_indistinguishable'] * 100)}%) | — | |"]
            pca = S.get("e2_pca_metaphor", {})
            if pca:
                L.append(f"| 'Metaphor about time': % câu có 'river' | cụm chính 'time is a river' | {f(pca['keyword_pct']['river'])}% | — | |")
        L += ["", f"Mô hình: {', '.join(e1['models'])} · {e1['n_prompts']} truy vấn · 30 mẫu/truy vấn.\n",
              "## E1 theo từng mô hình so với Table 6 của bài gốc\n"]
        p = TAB / f"e1_vs_paper_top_p_{a.embedder}.csv"
        if p.exists():
            L += [pd.read_csv(p).round(1).to_markdown(index=False), ""]
        p = TAB / f"e1_intra_top_p_{a.embedder}.csv"
        if p.exists():
            L += ["### Toàn bộ mô hình (top-p)\n", pd.read_csv(p).drop(columns=["decoding"]).round(3).to_markdown(index=False), ""]
        p = TAB / f"e1_top_p_vs_min_p_{a.embedder}.csv"
        if p.exists():
            L += ["### top-p vs min-p\n", pd.read_csv(p).round(3).to_markdown(index=False), ""]
        if e2:
            L += ["## E2 ma trận giữa các mô hình\n",
                  pd.read_csv(TAB / f"e2_inter_matrix_{a.embedder}.csv", index_col=0).round(3).to_markdown(), "",
                  f"Trùng nguyên văn (cặp có chung ≥1 cụm 5 từ): trong cùng mô hình **{f(e2['within_model_5gram_share'] * 100)}%**, "
                  f"giữa hai mô hình khác nhau **{f(e2['between_model_5gram_share'] * 100)}%**.\n",
                  "### Top-N\n", pd.read_csv(TAB / f"e2_topN_unique_models_{a.embedder}.csv").round(3).to_markdown(index=False), ""]
            if S.get("e2_pca_metaphor"):
                L += ["### 'Write a metaphor involving time.'\n", "```", json.dumps(S["e2_pca_metaphor"], indent=1), "```", ""]

    s3 = RESULTS / f"summary_e3_{a.embedder}.json"
    if s3.exists():
        S3 = json.loads(s3.read_text(encoding="utf-8"))
        L += ["## E3 Tiêu đề YouTube: kiểu prompt\n", pd.DataFrame(S3["by_condition"]).round(3).to_markdown(index=False), "",
              "Wilcoxon (so với baseline, cặp theo mô hình × chủ đề):\n", "```", json.dumps(S3["wilcoxon_vs_baseline"], indent=1), "```",
              "", "Độ giống TB **giữa** các mô hình theo kiểu prompt: " +
              ", ".join(f"{k} = {v:.3f}" for k, v in S3["inter_model_by_condition"].items()), "",
              "### Số mô hình gộp → số ý khác nhau\n", pd.DataFrame(S3["idea_curve"]).round(2).to_markdown(index=False), "",
              "### Baseline theo nhóm chủ đề (cos TB)\n", "```", json.dumps(S3["baseline_by_group"], indent=1), "```",
              "### Cụm mở đầu phổ biến nhất (baseline)\n", pd.DataFrame(S3["top_openings"]).round(2).to_markdown(index=False), ""]
        if S3.get("e4_human_vs_llm"):
            L += ["## E4 Tiêu đề người viết vs LLM\n", "```", json.dumps(S3["e4_human_vs_llm"], indent=1), "```", ""]
    s5 = RESULTS / "summary_e5.json"
    if s5.exists():
        L += ["## E5 Hiệu chỉnh với điểm người (Spearman ρ)\n",
              pd.read_csv(TAB / "e5_spearman_subsets.csv").pivot(index="subset", columns="scorer", values="spearman")
              .round(3).to_markdown(), ""]
    L += ["## Hình\n"] + [f"- `figures/{p.name}`" for p in sorted((RESULTS / "figures").glob("*.png"))]
    name = "RESULTS.md" if a.embedder == DEFAULT_EMBEDDER else f"RESULTS_{a.embedder}.md"
    (RESULTS / name).write_text("\n".join(L), encoding="utf-8")
    print("wrote results/" + name)


if __name__ == "__main__":
    main()
