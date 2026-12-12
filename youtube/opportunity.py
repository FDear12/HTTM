"""Ghép 'độ trùng lặp trong tiêu đề AI' (Hivemind) với 'mức quan tâm trên Google Trends' -> xếp hạng keyword.

Ba khái niệm KHÁC nhau, không gộp làm một:
  - Khác biệt (novelty)  = 100 − % tiêu đề AI có chứa keyword      (từ phân tích Hivemind)
  - Nhu cầu  (demand)    = chỉ số Trends trung bình 1 tháng, 0–100  (tương đối trong cùng lượt so sánh)
  - Xu hướng (trend)     = 7 ngày cuối so với 7 ngày đầu (%)
  - Cạnh tranh trên YouTube: CHƯA đo (cần E4: tiêu đề video thật).
Điểm cơ hội = căn( khác biệt × nhu cầu_log ) -> chỉ cao khi CẢ HAI cùng cao.
"""
import numpy as np
import pandas as pd

from youtube.trends_fetch import explore_url, summarize


def label(row):
    if row["share_all"] >= 40:
        return "🔴 Phổ biến – AI nào cũng nghĩ ra, dễ đụng hàng"
    if pd.isna(row["demand"]):
        return "❔ Chưa có dữ liệu Trends"
    if row["demand"] < 1:
        return "⚪ Khác biệt nhưng gần như không ai tìm"
    if pd.notna(row["trend_pct"]) and row["trend_pct"] >= 10:
        return "⭐ Khác biệt và đang tăng"
    return "🟢 Khác biệt, có người tìm"


def rank(kw, trends):
    """kw: bảng keyword của 1 chủ đề (từ keywords.csv / keyword_table). trends: chuỗi ngày (topic, keyword, date, value)."""
    kw = kw.copy()
    s = summarize(trends) if len(trends) else pd.DataFrame(columns=["keyword", "demand", "peak", "trend_pct"])
    kw = kw.merge(s[["keyword", "demand", "peak", "trend_pct"]], on="keyword", how="left")
    kw["novelty"] = (100 - kw["share_all"]).clip(0, 100)
    mx = kw["demand"].max()
    dem = 100 * np.log1p(kw["demand"].fillna(0)) / np.log1p(mx) if mx and mx > 0 else kw["demand"].fillna(0) * 0
    kw["score"] = np.sqrt(kw["novelty"] * dem).round(1)
    kw["label"] = kw.apply(label, axis=1)
    kw["trends_url"] = kw["keyword"].map(lambda k: explore_url([k]))
    return kw.sort_values("score", ascending=False)
