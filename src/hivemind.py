"""Lõi 'Hivemind Detector' dùng chung cho app demo: nhận danh sách (nguồn, văn bản) -> báo cáo."""
import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage

from src.embed import embed_texts
from src.metrics import calibrate, distinct_n, opening_concentration

# baseline cặp ngẫu nhiên (đo trên INFINITY-CHAT100, bge-small); cập nhật từ results nếu có
DEFAULT_BASELINE = {"bge-small": 0.45, "minilm": 0.05, "openai-3-small": 0.15}


def analyze(items, embedder="bge-small", threshold=0.2, baseline=None, E=None):
    """items: list[(source, text)]. Trả về dict gồm ma trận, cụm, đại diện mỗi cụm, điểm hivemind.
    E: embedding đã tính sẵn (đã chuẩn hoá L2, cùng thứ tự items); None thì tự tính."""
    texts = [t for _, t in items]
    srcs = np.array([s for s, _ in items])
    if E is None:
        E = embed_texts(texts, embedder)
    S = E @ E.T
    n = len(texts)
    iu = np.triu_indices(n, 1)
    mean_sim = float(S[iu].mean()) if n > 1 else 1.0
    b = baseline if baseline is not None else DEFAULT_BASELINE.get(embedder, 0.0)
    if n > 1:
        labels = fcluster(linkage(E, "average", metric="cosine"), t=threshold, criterion="distance")
    else:
        labels = np.array([1])
    clusters = []
    for c in np.unique(labels):
        idx = np.where(labels == c)[0]
        centroid = E[idx].mean(0)
        rep = idx[np.argmax(E[idx] @ centroid)]
        clusters.append({"cluster": int(c), "size": int(len(idx)), "sources": sorted(set(srcs[idx])),
                         "representative": texts[rep], "rep_source": str(srcs[rep]), "members": idx.tolist()})
    clusters.sort(key=lambda c: -c["size"])
    # cross-source similarity
    uniq = list(dict.fromkeys(srcs))
    M = np.zeros((len(uniq), len(uniq)))
    for a, sa in enumerate(uniq):
        for bb, sb in enumerate(uniq):
            A, B = E[srcs == sa], E[srcs == sb]
            if a == bb:
                sub = A @ A.T
                M[a, bb] = sub[np.triu_indices(len(A), 1)].mean() if len(A) > 1 else 1.0
            else:
                M[a, bb] = (A @ B.T).mean()
    oc, head = opening_concentration(texts)
    cal = float(calibrate(mean_sim, b))
    diversity_ratio = len(clusters) / n          # 1 = mọi phương án đều là ý riêng
    hivemind_score = float(np.clip(100 * (0.5 * max(cal, 0) + 0.5 * (1 - diversity_ratio)), 0, 100))
    return {"E": E, "S": S, "labels": labels, "clusters": clusters, "mean_sim": mean_sim,
            "mean_sim_calibrated": cal, "n_ideas": len(clusters), "n": n, "diversity_ratio": diversity_ratio,
            "hivemind_score": hivemind_score, "distinct_2": distinct_n(texts, 2),
            "top_opening": head, "top_opening_share": oc, "source_matrix": M, "sources": uniq}


def verdict(score):
    if score >= 60:
        return "🔴 Hivemind mạnh: các phương án gần như cùng một ý. Đừng dùng nguyên văn — hãy tự viết lại hoặc yêu cầu góc nhìn khác."
    if score >= 35:
        return "🟠 Khá đồng nhất: có vài ý khác nhau nhưng phần lớn na ná. Chọn đại diện mỗi cụm và tự bổ sung."
    return "🟢 Đa dạng tốt: các phương án thực sự khác nhau."
