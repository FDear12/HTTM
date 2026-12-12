"""Các chỉ số đo độ đồng nhất (homogeneity). Embedding đầu vào đã chuẩn hoá L2.

Ký hiệu: e_i là embedding câu trả lời i, cos(e_i, e_j) = e_i . e_j.
"""
import itertools
import math
import re
from collections import Counter

import numpy as np


# --------------------------------------------------------------------------- (1) intra-model
def mean_pairwise_sim(E):
    """S_intra(q, m) = 2/(n(n-1)) * sum_{i<j} cos(e_i, e_j)   [Eq. 1]"""
    S = E @ E.T
    iu = np.triu_indices(len(E), k=1)
    return float(S[iu].mean())


def bin_percentages(values, bins=10):
    """Phần trăm truy vấn rơi vào từng khoảng [0.0-0.1), ..., [0.9-1.0] (như Fig. 4 bài gốc)."""
    counts, _ = np.histogram(np.clip(values, 0, 1), bins=bins, range=(0, 1))
    return counts / max(len(values), 1) * 100


# --------------------------------------------------------------------------- (2) inter-model
def mean_cross_sim(A, B):
    """S_inter(q, a, b) = 1/(n_a n_b) * sum_i sum_j cos(a_i, b_j)   [Eq. 2]"""
    return float((A @ B.T).mean())


def random_pair_baseline(all_E, n_pairs=20000, seed=0):
    """Độ tương đồng của các cặp câu trả lời ngẫu nhiên thuộc các truy vấn KHÁC nhau.
    all_E: (n_prompts, n_samples, d). Dùng để hiệu chỉnh thang đo của từng embedder."""
    rng = np.random.default_rng(seed)
    P, N, _ = all_E.shape
    p1, p2 = rng.integers(0, P, n_pairs), rng.integers(0, P, n_pairs)
    keep = p1 != p2
    p1, p2 = p1[keep], p2[keep]
    s1, s2 = rng.integers(0, N, len(p1)), rng.integers(0, N, len(p2))
    return np.einsum("ij,ij->i", all_E[p1, s1], all_E[p2, s2])


def calibrate(s, b):
    """Độ tương đồng đã hiệu chỉnh theo baseline: s~ = (s - b) / (1 - b)   [Eq. 3]
    b = trung bình cos của cặp ngẫu nhiên. s~ = 0: giống như hai câu trả lời không liên quan;
    s~ = 1: trùng hệt. Cho phép so sánh tương đối giữa các embedder khác nhau."""
    return (np.asarray(s) - b) / (1 - b)


# --------------------------------------------------------------------------- (3) top-N unique models
def unique_models_topN(E, labels, Ns):
    """Với mỗi câu trả lời, lấy N láng giềng gần nhất (trừ chính nó) trong tập gộp mọi mô hình,
    đếm số mô hình khác nhau; lấy trung bình trên các câu trả lời.  [Eq. 4]
    Đồng thời trả về tỉ lệ láng giềng đến từ mô hình KHÁC (cross-model neighbour ratio)."""
    labels = np.asarray(labels)
    S = E @ E.T
    np.fill_diagonal(S, -np.inf)
    order = np.argsort(-S, axis=1)
    uniq, cross = {}, {}
    for N in Ns:
        nb = labels[order[:, :N]]
        uniq[N] = float(np.mean([len(set(r)) for r in nb]))
        cross[N] = float(np.mean(nb != labels[:, None]))
    return uniq, cross


# --------------------------------------------------------------------------- (4) lexical
def tokens(s):
    return re.findall(r"[a-z0-9']+", s.lower())


def distinct_n(texts, n=2):
    """distinct-n = số n-gram khác nhau / tổng số n-gram   [Eq. 5]"""
    grams = [tuple(t[i:i + n]) for s in texts for t in [tokens(s)] for i in range(len(t) - n + 1)]
    return len(set(grams)) / max(len(grams), 1)


def opening_concentration(texts, k=2):
    """Tỉ lệ câu dùng cụm mở đầu (k từ đầu) phổ biến nhất -> đo 'công thức' lặp lại."""
    heads = [" ".join(tokens(s)[:k]) for s in texts if tokens(s)]
    if not heads:
        return 0.0, ""
    head, c = Counter(heads).most_common(1)[0]
    return c / len(heads), head


def shared_ngram_rate(texts_a, texts_b, n=5, max_pairs=2000, seed=0):
    """Tỉ lệ cặp (a, b) có chung ít nhất một n-gram dài n từ (trùng nguyên văn)."""
    rng = np.random.default_rng(seed)
    ga = [set(zip(*[tokens(s)[i:] for i in range(n)])) for s in texts_a]
    gb = [set(zip(*[tokens(s)[i:] for i in range(n)])) for s in texts_b]
    pairs = list(itertools.product(range(len(ga)), range(len(gb))))
    if len(pairs) > max_pairs:
        pairs = [pairs[i] for i in rng.choice(len(pairs), max_pairs, replace=False)]
    return float(np.mean([bool(ga[i] & gb[j]) for i, j in pairs])) if pairs else 0.0


# --------------------------------------------------------------------------- (5) ideas / clusters
def n_clusters(E, threshold):
    """Số 'ý tưởng' khác nhau: phân cụm agglomerative (average linkage, khoảng cách cosine),
    cắt ở ngưỡng khoảng cách `threshold`."""
    if len(E) < 2:
        return len(E)
    from scipy.cluster.hierarchy import fcluster, linkage
    Z = linkage(E, method="average", metric="cosine")
    return int(fcluster(Z, t=threshold, criterion="distance").max())


def shannon_entropy(labels, classes=(1, 2, 3, 4, 5)):
    """H = -sum_c p_c log2 p_c   [Eq. 6] (độ bất đồng giữa 25 người chấm)."""
    c = Counter(labels)
    tot = len(labels)
    return -sum((c[k] / tot) * math.log2(c[k] / tot) for k in classes if c[k])
