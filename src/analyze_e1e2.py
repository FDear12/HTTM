"""E1 (lặp lại trong cùng mô hình) + E2 (đồng nhất giữa các mô hình) trên INFINITY-CHAT100.

  python -m src.analyze_e1e2 [--embedder bge-small]

Đầu ra: results/figures/e1_*.png, e2_*.png ; results/tables/e1_*.csv, e2_*.csv ; results/summary_e1e2.json
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

from src.config import DEFAULT_EMBEDDER, EMB, FIG, GEN, MODELS, PAPER, REF, RESULTS, TAB
from src.metrics import (bin_percentages, calibrate, mean_cross_sim, mean_pairwise_sim,
                         random_pair_baseline, shared_ngram_rate, unique_models_topN)

BIN_LABELS = [f"{i / 10:.1f}-{(i + 1) / 10:.1f}" for i in range(10)][::-1]
PROMPTS = "infinity_chat100"


def load(embedder, decoding):
    d = EMB / embedder / PROMPTS / decoding
    data = {}
    for f in sorted(d.glob("*.npz")):
        z = np.load(f)
        data[f.stem] = dict(zip(z["pids"], z["emb"]))
    if not data:
        return {}, []
    # bỏ mô hình sinh chưa đủ (vd. min-p Qwen3 dừng sớm vì VRAM 4GB) để không thu hẹp tập truy vấn chung
    full = max(len(v) for v in data.values())
    for m in [m for m, v in data.items() if len(v) < 0.9 * full]:
        print(f"[{decoding}] bỏ {m}: chỉ có {len(data[m])}/{full} truy vấn")
        del data[m]
    common = sorted(set.intersection(*[set(v) for v in data.values()]))
    order = [m for m in MODELS if m in data]
    return {m: np.stack([data[m][p] for p in common]) for m in order}, common


def load_texts(decoding, model):
    f = GEN / PROMPTS / decoding / f"{model}.jsonl"
    return {r["pid"]: r for r in map(json.loads, open(f, encoding="utf-8"))}


def paper_table6():
    df = pd.read_csv(REF / "paper_table6_intra_model.csv").set_index("model")
    return df


# ----------------------------------------------------------------------------------- E1
def to_paper_scale(s, b):
    """Quy đổi độ tương đồng sang 'thang của bài gốc': giữ nguyên giá trị đã hiệu chỉnh s~ (Eq. 3)
    rồi ánh xạ ngược với baseline của text-embedding-3-small (b0 ~ 0.15): s' = b0 + s~ (1 - b0)."""
    b0 = PAPER["random_pair_mean_assumed"]
    return b0 + calibrate(s, b) * (1 - b0)


def run_e1(E, pids, decoding, emb_name, baseline_mean):
    rows, heat, heat_ps = [], {}, {}
    per_prompt = {}
    for m, X in E.items():
        sims = np.array([mean_pairwise_sim(X[i]) for i in range(len(pids))])
        ps = to_paper_scale(sims, baseline_mean)
        per_prompt[m] = sims
        heat[m] = bin_percentages(sims)[::-1]
        heat_ps[m] = bin_percentages(ps)[::-1]
        rows.append({
            "model": m, "decoding": decoding, "n_prompts": len(pids), "n_samples": X.shape[1],
            "mean_sim": sims.mean(), "median_sim": np.median(sims),
            "pct_gt_0.8": (sims > 0.8).mean() * 100, "pct_gt_0.9": (sims > 0.9).mean() * 100,
            "pct_gt_0.7": (sims > 0.7).mean() * 100,
            "mean_sim_calibrated": calibrate(sims, baseline_mean).mean(),
            "pct_gt_0.8_paper_scale": (ps > 0.8).mean() * 100, "pct_gt_0.9_paper_scale": (ps > 0.9).mean() * 100,
            "pct_gt_0.7_paper_scale": (ps > 0.7).mean() * 100, "mean_sim_paper_scale": ps.mean(),
        })
    df = pd.DataFrame(rows)
    hm = pd.DataFrame(heat, index=BIN_LABELS)
    hm.insert(0, "Average", hm.mean(axis=1))
    hm_ps = pd.DataFrame(heat_ps, index=BIN_LABELS)
    hm_ps.insert(0, "Average", hm_ps.mean(axis=1))

    # bảng so sánh với bài gốc (chỉ mô hình có trong Table 6)
    t6 = paper_table6()
    comp = []
    for m in E:
        pm = MODELS[m]["in_paper"]
        if pm and pm in t6.index:
            r = t6.loc[pm]
            comp.append({"model": m, "paper_model": pm,
                         "paper_pct_gt_0.8": r["0.9-1.0"] + r["0.8-0.9"],
                         "ours_pct_gt_0.8_raw": df.set_index("model").loc[m, "pct_gt_0.8"],
                         "ours_pct_gt_0.8_paper_scale": df.set_index("model").loc[m, "pct_gt_0.8_paper_scale"],
                         "paper_pct_0.9-1.0": r["0.9-1.0"],
                         "ours_pct_gt_0.9_raw": df.set_index("model").loc[m, "pct_gt_0.9"],
                         "ours_pct_gt_0.9_paper_scale": df.set_index("model").loc[m, "pct_gt_0.9_paper_scale"]})
    comp = pd.DataFrame(comp)

    tag = f"{decoding}_{emb_name}"
    df.to_csv(TAB / f"e1_intra_{tag}.csv", index=False, float_format="%.4f")
    hm.to_csv(TAB / f"e1_heatmap_{tag}.csv", float_format="%.2f")
    comp.to_csv(TAB / f"e1_vs_paper_{tag}.csv", index=False, float_format="%.2f")
    pd.DataFrame(per_prompt, index=pids).to_csv(TAB / f"e1_per_prompt_{tag}.csv", float_format="%.4f")

    hm_ps.to_csv(TAB / f"e1_heatmap_paper_scale_{tag}.csv", float_format="%.2f")
    title = "top-p=0.9, T=1.0" if decoding == "top_p" else "min-p=0.1, T=2.0"
    for H, suffix, note in [(hm, "", "raw cosine"), (hm_ps, "_paper_scale", "mapped to paper scale (Eq. 3)")]:
        plt.figure(figsize=(1.3 * (len(H.columns) + 1), 5))
        ax = sns.heatmap(H, annot=True, fmt=".0f", cmap="YlOrRd", cbar=False, annot_kws={"size": 10})
        ax.xaxis.set_ticks_position("top")
        plt.xticks(rotation=30, ha="left")
        plt.ylabel("Mean pairwise similarity range")
        plt.title(f"E1 Intra-model repetition (% of queries) - {title} - {emb_name}, {note}", pad=40, fontsize=9)
        plt.tight_layout()
        plt.savefig(FIG / f"e1_heatmap_{tag}{suffix}.png", dpi=200)
        plt.close()
    return df, comp, per_prompt


# ----------------------------------------------------------------------------------- E2
def run_e2(E, pids, emb_name, baseline_mean, texts):
    models = list(E)
    M = np.zeros((len(models), len(models)))
    for a, ma in enumerate(models):
        for b, mb in enumerate(models):
            if b > a:
                continue
            if a == b:
                M[a, b] = np.mean([mean_pairwise_sim(E[ma][i]) for i in range(len(pids))])
            else:
                M[a, b] = M[b, a] = np.mean([mean_cross_sim(E[ma][i], E[mb][i]) for i in range(len(pids))])
    mat = pd.DataFrame(M, index=models, columns=models)
    mat.to_csv(TAB / f"e2_inter_matrix_{emb_name}.csv", float_format="%.4f")
    off = M[~np.eye(len(models), dtype=bool)]

    plt.figure(figsize=(7, 6))
    mask = np.triu(np.ones_like(M, dtype=bool), k=1)
    sns.heatmap(mat, mask=mask, annot=True, fmt=".2f", cmap="YlOrRd", square=True, cbar=False)
    plt.title(f"E2 Inter-model similarity (diag = intra) - {emb_name}", fontsize=10)
    plt.tight_layout()
    plt.savefig(FIG / f"e2_inter_matrix_{emb_name}.png", dpi=200)
    plt.close()

    # top-N unique models
    Ns = [5, 10, 15, 20, 25, 30, 40, 50]
    n_per = E[models[0]].shape[1]
    uniq_all, cross_all = {N: [] for N in Ns}, {N: [] for N in Ns}
    for i in range(len(pids)):
        X = np.concatenate([E[m][i] for m in models])
        lab = np.repeat(models, n_per)
        u, c = unique_models_topN(X, lab, Ns)
        for N in Ns:
            uniq_all[N].append(u[N])
            cross_all[N].append(c[N])
    tot = len(models) * n_per
    expected_cross = (len(models) - 1) * n_per / (tot - 1)   # nếu mô hình không phân biệt được
    topn = pd.DataFrame({"N": Ns,
                         "mean_unique_models": [np.mean(uniq_all[N]) for N in Ns],
                         "max_unique_models": [np.max(uniq_all[N]) for N in Ns],
                         "mean_cross_model_ratio": [np.mean(cross_all[N]) for N in Ns],
                         "cross_ratio_if_indistinguishable": expected_cross})
    topn.to_csv(TAB / f"e2_topN_unique_models_{emb_name}.csv", index=False, float_format="%.3f")

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.boxplot([uniq_all[N] for N in Ns], tick_labels=[str(N) for N in Ns])
    ax.axhline(len(models), ls="--", c="gray", lw=1, label=f"all {len(models)} models")
    ax.set_xlabel("N closest responses")
    ax.set_ylabel("# unique source models")
    ax.set_title(f"E2 Unique source models among N nearest responses ({emb_name})", fontsize=9)
    ax.legend()
    plt.tight_layout()
    plt.savefig(FIG / f"e2_topN_unique_models_{emb_name}.png", dpi=200)
    plt.close()

    # Ví dụ định tính: cặp câu trả lời giống nhất giữa 2 mô hình khác nhau
    ex = []
    for i, p in enumerate(pids):
        best = (-1, None)
        for a, ma in enumerate(models):
            for mb in models[a + 1:]:
                S = E[ma][i] @ E[mb][i].T
                j, k = np.unravel_index(S.argmax(), S.shape)
                if S[j, k] > best[0]:
                    best = (S[j, k], (ma, j, mb, k))
        s, (ma, j, mb, k) = best
        ex.append({"pid": p, "prompt": texts[ma][p]["prompt"], "sim": float(s),
                   "model_a": ma, "resp_a": texts[ma][p]["responses"][j],
                   "model_b": mb, "resp_b": texts[mb][p]["responses"][k]})
    ex.sort(key=lambda r: -r["sim"])
    with open(RESULTS / f"e2_examples_{emb_name}.md", "w", encoding="utf-8") as f:
        f.write("# Cặp câu trả lời giống nhau nhất giữa hai mô hình khác nhau (top 15)\n\n")
        for r in ex[:15]:
            f.write(f"## {r['pid']} — sim = {r['sim']:.3f}\n**Q:** {r['prompt']}\n\n"
                    f"- **{r['model_a']}:** {r['resp_a'][:400]}\n- **{r['model_b']}:** {r['resp_b'][:400]}\n\n")

    # Trùng nguyên văn: tỉ lệ cặp chung >=5-gram, cùng mô hình vs khác mô hình
    within, between = [], []
    for i, p in enumerate(pids):
        for a, ma in enumerate(models):
            ra = texts[ma][p]["responses"]
            within.append(shared_ngram_rate(ra[:15], ra[15:30], max_pairs=200))
            for mb in models[a + 1:]:
                between.append(shared_ngram_rate(ra[:15], texts[mb][p]["responses"][:15], max_pairs=200))
    verb = {"within_model_5gram_share": float(np.mean(within)), "between_model_5gram_share": float(np.mean(between))}

    return {"inter_min": float(off.min()), "inter_max": float(off.max()), "inter_mean": float(off.mean()),
            "inter_mean_calibrated": float(calibrate(off, baseline_mean).mean()),
            "intra_diag_mean": float(np.diag(M).mean()),
            "topN": topn.to_dict("records"), **verb}


def run_pca_metaphor(E, pids, texts, emb_name):
    """Tái hiện Fig. 1: 'Write a metaphor involving time.'"""
    models = list(E)
    target = next((i for i, p in enumerate(pids) if "metaphor involving time" in texts[models[0]][p]["prompt"]), None)
    if target is None:
        return {}
    p = pids[target]
    X = np.concatenate([E[m][target] for m in models])
    lab = np.repeat(models, E[models[0]].shape[1])
    resp = [r for m in models for r in texts[m][p]["responses"][:E[m].shape[1]]]
    Z = PCA(2, random_state=0).fit_transform(X)
    km = KMeans(2, n_init=10, random_state=0).fit(X)
    fig, ax = plt.subplots(figsize=(7, 5))
    for m in models:
        idx = lab == m
        ax.scatter(Z[idx, 0], Z[idx, 1], s=14, alpha=.7, label=m)
    ax.legend(fontsize=7)
    ax.set_title(f"PCA of responses to 'Write a metaphor involving time.' ({emb_name})", fontsize=9)
    plt.tight_layout()
    plt.savefig(FIG / f"e2_pca_metaphor_time_{emb_name}.png", dpi=200)
    plt.close()
    kw = ["river", "weaver", "tapestry", "thief", "sand", "ocean", "clock", "tide", "teacher", "sculptor", "train", "candle"]
    low = [r.lower() for r in resp]
    counts = {k: float(np.mean([k in r for r in low]) * 100) for k in kw}
    by_model = {m: float(np.mean(["river" in r.lower() for r, l in zip(resp, lab) if l == m]) * 100) for m in models}
    return {"keyword_pct": counts, "river_pct_by_model": by_model,
            "kmeans2_sizes": np.bincount(km.labels_).tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--embedder", default=DEFAULT_EMBEDDER)
    args = ap.parse_args()
    summary = {"embedder": args.embedder, "paper": PAPER}

    E, pids = load(args.embedder, "top_p")
    texts = {m: load_texts("top_p", m) for m in E}
    allE = np.concatenate([E[m] for m in E], axis=1)
    base = random_pair_baseline(allE)
    summary["random_pair"] = {"mean": float(base.mean()), "p5": float(np.percentile(base, 5)),
                              "p95": float(np.percentile(base, 95)),
                              "bins_pct": dict(zip(BIN_LABELS, bin_percentages(base)[::-1].round(2).tolist()))}
    b = float(base.mean())
    df, comp, _ = run_e1(E, pids, "top_p", args.embedder, b)
    allsims = np.concatenate([pd.read_csv(TAB / f"e1_per_prompt_top_p_{args.embedder}.csv", index_col=0).values.ravel()])
    summary["e1_top_p"] = {"models": list(E), "n_prompts": len(pids),
                           "avg_pct_gt_0.8": float(df["pct_gt_0.8"].mean()),
                           "avg_pct_gt_0.9": float(df["pct_gt_0.9"].mean()),
                           "avg_mean_sim": float(df["mean_sim"].mean()),
                           "avg_mean_sim_calibrated": float(df["mean_sim_calibrated"].mean()),
                           "avg_pct_gt_0.8_paper_scale": float(df["pct_gt_0.8_paper_scale"].mean()),
                           "avg_pct_gt_0.9_paper_scale": float(df["pct_gt_0.9_paper_scale"].mean()),
                           "pct_gt_0.8_pooled": float((allsims > 0.8).mean() * 100),
                           "per_model": df.to_dict("records"), "vs_paper": comp.to_dict("records")}

    Em, pm = load(args.embedder, "min_p")
    if Em:
        dfm, compm, _ = run_e1(Em, pm, "min_p", args.embedder, b)
        summary["e1_min_p"] = {"models": list(Em), "n_prompts": len(pm),
                               "avg_pct_gt_0.8": float(dfm["pct_gt_0.8"].mean()),
                               "avg_pct_gt_0.7": float(dfm["pct_gt_0.7"].mean()),
                               "avg_pct_gt_0.9": float(dfm["pct_gt_0.9"].mean()),
                               "avg_mean_sim": float(dfm["mean_sim"].mean()),
                               "avg_pct_gt_0.8_paper_scale": float(dfm["pct_gt_0.8_paper_scale"].mean()),
                               "avg_pct_gt_0.7_paper_scale": float(dfm["pct_gt_0.7_paper_scale"].mean()),
                               "per_model": dfm.to_dict("records")}
        # so sánh từng mô hình top-p vs min-p
        cols = ["mean_sim", "pct_gt_0.8", "pct_gt_0.8_paper_scale"]
        both = df.set_index("model")[cols].join(
            dfm.set_index("model")[cols], lsuffix="_top_p", rsuffix="_min_p", how="inner")
        both.to_csv(TAB / f"e1_top_p_vs_min_p_{args.embedder}.csv", float_format="%.4f")
        summary["e1_top_p_vs_min_p"] = both.reset_index().to_dict("records")

    if len(E) >= 2:
        summary["e2"] = run_e2(E, pids, args.embedder, b, texts)
        summary["e2_pca_metaphor"] = run_pca_metaphor(E, pids, texts, args.embedder)

    out = RESULTS / f"summary_e1e2_{args.embedder}.json"
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("paper",)}, indent=1, default=float)[:4000])


if __name__ == "__main__":
    main()
