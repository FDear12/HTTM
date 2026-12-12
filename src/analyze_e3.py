"""E3: Đồng nhất trong tiêu đề YouTube do LLM viết + hiệu quả của 'diversity prompting'.
E4 (tuỳ chọn): so với tiêu đề thật do người viết (data/raw/youtube_titles.jsonl).

  python -m src.analyze_e3 [--embedder bge-small] [--idea-threshold 0.2]

Đơn vị phân tích: (mô hình, chủ đề, điều kiện) -> 30 tiêu đề.
"""
import argparse
import itertools
import json
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import wilcoxon

from src.config import DEFAULT_EMBEDDER, EMB, FIG, GEN, MODELS, RAW, RESULTS, SEED, TAB
from src.embed import clean_title, embed_texts
from src.metrics import (calibrate, distinct_n, mean_cross_sim, mean_pairwise_sim, n_clusters,
                         opening_concentration, random_pair_baseline, tokens)

PROMPTS = "creator_prompts"
CONDS = ["baseline", "diverse", "persona"]


def load(embedder):
    rows = []
    for f in sorted((GEN / PROMPTS / "top_p").glob("*.jsonl")):
        z = np.load(EMB / embedder / PROMPTS / "top_p" / f"{f.stem}.npz")
        emb = dict(zip(z["pids"], z["emb"]))
        for r in map(json.loads, open(f, encoding="utf-8")):
            if r["pid"] in emb:
                r["titles"] = [clean_title(t) for t in r["responses"]][:emb[r["pid"]].shape[0]]
                r["E"] = emb[r["pid"]]
                rows.append(r)
    return rows


def idea_curve(by_model, threshold, rng, reps=30):
    """Số cụm ý tưởng khi gộp tiêu đề từ k mô hình (k = 1..M), trung bình trên các tổ hợp ngẫu nhiên."""
    models = list(by_model)
    out = {}
    for k in range(1, len(models) + 1):
        combos = list(itertools.combinations(models, k))
        if len(combos) > reps:
            combos = [combos[i] for i in rng.choice(len(combos), reps, replace=False)]
        out[k] = float(np.mean([n_clusters(np.concatenate([by_model[m] for m in c]), threshold) for c in combos]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--embedder", default=DEFAULT_EMBEDDER)
    ap.add_argument("--idea-threshold", type=float, default=0.2,
                    help="khoảng cách cosine để coi 2 tiêu đề là cùng một ý (0.2 ~ sim 0.8)")
    args = ap.parse_args()
    rng = np.random.default_rng(SEED)
    rows = load(args.embedder)
    models = [m for m in MODELS if any(r["model"] == m for r in rows)]
    allE = np.stack([r["E"] for r in rows])
    b = float(random_pair_baseline(allE).mean())

    # ---------------------------------------------------------------- per (model, topic, condition)
    recs = []
    for r in rows:
        oc, head = opening_concentration(r["titles"])
        recs.append({"model": r["model"], "topic": r["topic"], "group": r["group"], "condition": r["condition"],
                     "intra_sim": mean_pairwise_sim(r["E"]), "distinct_2": distinct_n(r["titles"], 2),
                     "n_ideas": n_clusters(r["E"], args.idea_threshold), "top_opening_share": oc,
                     "top_opening": head, "unique_title_ratio": len(set(t.lower() for t in r["titles"])) / len(r["titles"]),
                     "mean_len_words": float(np.mean([len(tokens(t)) for t in r["titles"]]))})
    df = pd.DataFrame(recs)
    df["intra_sim_calibrated"] = calibrate(df["intra_sim"], b)
    df.to_csv(TAB / f"e3_per_unit_{args.embedder}.csv", index=False, float_format="%.4f")

    agg = df.groupby(["condition"]).agg(intra_sim=("intra_sim", "mean"), intra_cal=("intra_sim_calibrated", "mean"),
                                        distinct_2=("distinct_2", "mean"), n_ideas=("n_ideas", "mean"),
                                        top_opening_share=("top_opening_share", "mean"),
                                        unique_title_ratio=("unique_title_ratio", "mean")).reindex(CONDS)
    agg.to_csv(TAB / f"e3_by_condition_{args.embedder}.csv", float_format="%.4f")
    by_model = df.pivot_table(index="model", columns="condition", values="intra_sim").reindex(models)[CONDS]
    by_model.to_csv(TAB / f"e3_intra_by_model_condition_{args.embedder}.csv", float_format="%.4f")
    by_group = df[df.condition == "baseline"].pivot_table(index="model", columns="group", values="intra_sim").reindex(models)
    by_group.to_csv(TAB / f"e3_baseline_by_group_{args.embedder}.csv", float_format="%.4f")

    # Kiểm định Wilcoxon (cặp theo mô hình x chủ đề): diverse/persona vs baseline
    tests = {}
    piv = df.pivot_table(index=["model", "topic"], columns="condition", values="intra_sim")
    for c in ["diverse", "persona"]:
        d = piv[c] - piv["baseline"]
        st = wilcoxon(piv[c], piv["baseline"])
        tests[c] = {"mean_diff": float(d.mean()), "pct_units_lower": float((d < 0).mean() * 100),
                    "wilcoxon_p": float(st.pvalue), "n": int(len(d))}

    # ---------------------------------------------------------------- inter-model (per condition)
    inter = {}
    for c in CONDS:
        sims = []
        for topic in df.topic.unique():
            Es = {r["model"]: r["E"] for r in rows if r["topic"] == topic and r["condition"] == c}
            for a, b2 in itertools.combinations(Es, 2):
                sims.append(mean_cross_sim(Es[a], Es[b2]))
        inter[c] = float(np.mean(sims))

    # ---------------------------------------------------------------- idea curve (số mô hình vs số ý)
    curves = {c: [] for c in CONDS}
    for topic in df.topic.unique():
        for c in CONDS:
            bm = {r["model"]: r["E"] for r in rows if r["topic"] == topic and r["condition"] == c}
            curves[c].append(idea_curve(bm, args.idea_threshold, rng))
    curve_df = pd.DataFrame({c: pd.DataFrame(curves[c]).mean() for c in CONDS})
    curve_df.index.name = "n_models"
    curve_df.to_csv(TAB / f"e3_idea_curve_{args.embedder}.csv", float_format="%.2f")
    n_per = rows[0]["E"].shape[0]
    fig, ax = plt.subplots(figsize=(6, 4))
    for c in CONDS:
        ax.plot(curve_df.index, curve_df[c], marker="o", label=c)
    ax.plot(curve_df.index, curve_df.index * n_per, ls=":", c="gray", label=f"upper bound ({n_per}/model)")
    ax.set_ylim(0, max(curve_df.max()) * 1.4)
    ax.set_xlabel("# models pooled")
    ax.set_ylabel(f"# distinct ideas (clusters, d<{args.idea_threshold})")
    ax.set_title("E3 Do more models give more ideas? (YouTube titles)", fontsize=10)
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(FIG / f"e3_idea_curve_{args.embedder}.png", dpi=200)
    plt.close()

    # ---------------------------------------------------------------- hình: intra theo mô hình x điều kiện
    plt.figure(figsize=(6, 0.5 * len(models) + 1.5))
    sns.heatmap(by_model, annot=True, fmt=".3f", cmap="YlOrRd", cbar=False)
    plt.title(f"E3 Mean intra-model title similarity ({args.embedder})", fontsize=10)
    plt.tight_layout()
    plt.savefig(FIG / f"e3_intra_by_condition_{args.embedder}.png", dpi=200)
    plt.close()

    # Cụm mở đầu phổ biến nhất trên toàn bộ tiêu đề baseline
    heads = Counter(" ".join(tokens(t)[:2]) for r in rows if r["condition"] == "baseline" for t in r["titles"])
    tot = sum(heads.values())
    top_heads = [{"opening": h, "pct": c / tot * 100} for h, c in heads.most_common(15)]
    pd.DataFrame(top_heads).to_csv(TAB / f"e3_top_openings_baseline.csv", index=False, float_format="%.2f")
    # Ví dụ tiêu đề
    with open(RESULTS / "e3_examples.md", "w", encoding="utf-8") as f:
        f.write("# Ví dụ tiêu đề YouTube do LLM sinh (5 tiêu đề đầu mỗi mô hình)\n\n")
        for topic in list(df.topic.unique())[::5]:
            for c in CONDS:
                f.write(f"## {topic} — {c}\n")
                for r in rows:
                    if r["topic"] == topic and r["condition"] == c:
                        f.write(f"- **{r['model']}**: " + " | ".join(r["titles"][:5]) + "\n")
                f.write("\n")

    summary = {"embedder": args.embedder, "random_pair_mean": b, "idea_threshold": args.idea_threshold,
               "by_condition": agg.reset_index().to_dict("records"), "wilcoxon_vs_baseline": tests,
               "inter_model_by_condition": inter, "idea_curve": curve_df.reset_index().to_dict("records"),
               "baseline_by_group": by_group.mean().to_dict(), "top_openings": top_heads[:10]}

    # ---------------------------------------------------------------- E4: tiêu đề người viết (nếu có)
    yt = RAW / "youtube_titles.jsonl"
    if yt.exists():
        summary["e4_human_vs_llm"] = run_e4(yt, df, rows, args, rng, b)

    (RESULTS / f"summary_e3_{args.embedder}.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    print(json.dumps(summary, indent=1, ensure_ascii=False, default=float)[:3500])


def run_e4(path, df, rows, args, rng, b):
    """So sánh tiêu đề người viết (YouTube thật) với tiêu đề LLM cùng chủ đề, cùng cỡ mẫu."""
    human = pd.read_json(path, lines=True)
    out = []
    for topic, g in human.groupby("topic"):
        titles = g["title"].dropna().drop_duplicates().tolist()
        n = rows[0]["E"].shape[0]
        if len(titles) < n:
            continue
        sims_h, ideas_h, d2_h = [], [], []
        for _ in range(5):  # lấy mẫu lặp 5 lần để ổn định
            s = list(rng.choice(titles, n, replace=False))
            E = embed_texts(s, args.embedder)
            sims_h.append(mean_pairwise_sim(E))
            ideas_h.append(n_clusters(E, args.idea_threshold))
            d2_h.append(distinct_n(s, 2))
        llm = df[(df.topic == topic) & (df.condition == "baseline")]
        # tập "đa mô hình": n tiêu đề lấy đều từ các mô hình -> mô phỏng nhiều creator cùng dùng AI
        pool = [(t, e) for r in rows if r["topic"] == topic and r["condition"] == "baseline" for t, e in zip(r["titles"], r["E"])]
        idx = rng.choice(len(pool), n, replace=False)
        Em = np.stack([pool[i][1] for i in idx])
        out.append({"topic": topic, "human_intra": np.mean(sims_h), "llm_single_model_intra": llm["intra_sim"].mean(),
                    "llm_mixed_models_intra": mean_pairwise_sim(Em), "human_ideas": np.mean(ideas_h),
                    "llm_single_model_ideas": llm["n_ideas"].mean(), "llm_mixed_ideas": n_clusters(Em, args.idea_threshold),
                    "human_distinct2": np.mean(d2_h), "llm_distinct2": llm["distinct_2"].mean()})
    e4 = pd.DataFrame(out)
    if e4.empty:
        return {}
    e4.to_csv(TAB / f"e4_human_vs_llm_{args.embedder}.csv", index=False, float_format="%.4f")
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(3)
    vals = [e4["human_intra"].mean(), e4["llm_mixed_models_intra"].mean(), e4["llm_single_model_intra"].mean()]
    ax.bar(x, vals, color=["#4b9", "#e96", "#d44"])
    ax.set_xticks(x, ["Human (YouTube)", "LLM, mixed models", "LLM, single model"])
    ax.set_ylabel("Mean pairwise similarity")
    ax.set_ylim(min(vals) * 0.9, max(vals) * 1.05)
    ax.set_title(f"E4 Human vs LLM YouTube titles ({len(e4)} topics)", fontsize=10)
    plt.tight_layout()
    plt.savefig(FIG / f"e4_human_vs_llm_{args.embedder}.png", dpi=200)
    plt.close()
    st = wilcoxon(e4["human_intra"], e4["llm_mixed_models_intra"])
    return {"n_topics": len(e4), **e4.drop(columns="topic").mean().to_dict(),
            "wilcoxon_p_human_vs_mixed": float(st.pvalue)}


if __name__ == "__main__":
    main()
