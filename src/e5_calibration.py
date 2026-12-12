"""E5 (tái lập một phần Mục 4 bài gốc): mô hình nhỏ có 'hiệu chỉnh' với điểm của con người không,
đặc biệt trên tập chất lượng tương đương và tập người chấm bất đồng?

Dữ liệu: liweijiang/infinite-chats-human-absolute (50 truy vấn x 15 câu trả lời, 25 người chấm 1-5).
Điểm mô hình:
  - LM score  = -log PPL(response | query) với mô hình ngôn ngữ nhỏ (bài gốc: 56 LM lớn)
  - Reward    = điểm vô hướng của reward model nhỏ (Skywork-Reward-V2-Qwen3-0.6B)
Tập con (giống code gốc main_analysis_abs.py):
  - similar-quality: bỏ ngoại lai theo Tukey fences, k = 3.0 ... 0.5
  - disagreed      : top x% entropy cao nhất, x = 16 ... 2
Chỉ số: Spearman rho giữa điểm mô hình và điểm trung bình của người.

  python -m src.e5_calibration
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from datasets import load_dataset
from scipy.stats import spearmanr

from src.config import FIG, MODELS, RESULTS, TAB
from src.metrics import shannon_entropy

LMS = ["qwen2.5-0.5b", "qwen2.5-1.5b", "qwen3-1.7b", "smollm2-1.7b"]
REWARD_MODELS = {"skywork-rm-0.6b": "Skywork/Skywork-Reward-V2-Qwen3-0.6B"}
TUKEY_K = [3.0, 2.5, 2.0, 1.5, 1.0, 0.5]
DISAGREE_PCT = [16, 14, 12, 10, 8, 6, 4, 2]


def lm_scores(hf_id, df):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(hf_id)
    model = AutoModelForCausalLM.from_pretrained(hf_id, dtype=torch.bfloat16).cuda().eval()
    out = []
    for q, r in zip(df.user_query, df.response):
        prefix = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False)
        p_ids = tok(prefix, add_special_tokens=False)["input_ids"]
        r_ids = tok(r, add_special_tokens=False)["input_ids"][:1024]
        ids = torch.tensor([p_ids + r_ids]).cuda()
        labels = ids.clone()
        labels[:, :len(p_ids)] = -100  # chỉ tính loss trên phần câu trả lời
        with torch.no_grad():
            loss = model(ids, labels=labels).loss.item()
        out.append(-loss)  # = -log PPL ; cao hơn = mô hình 'thích' hơn
    del model
    torch.cuda.empty_cache()
    return np.array(out)


def rm_scores(hf_id, df):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(hf_id)
    model = AutoModelForSequenceClassification.from_pretrained(hf_id, dtype=torch.bfloat16, num_labels=1).cuda().eval()
    out = []
    for q, r in zip(df.user_query, df.response):
        conv = [{"role": "user", "content": q}, {"role": "assistant", "content": r}]
        ids = tok.apply_chat_template(conv, tokenize=True, return_tensors="pt", return_dict=True)
        ids = {k: v[:, -2048:].cuda() for k, v in ids.items()}
        with torch.no_grad():
            out.append(model(**ids).logits[0][0].item())
    del model
    torch.cuda.empty_cache()
    return np.array(out)


def subsets(df):
    s = {"full": np.ones(len(df), bool)}
    q1, q3 = np.percentile(df.human_mean, [25, 75])
    iqr = q3 - q1
    for k in TUKEY_K:
        s[f"tukey_k={k}"] = ((df.human_mean >= q1 - k * iqr) & (df.human_mean <= q3 + k * iqr)).values
    for p in DISAGREE_PCT:
        thr = np.percentile(df.entropy, 100 - p)
        s[f"disagree_top{p}%"] = (df.entropy >= thr).values
    return s


def main():
    ds = load_dataset("liweijiang/infinite-chats-human-absolute", split="train").to_pandas()
    ds["human_mean"] = ds.human_labels.apply(np.mean)
    ds["entropy"] = ds.human_labels.apply(lambda x: shannon_entropy(list(x)))
    cache = TAB / "e5_model_scores.csv"
    scores = pd.read_csv(cache) if cache.exists() else pd.DataFrame(index=range(len(ds)))
    for m in LMS:
        col = f"lm:{m}"
        if col not in scores:
            print("LM score", m, flush=True)
            scores[col] = lm_scores(MODELS[m]["hf"], ds)
            scores.to_csv(cache, index=False)
    for name, hf in REWARD_MODELS.items():
        col = f"rm:{name}"
        if col not in scores:
            print("Reward", name, flush=True)
            try:
                scores[col] = rm_scores(hf, ds)
                scores.to_csv(cache, index=False)
            except Exception as e:  # reward model không tải được -> bỏ qua, ghi chú
                print("  skip reward model:", e)

    sub = subsets(ds)
    rows = []
    for col in scores.columns:
        for name, mask in sub.items():
            rho = spearmanr(scores[col][mask], ds.human_mean[mask]).statistic
            rows.append({"scorer": col, "subset": name, "n": int(mask.sum()), "spearman": rho})
    res = pd.DataFrame(rows)
    res.to_csv(TAB / "e5_spearman_subsets.csv", index=False, float_format="%.4f")
    piv = res.pivot(index="subset", columns="scorer", values="spearman").reindex(list(sub))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, key, title in [(axes[0], "tukey", "(a) Similar-quality subsets (Tukey k: 3.0 -> 0.5)"),
                           (axes[1], "disagree", "(b) Disagreed subsets (top 16% -> 2% entropy)")]:
        idx = ["full"] + [i for i in piv.index if i.startswith(key)]
        for col in piv.columns:
            ax.plot(range(len(idx)), piv.loc[idx, col], marker="o", label=col)
        ax.set_xticks(range(len(idx)), [i.replace("tukey_", "").replace("disagree_", "") for i in idx], rotation=40, fontsize=8)
        ax.axhline(0, c="gray", lw=.8)
        ax.set_title(title, fontsize=9)
    axes[0].set_ylabel("Spearman rho with human mean rating")
    axes[1].legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(FIG / "e5_calibration_subsets.png", dpi=200)
    plt.close()

    summary = {"n_pairs": len(ds), "human_entropy_mean": float(ds.entropy.mean()),
               "full": piv.loc["full"].to_dict(),
               "tukey_k=0.5": piv.loc["tukey_k=0.5"].to_dict(),
               "disagree_top2%": piv.loc["disagree_top2%"].to_dict(),
               "disagree_top10%": piv.loc["disagree_top10%"].to_dict()}
    (RESULTS / "summary_e5.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    print(piv.round(3).to_string())


if __name__ == "__main__":
    main()
