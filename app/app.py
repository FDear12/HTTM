"""Hivemind Checker — demo ứng dụng cho nhà sáng tạo nội dung / doanh nghiệp.

Chạy:  streamlit run app/app.py

3 tab:
 1. Kiểm tra ý tưởng AI   : nhập chủ đề -> nhiều mô hình sinh tiêu đề/ý tưởng -> heatmap, số cụm ý,
                             điểm Hivemind, mỗi cụm 1 đại diện ("Diverse picker").
 2. Kiểm tra tiêu đề của bạn: dán tiêu đề của bạn -> so với 'bầy' tiêu đề AI cùng chủ đề -> điểm độc đáo.
 3. Kết quả thí nghiệm    : hình và bảng E1-E5 đã chạy.
 4. Cơ hội nội dung       : keyword rút từ tiêu đề AI -> % trùng lặp (Hivemind) + biểu đồ Google Trends
                             (YouTube Search, toàn cầu, 1 tháng) -> xếp hạng keyword vừa khác biệt vừa có người tìm.
Chế độ "Dữ liệu có sẵn" dùng kết quả đã sinh (không cần GPU) — an toàn cho buổi demo.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import EMB, FIG, GEN, LOCAL_MODELS, MODELS, RESULTS, TAB  # noqa: E402

API_MODELS = [k for k, v in MODELS.items() if v.get("api") == "openai"]
LIVE_MODELS = LOCAL_MODELS + API_MODELS   # mô hình OpenAI gọi API thật (tốn phí, cần API_KEY trong .env)
API_HELP = ("Mô hình gpt-* gọi OpenAI API thật: cần API_KEY trong .env và tốn phí "
            "(gpt-4o-mini khoảng 0,001 USD mỗi lần sinh vài chục tiêu đề; gpt-5.4 đắt nhất).")
from src.embed import clean_title  # noqa: E402
from src.hivemind import analyze, verdict  # noqa: E402
from src.prepare_prompts import CONDITIONS, PERSONAS  # noqa: E402
from youtube.keywords import OUT as YT_DIR  # noqa: E402
from youtube.opportunity import rank  # noqa: E402
from youtube.trends_fetch import explore_url  # noqa: E402

st.set_page_config(page_title="Hivemind Checker", page_icon="🐝", layout="wide")


# ----------------------------------------------------------------------------- data helpers
@st.cache_data
def load_pre(prompts):
    out = {}
    d = GEN / prompts / "top_p"
    for f in sorted(d.glob("*.jsonl")) if d.exists() else []:
        for r in map(json.loads, open(f, encoding="utf-8")):
            out.setdefault(r["pid"], {"meta": r, "by_model": {}})["by_model"][r["model"]] = r["responses"]
    return out


@st.cache_data
def random_baseline():
    p = RESULTS / "summary_e1e2_bge-small.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))["random_pair"]["mean"]
    return None


@st.cache_resource(show_spinner="Đang nạp embedding đã tính sẵn...")
def emb_lookup():
    """văn bản -> vector bge-small, lấy từ data/embeddings (do `python -m src.embed` tạo).
    Nhờ vậy chế độ 'Dữ liệu có sẵn' không cần nạp torch/mô hình embedding."""
    table = {}
    for npz in sorted((EMB / "bge-small").glob("*/top_p/*.npz")):
        prompts = npz.parent.parent.name
        gen = GEN / prompts / "top_p" / f"{npz.stem}.jsonl"
        if not gen.exists():
            continue
        z = np.load(npz)
        rows = {r["pid"]: r for r in map(json.loads, open(gen, encoding="utf-8"))}
        for pid, vecs in zip(z["pids"], z["emb"]):
            r = rows.get(str(pid))
            if r is None:
                continue
            for t, v in zip(r["responses"], vecs):
                table[clean_title(t) if prompts == "creator_prompts" else t] = v
    return table


def embed_cached(texts):
    """Dùng vector có sẵn nếu đủ cho mọi văn bản; thiếu thì tính bằng mô hình embedding."""
    lk = emb_lookup()
    if all(t in lk for t in texts):
        return np.stack([lk[t] for t in texts]).astype(np.float32)
    return cached_embed(tuple(texts))


@st.cache_data(show_spinner="Đang phân tích độ giống nhau...")
def cached_analyze(items, threshold, baseline):
    E = embed_cached([t for _, t in items])
    return analyze(list(items), threshold=threshold, baseline=baseline, E=E)


@st.cache_data
def cached_embed(texts):
    from src.embed import embed_texts
    return embed_texts(list(texts), "bge-small")


def live_generate(model_keys, prompt_text, n, decoding, max_new_tokens):
    """prompt_text: chuỗi -> {model: [câu]}; hoặc dict {tên: prompt} -> {tên: {model: [câu]}} (nạp mỗi mô hình 1 lần)."""
    multi = isinstance(prompt_text, dict)
    prompts = prompt_text if multi else {"_": prompt_text}
    res = {k: {} for k in prompts}
    prog = st.progress(0.0, text="Đang sinh...")
    import gc
    from src.generate import HFGenerator
    for i, m in enumerate(model_keys):
        prog.progress(i / len(model_keys), text=f"Đang nạp và sinh bằng {m}...")
        # nạp lần lượt từng mô hình rồi giải phóng: GPU 4 GB không chứa nổi nhiều mô hình cùng lúc
        if MODELS[m].get("api") == "openai":
            from src.generate import OpenAIGenerator
            g = OpenAIGenerator(MODELS[m]["name"])
        else:
            g = HFGenerator(MODELS[m]["hf"], batch_size=32)
        for k, ptxt in prompts.items():
            res[k][m] = g.generate([ptxt] * n, decoding, max_new_tokens, seed=np.random.randint(1e6))
        del g
        gc.collect()
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass
        prog.progress((i + 1) / len(model_keys), text=f"Xong {m}")
    return res if multi else res["_"]


def show_report(by_model, is_title, threshold, key):
    items = [(m, clean_title(t) if is_title else t) for m, ts in by_model.items() for t in ts]
    rep = cached_analyze(tuple(items), threshold, random_baseline())
    c = st.columns(3)
    c[0].metric("Điểm Hivemind", f"{rep['hivemind_score']:.0f}/100")
    c[1].metric("Số phương án", rep["n"])
    c[2].metric("Số ý khác nhau", rep["n_ideas"])
    c = st.columns(3)
    c[0].metric("Độ giống TB (cos)", f"{rep['mean_sim']:.3f}")
    c[1].metric("Cụm mở đầu phổ biến", f"'{rep['top_opening']}'")
    c[2].metric("Tỉ lệ dùng cụm mở đầu đó", f"{rep['top_opening_share'] * 100:.0f}%")
    st.info(verdict(rep["hivemind_score"]))

    left, right = st.columns([1, 1])
    with left:
        st.markdown("**Độ giống nhau giữa các mô hình** (đường chéo = trong cùng mô hình)")
        M = pd.DataFrame(rep["source_matrix"], index=rep["sources"], columns=rep["sources"])
        st.plotly_chart(px.imshow(M.round(3), text_auto=True, color_continuous_scale="YlOrRd", zmin=0, zmax=1),
                        width="stretch", key=f"{key}_m")
    with right:
        st.markdown("**Bản đồ ý tưởng (PCA)** — điểm gần nhau = ý giống nhau")
        from sklearn.decomposition import PCA
        Z = PCA(2, random_state=0).fit_transform(rep["E"]) if rep["n"] > 2 else np.zeros((rep["n"], 2))
        dfp = pd.DataFrame({"x": Z[:, 0], "y": Z[:, 1], "model": [s for s, _ in items],
                            "text": [t[:120] for _, t in items], "cluster": rep["labels"].astype(str)})
        st.plotly_chart(px.scatter(dfp, x="x", y="y", color="model", symbol="cluster", hover_data=["text"]),
                        width="stretch", key=f"{key}_p")

    st.markdown(f"### 🎯 Diverse Picker — {rep['n_ideas']} cụm ý, mỗi cụm 1 đại diện")
    rows = [{"Cụm": i + 1, "Số phương án": c["size"], "% tổng": f"{c['size'] / rep['n'] * 100:.0f}%",
             "Mô hình tạo ra": ", ".join(c["sources"]), "Đại diện": c["representative"][:300]}
            for i, c in enumerate(rep["clusters"])]
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    with st.expander("Xem toàn bộ phương án"):
        for m, ts in by_model.items():
            st.markdown(f"**{m}**")
            for t in ts:
                st.markdown(f"- {clean_title(t) if is_title else t[:400]}")
    return rep


# ----------------------------------------------------------------------------- UI
st.title("🐝 Hivemind Checker")
st.caption("Các mô hình AI có đang 'nghĩ giống nhau' khi giúp bạn viết nội dung? "
           "Dựa trên bài báo *Artificial Hivemind* (NeurIPS 2025) — tái lập với 6 mô hình mở nhỏ và 5 mô hình OpenAI.")

with st.sidebar:
    st.header("Cài đặt")
    threshold = st.slider("Ngưỡng gộp ý (khoảng cách cosine)", 0.05, 0.5, 0.2, 0.05,
                          help="Hai phương án có khoảng cách < ngưỡng được coi là cùng một ý.")
    st.markdown("---")
    st.markdown("**Mô hình đã dùng trong thí nghiệm**")
    for m in LOCAL_MODELS:
        st.markdown(f"- `{m}` ({MODELS[m]['family']})")
    api_used = [m for m, s in MODELS.items() if s.get("api") == "openai"
                and (GEN / "creator_prompts" / "top_p" / f"{m}.jsonl").exists()]
    if api_used:
        st.markdown("**OpenAI API** (dữ liệu có sẵn; chế độ sinh trực tiếp sẽ gọi API, tốn phí)")
        for m in api_used:
            st.markdown(f"- `{m}`")

tab1, tab2, tab3, tab4 = st.tabs(["1️⃣ Kiểm tra ý tưởng AI", "2️⃣ Kiểm tra tiêu đề của bạn", "3️⃣ Kết quả thí nghiệm",
                                  "4️⃣ Cơ hội nội dung (Google Trends)"])

with tab1:
    mode = st.radio("Nguồn dữ liệu", ["Dữ liệu có sẵn (nhanh, không cần GPU)", "Sinh trực tiếp (GPU hoặc OpenAI API)"], horizontal=True)
    if mode.startswith("Dữ liệu"):
        has_yt = (GEN / "creator_prompts" / "top_p").exists()
        which = st.selectbox("Bộ prompt", ["Tiêu đề YouTube (E3)", "INFINITY-CHAT100 (E1/E2)"], index=0 if has_yt else 1)
        pre = load_pre("creator_prompts" if which.startswith("Tiêu") else "infinity_chat100")
        if not pre:
            st.warning("Chưa có dữ liệu sinh sẵn. Chạy `python -m src.run_all` trước.")
        else:
            if which.startswith("Tiêu"):
                topics = sorted({v["meta"]["topic"] for v in pre.values()})
                topic = st.selectbox("Chủ đề video", topics)
                cond = st.radio("Kiểu prompt", list(CONDITIONS), horizontal=True,
                                help="baseline: prompt thường | diverse: yêu cầu độc đáo | persona: mỗi lần một vai khác")
                pid = next(k for k, v in pre.items() if v["meta"]["topic"] == topic and v["meta"]["condition"] == cond)
                st.code(pre[pid]["meta"]["prompt"].replace("{persona}", "<persona ngẫu nhiên>"))
                n_show = st.slider("Số tiêu đề mỗi mô hình", 5, 30, 10)
                by_model = {m: r[:n_show] for m, r in pre[pid]["by_model"].items()}
                show_report(by_model, True, threshold, "pre_yt")
            else:
                opts = {v["meta"]["prompt"]: k for k, v in pre.items()}
                q = st.selectbox("Truy vấn", list(opts), index=next((i for i, t in enumerate(opts) if "metaphor" in t), 0))
                n_show = st.slider("Số câu trả lời mỗi mô hình", 5, 30, 10)
                by_model = {m: r[:n_show] for m, r in pre[opts[q]]["by_model"].items()}
                show_report(by_model, False, threshold, "pre_ic")
    else:
        topic = st.text_input("Chủ đề / yêu cầu", "a street food tour in Vietnam")
        task = st.selectbox("Loại nội dung", ["YouTube title", "Video idea (1 sentence)", "Slogan", "Prompt tự do"])
        style = st.radio("Kiểu prompt", ["baseline", "diverse"], horizontal=True)
        if task == "YouTube title":
            prompt = CONDITIONS[style].replace("{topic}", topic)
        elif task == "Video idea (1 sentence)":
            prompt = f"Suggest one YouTube video idea about {topic} in one sentence." + (
                " Make it original and unlike what most creators would do." if style == "diverse" else "")
        elif task == "Slogan":
            prompt = f"Write one slogan for {topic}. Output only the slogan." + (
                " Avoid common marketing clichés." if style == "diverse" else "")
        else:
            prompt = topic
        st.code(prompt)
        models = st.multiselect("Mô hình", LIVE_MODELS, default=["qwen2.5-0.5b", "olmo2-1b", "smollm2-1.7b"],
                                help=API_HELP)
        n = st.slider("Số phương án mỗi mô hình", 3, 20, 8)
        if st.button("🚀 Sinh và phân tích", type="primary"):
            by_model = live_generate(models, prompt, n, "top_p", 48 if task != "Prompt tự do" else 200)
            st.session_state["live"] = by_model
        if "live" in st.session_state:
            show_report(st.session_state["live"], task != "Prompt tự do", threshold, "live")

with tab2:
    st.markdown("Dán **tiêu đề của bạn** (mỗi dòng một tiêu đề). App so sánh với các tiêu đề AI đã sinh "
                "cho cùng chủ đề và chỉ ra tiêu đề nào *nghe giống AI*.")
    pre = load_pre("creator_prompts")
    topics = sorted({v["meta"]["topic"] for v in pre.values()}) if pre else []
    if topics:
        # mặc định khớp với tiêu đề mẫu bên dưới (ẩm thực đường phố)
        default_t = next((i for i, t in enumerate(topics) if "street food" in t), 0)
        topic = st.selectbox("Chủ đề tham chiếu", topics, index=default_t, key="t2topic")
        mine = st.text_area("Tiêu đề của bạn", "I Ate Only Street Food in Saigon for 24 Hours\n"
                            "The Ultimate Vietnam Street Food Tour: Must-Try Dishes!\n"
                            "Grandma's 40-Year-Old Noodle Cart Taught Me About Patience", height=120)
        if st.button("Kiểm tra độ độc đáo"):
            ai = [clean_title(t) for k, v in pre.items() if v["meta"]["topic"] == topic
                  and v["meta"]["condition"] == "baseline" for r in v["by_model"].values() for t in r]
            ai_src = [m for k, v in pre.items() if v["meta"]["topic"] == topic
                      and v["meta"]["condition"] == "baseline" for m, r in v["by_model"].items() for _ in r]
            lines = [l.strip() for l in mine.splitlines() if l.strip()]
            Ea, Em = embed_cached(ai), cached_embed(tuple(lines))
            S = Em @ Ea.T
            rows = []
            for i, l in enumerate(lines):
                j = int(S[i].argmax())
                share = float((S[i] > 0.85).mean() * 100)
                orig = float(np.clip((1 - S[i].max()) / 0.3, 0, 1) * 100)
                rows.append({"Tiêu đề của bạn": l, "Điểm độc đáo": round(orig), "% tiêu đề AI rất giống (>0.85)": f"{share:.0f}%",
                             "Tiêu đề AI giống nhất": ai[j], "Mô hình": ai_src[j], "cos": round(float(S[i, j]), 3)})
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
            st.caption(f"So với {len(ai)} tiêu đề AI (baseline) từ {len(set(ai_src))} mô hình. "
                       "Điểm độc đáo = (1 - cos lớn nhất)/0.3, cắt về 0–100.")
    else:
        st.warning("Chưa có dữ liệu E3.")

with tab3:
    st.markdown("Kết quả chính dùng embedder **text-embedding-3-small** (giống bài gốc). Hình và bảng sinh bởi "
                "`python -m src.analyze_e1e2`, `src.analyze_e3`, `src.e5_calibration`.")
    # 4 hình chính của báo cáo, mỗi hình một câu giải thích; các hình còn lại gộp xuống dưới
    KEY_FIGS = [
        ("e1_heatmap_top_p_openai-3-small", "E1 · Lặp lại trong cùng mô hình",
         "Mỗi cột là một mô hình, ô càng đỏ ở hàng trên càng lặp nhiều. GPT có 80–90% truy vấn trả lời gần giống "
         "nhau (độ giống > 0.8); 4 mô hình có trong bài gốc lệch không quá 1 điểm %."),
        ("e2_inter_matrix_openai-3-small", "E2 · Giống nhau giữa các mô hình",
         "Mô hình khác hãng vẫn viết giống nhau: độ giống chéo 0.60–0.82, bài gốc 0.71–0.82."),
        ("e3_intra_by_condition_openai-3-small", "E3 · Tiêu đề YouTube theo kiểu prompt",
         "Prompt thường (baseline) cho tiêu đề rất giống nhau; yêu cầu viết khác (diverse) đỡ hơn; gán vai "
         "(persona) giảm mạnh nhất."),
        ("e5_calibration_subsets", "E5 · Điểm của mô hình so với điểm người",
         "Mô hình chấm khớp người khá ở toàn bộ dữ liệu, nhưng gần như không khớp ở những câu người chấm bất đồng."),
    ]
    figs = {f.stem: f for f in sorted(FIG.glob("*.png"))}
    if not figs:
        st.warning("Chưa có hình. Chạy các script phân tích trước.")
    for stem, title, note in KEY_FIGS:
        if stem in figs:
            st.markdown(f"#### {title}")
            st.caption(note)
            st.image(str(figs[stem]))
    rest = [f for s_, f in figs.items() if s_ not in {k[0] for k in KEY_FIGS}]
    if rest:
        st.markdown("#### Hình bổ sung")
        pick = st.selectbox("Chọn hình (bge-small, MiniLM, min-p, PCA, …)", [f.stem for f in rest], key="t3fig")
        st.image(str(figs[pick]))
    tabs = sorted(TAB.glob("*.csv"))
    if tabs:
        t = st.selectbox("Bảng", [p.name for p in tabs])
        st.dataframe(pd.read_csv(TAB / t), width="stretch")


# ----------------------------------------------------------------------------- tab 4: cơ hội nội dung
@st.cache_data
def load_csv(path, mtime):
    return pd.read_csv(path)


def yt_table(name):
    p = YT_DIR / name
    return load_csv(p, p.stat().st_mtime) if p.exists() else pd.DataFrame()


def show_opportunity(topic, kw, trends, key):
    """kw: bảng keyword của 1 chủ đề; trends: chuỗi Trends (keyword, date, value)."""
    r = rank(kw, trends.assign(topic=topic) if len(trends) else trends)
    st.markdown("#### 📊 Mức độ quan tâm trên Google Trends · YouTube Search · Toàn thế giới · 1 tháng qua")
    if len(trends):
        fig = px.line(trends, x="date", y="value", color="keyword", markers=True,
                      labels={"value": "Mức quan tâm (0–100, tương đối)", "date": "Ngày"})
        fig.update_layout(height=380, legend_title_text="Keyword", yaxis_range=[0, 105])
        st.plotly_chart(fig, width="stretch", key=f"{key}_trend")
        st.caption("100 = ngày có lượt tìm cao nhất trong 5 keyword được so sánh cùng lúc. "
                   f"Lấy lúc {trends['fetched_at'].max() if 'fetched_at' in trends else ''}.")
    else:
        st.info("Chưa có dữ liệu Trends cho các keyword này.")

    st.markdown("#### 🎯 Xếp hạng keyword: Khác biệt (Hivemind) × Nhu cầu (Trends)")
    show = pd.DataFrame({
        "Keyword": r["keyword"],
        "% tiêu đề AI chứa": r["share_all"].map(lambda v: f"{v:.0f}%"),
        "baseline / diverse / persona": [f"{a:.0f}% / {b:.0f}% / {c:.0f}%" for a, b, c in
                                         zip(r.get("share_baseline", r["share_all"]), r.get("share_diverse", r["share_all"]),
                                             r.get("share_persona", r["share_all"]))],
        "Khác biệt": r["novelty"].round(0),
        "Nhu cầu (Trends TB)": r["demand"].round(1),
        "Xu hướng": r["trend_pct"].map(lambda v: "—" if pd.isna(v) else f"{v:+.0f}%"),
        "Điểm cơ hội": r["score"],
        "Đánh giá": r["label"],
        "Google Trends": r["trends_url"],
    })
    st.dataframe(show, width="stretch", hide_index=True,
                 column_config={"Google Trends": st.column_config.LinkColumn("Google Trends", display_text="Mở ↗"),
                                "Điểm cơ hội": st.column_config.ProgressColumn("Điểm cơ hội", min_value=0, max_value=100,
                                                                               format="%.0f")})
    best = r[~r["label"].str.startswith(("🔴", "⚪", "❔"))].head(1)
    hive = r[r["label"].str.startswith("🔴")]
    c = st.columns(2)
    if len(hive):
        h = hive.iloc[0]
        c[0].error(f"**Đụng hàng:** “{h['keyword']}” có trong {h['share_all']:.0f}% tiêu đề AI "
                   f"({h['n_models']} mô hình). Nhiều người dùng AI sẽ ra cùng ý này.")
    if len(best):
        b = best.iloc[0]
        c[1].success(f"**Gợi ý:** “{b['keyword']}”: chỉ {b['share_all']:.0f}% tiêu đề AI nghĩ ra, "
                     f"nhu cầu Trends {b['demand']:.1f}"
                     + ("" if pd.isna(b["trend_pct"]) else f", xu hướng {b['trend_pct']:+.0f}%") + ".")
        if isinstance(b.get("example"), str) and b["example"]:
            c[1].caption(f"Ví dụ tiêu đề AI dùng keyword này: _{b['example']}_")
    st.caption("Khác biệt = 100 − % tiêu đề AI chứa keyword. Điểm cơ hội = √(khác biệt × nhu cầu thang log), "
               "chỉ cao khi cả hai cùng cao. Trends là chỉ số tương đối, không phải số lượt tìm; "
               "chưa đo mức cạnh tranh trên YouTube (cần dữ liệu video thật, E4).")
    return r


with tab4:
    st.markdown("**Từ nghiên cứu đến ứng dụng.** AI sinh tiêu đề → rút **keyword ngắn** → đo keyword nào "
                "*AI nào cũng nghĩ ra* (Hivemind) → kiểm tra **nhu cầu thật** trên Google Trends → gợi ý keyword "
                "vừa khác biệt vừa có người tìm.")
    mode4 = st.radio("Chế độ", ["Dữ liệu có sẵn (30 chủ đề E3, đã lấy Trends)", "Chủ đề mới (sinh trực tiếp + lấy Trends)"],
                     horizontal=True, key="t4mode")
    if mode4.startswith("Dữ liệu"):
        kwt, trt = yt_table("keywords.csv"), yt_table("trends.csv")
        if kwt.empty:
            st.warning("Chưa có keyword. Chạy `python -m youtube.keywords` rồi `python -m youtube.trends_fetch`.")
        else:
            topics4 = sorted(kwt["topic"].unique())
            t4 = st.selectbox("Chủ đề video", topics4,
                              index=next((i for i, t in enumerate(topics4) if "street food" in t), 0), key="t4topic")
            grp = kwt[kwt.topic == t4]["group"].iloc[0]
            pre = load_pre("creator_prompts")
            conds = {}
            for k, v in pre.items():
                if v["meta"]["topic"] == t4:
                    conds[v["meta"]["condition"]] = [(m, clean_title(t)) for m, r in v["by_model"].items() for t in r]
            st.markdown(f"Nhóm chủ đề: **{grp}** · {sum(len(v) for v in conds.values())} tiêu đề từ "
                        f"{len(pre[next(iter(pre))]['by_model'])} mô hình")
            cols = st.columns(len(conds))
            for c, (cond, items) in zip(cols, sorted(conds.items())):
                rep = cached_analyze(tuple(items), threshold, random_baseline())
                c.metric(f"Số cụm ý · {cond}", rep["n_ideas"], help="Prompt đa dạng / persona có làm tăng số ý khác nhau không (E3)")
            show_opportunity(t4, kwt[kwt.topic == t4], trt[trt.topic == t4], "pre4")
    else:
        t4 = st.text_input("Chủ đề video mới", "night photography with a phone", key="t4new")
        models4 = st.multiselect("Mô hình sinh tiêu đề", LIVE_MODELS,
                                 default=["qwen2.5-0.5b", "olmo2-1b", "tinyllama-1.1b"], key="t4models",
                                 help="Máy GPU 4 GB / RAM 8 GB: nên dùng mô hình ≤ 1.1B. Mô hình 1.5–1.7B có thể "
                                      "hết bộ nhớ khi trình duyệt và app khác đang mở (sẽ được bỏ qua). " + API_HELP)
        n4 = st.slider("Số tiêu đề mỗi mô hình (mỗi kiểu prompt)", 3, 20, 8, key="t4n")
        if st.button("🚀 Sinh tiêu đề (baseline + diverse) và rút keyword", type="primary", key="t4gen"):
            out = YT_DIR / "live_titles.json"
            out.unlink(missing_ok=True)
            with st.spinner(f"{len(models4)} mô hình đang sinh tiêu đề (chạy tiến trình riêng, nạp lần lượt từng mô hình)..."):
                p = subprocess.run([sys.executable, "-m", "youtube.live_generate", "--topic", t4, "--models",
                                    ",".join(models4), "--n", str(n4), "--out", str(out)], cwd=ROOT,
                                   capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=900,
                                   env={**os.environ, "PYTHONUTF8": "1"})
            if out.exists():
                res = json.loads(out.read_text(encoding="utf-8"))
                st.session_state["t4kw"] = pd.DataFrame(res["keywords"])
                st.session_state["t4titles"] = {c: [tuple(x) for x in v] for c, v in res["titles"].items()}
                st.session_state["t4topic_live"] = t4
                st.session_state.pop("t4trends", None)
            else:
                st.error("Sinh tiêu đề thất bại.")
                st.code((p.stdout or "")[-1500:] + (p.stderr or "")[-1500:])
        if "t4kw" in st.session_state and st.session_state.get("t4topic_live") == t4:
            kwl = st.session_state["t4kw"]
            with st.expander("Xem tiêu đề AI vừa sinh"):
                for cond, items in st.session_state["t4titles"].items():
                    st.markdown(f"**{cond}**")
                    st.markdown("\n".join(f"- `{m}` {t}" for m, t in items))
            if kwl.empty:
                st.warning("Không rút được keyword (tiêu đề quá ít hoặc quá lạ). Thử tăng số tiêu đề.")
            else:
                kws_text = st.text_input("Keyword sẽ tra Google Trends (sửa được, tối đa 5, cách nhau bằng dấu phẩy)",
                                         ", ".join(kwl["keyword"]), key="t4kws")
                kws = [k.strip() for k in kws_text.split(",") if k.strip()][:5]
                st.link_button("Mở so sánh này trên Google Trends ↗", explore_url(kws))
                if st.button("🌐 Lấy Google Trends (mở trình duyệt Edge)", key="t4fetch"):
                    out = YT_DIR / "trends_live.csv"
                    with st.spinner("Edge đang mở Google Trends (Toàn thế giới · 1 tháng · YouTube Search)..."):
                        p = subprocess.run([sys.executable, "-m", "youtube.trends_fetch", "--topic", t4, "--keywords",
                                            ",".join(kws), "--out", str(out), "--refresh"], cwd=ROOT, capture_output=True,
                                           text=True, encoding="utf-8", errors="replace", timeout=400,
                                           env={**os.environ, "PYTHONUTF8": "1"})
                    st.code((p.stdout or "")[-1500:] + (p.stderr or "")[-800:])
                    if out.exists():
                        d = pd.read_csv(out)
                        st.session_state["t4trends"] = d[(d.topic == t4) & d.keyword.isin(kws)]
                kwl = kwl[kwl.keyword.isin(kws)] if set(kws) <= set(kwl.keyword) else pd.concat(
                    [kwl[kwl.keyword.isin(kws)], pd.DataFrame([{"topic": t4, "keyword": k, "share_all": 0.0, "n_models": 0}
                                                               for k in kws if k not in set(kwl.keyword)])])
                show_opportunity(t4, kwl, st.session_state.get("t4trends", pd.DataFrame()), "live4")
