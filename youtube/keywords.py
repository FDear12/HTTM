"""A1: rút keyword ngắn (2–3 từ) từ các tiêu đề YouTube do AI sinh ra.

Tiêu đề dài không tra được trên Google Trends ("không đủ dữ liệu"), nên ta rút cụm từ ngắn:
  1. Lọc tiêu đề rác (lời thoại "[Background music plays]", không phải tiếng Anh, quá dài).
  2. Đếm cụm 2–3 từ (mỗi tiêu đề tính 1 lần), bỏ cụm đầu/cuối là từ dừng hoặc từ "clickbait".
  3. Giữ cụm còn liên quan tới chủ đề (cos với chủ đề theo bge-small), để Trends có số liệu.
  4. Chọn tối đa 5 cụm theo MMR (Maximal Marginal Relevance): cụm phổ biến nhất trước
     (đối chứng "đụng hàng"), sau đó các cụm vừa liên quan vừa KHÁC các cụm đã chọn -> nhiều góc khai thác.
Với mỗi keyword ghi "% tiêu đề AI có chứa nó", tách theo kiểu prompt (baseline / diverse / persona):
đây là thước đo Hivemind ở mức keyword.

  python -m youtube.keywords          # 30 chủ đề E3 -> data/youtube/keywords.csv
"""
import argparse
import json
import re
from collections import Counter

import numpy as np
import pandas as pd

from src.config import DATA, EMB, GEN
from src.embed import clean_title, embed_texts

OUT = DATA / "youtube"
MAX_TRENDS = 5   # Google Trends so sánh tối đa 5 cụm từ một lần

STOP = set("""a an the and or but of in on at to for from with without by about as into over under after before
is are was were be been being am do does did done have has had this that these those it its it's you your yours
i me my we our us they them their he she his her who what when where why how which than then so not no yes
all any every each more most less very just only even still really can could will would should may might must
vs versus up down out off here there now new day days week weeks month year years minute minutes hour hours
one two three four five six seven eight nine ten first ever never like get got make makes making made let's
through beyond within discover discovering explore exploring unlock unlocking journey""".split())
# từ "công thức clickbait": không mang chủ đề, bỏ ở đầu/cuối keyword
FLUFF = set("""ultimate guide tips tricks secrets secret hacks hack best top must try easy simple quick amazing
insane crazy shocking truth revealed epic perfect complete essential tutorial video vlog episode part edition
review explained everything need know watch see things way ways art power magic hidden gems
unleash unleashing mastering master tale story stories adventure adventures
potential full right foot future unveiling own fun basics strategies maintaining stunning revolutionizing
enjoying enjoy started start strong breaking bank daily life color journey bounty success
uncovering vibrant achieving creating introducing proven effective maximum frenzy
quiet quietly silence silent between bringing feeling starts wakes unpacked science-backed fast
forty-three quintillion possibilities advantage geometry stitching landscapes flavorful nights
learn learns building surprising became tells feels boost enhancing teacher's""".split())
# đuôi kiểu đại từ/viết tắt ("signs you're", "why we're") -> không phải keyword
STOP |= {"you're", "we're", "they're", "i'm", "don't", "can't", "won't", "isn't", "here's", "what's", "that's"}


def valid_title(t):
    """Bỏ lời thoại/chỉ dẫn sân khấu, tiêu đề không phải chữ Latin, quá ngắn hoặc quá dài."""
    t = t.strip()
    if not t or t[0] in "[(<#" or "music" in t.lower() and len(t) < 40:
        return False
    if sum(ord(ch) > 591 for ch in t) > 0.1 * len(t):   # nhiều ký tự ngoài Latin mở rộng
        return False
    n = len(t.split())
    return 2 <= n <= 18


def _tokens(s):
    return re.findall(r"[a-z][a-z'\-]*[a-z]|[a-z]", s.lower().replace("’", "'"))


def _ok(g):
    if g[0] in STOP or g[-1] in STOP or g[0] in FLUFF or g[-1] in FLUFF:
        return False
    if any(len(w) < 2 for w in g) or g[-1].endswith("'s"):
        return False
    if any(w in STOP and w != "for" for w in g[1:-1]):   # "cars vs gas", "rings and health" -> bỏ
        return False
    if any(w in FLUFF for w in g[1:-1]):   # "ai quietly became", "loss simple habits" -> mảnh câu, bỏ
        return False
    return not all(w in STOP or w in FLUFF for w in g)


def doc_freq(titles, nmin=2, nmax=3):
    cnt = Counter()
    for t in titles:
        tok = _tokens(t)
        cnt.update({" ".join(tok[i:i + n]) for n in range(nmin, nmax + 1)
                    for i in range(len(tok) - n + 1) if _ok(tok[i:i + n])})
    return cnt


def contains(title, kw):
    return f" {kw} " in f" {' '.join(_tokens(title))} "


def extract_keywords(titles, topic, k=MAX_TRENDS, embed=None, min_df=3, min_rel=0.65, lam=0.7):
    """titles: tiêu đề AI (đã clean) của một chủ đề. Trả về list dict (keyword, df, rel), tối đa k cụm.
    embed: list[str] -> ma trận đã chuẩn hoá L2 (mặc định bge-small)."""
    embed = embed or (lambda xs: embed_texts(xs, "bge-small"))
    good = [t for t in titles if valid_title(t)]
    cnt = doc_freq(good)
    thr = min(min_df, max(2, len(good) // 20))
    cands = [w for w, f in cnt.most_common(300) if f >= thr]
    # bỏ mảnh vụn: cụm 2 từ nằm trong một cụm 3 từ gần như luôn đi cùng ("tru folk" < "ca tru folk")
    tri = [w for w in cands if w.count(" ") == 2]
    cands = [w for w in cands if w.count(" ") == 2 or not any(w in t and cnt[t] >= 0.8 * cnt[w] for t in tri)]
    if not cands:
        return []
    V = embed(cands + [topic])
    vt, V = V[-1], V[:-1]
    rel = V @ vt
    keep = [i for i in range(len(cands)) if rel[i] >= min_rel]
    if not keep:
        keep = list(np.argsort(-rel)[:k])
    df = np.array([cnt[cands[i]] for i in keep], dtype=float)
    pop = df / df.max()
    picked = []
    for _ in range(min(k, len(keep))):
        best, best_s = None, -9
        for j, i in enumerate(keep):
            if j in picked or any(cands[i] in cands[keep[p]] or cands[keep[p]] in cands[i] for p in picked):
                continue
            # lần đầu: cụm phổ biến nhất (Hivemind); sau đó MMR: liên quan + phổ biến - giống cụm đã chọn
            if not picked:
                s = pop[j] + 0.2 * rel[i]
            else:
                red = max(float(V[i] @ V[keep[p]]) for p in picked)
                s = lam * (0.5 * rel[i] + 0.5 * np.sqrt(pop[j])) - (1 - lam) * red * 2
            if s > best_s:
                best, best_s = j, s
        if best is None:
            break
        picked.append(best)
    return [{"keyword": cands[keep[j]], "df": int(df[j]), "rel": round(float(rel[keep[j]]), 3)} for j in picked]


def load_e3():
    """{topic: {"group":..., "titles": {condition: [(model, title), ...]}}} từ dữ liệu E3 đã sinh."""
    meta = {json.loads(l)["pid"]: json.loads(l) for l in open(DATA / "prompts" / "creator_prompts.jsonl", encoding="utf-8")}
    acc = {}
    for gen in sorted((GEN / "creator_prompts" / "top_p").glob("*.jsonl")):
        for r in map(json.loads, open(gen, encoding="utf-8")):
            m = meta[r["pid"]]
            a = acc.setdefault(m["topic"], {"group": m["group"], "titles": {}})
            a["titles"].setdefault(m["condition"], []).extend((gen.stem, clean_title(t)) for t in r["responses"])
    return acc


def keyword_table(topic, by_cond, k=MAX_TRENDS, embed=None):
    """by_cond: {condition: [(model, title)]}. Trả về DataFrame keyword + % tiêu đề AI chứa keyword theo từng kiểu prompt."""
    allt = [t for v in by_cond.values() for _, t in v]
    kws = extract_keywords(allt, topic, k=k, embed=embed)
    rows = []
    for o, kw in enumerate(kws, 1):
        row = {"topic": topic, "order": o, "keyword": kw["keyword"], "relevance": kw["rel"]}
        for cond, v in by_cond.items():
            hit = [m for m, t in v if contains(t, kw["keyword"])]
            row[f"share_{cond}"] = round(100 * len(hit) / max(len(v), 1), 1)
        hit_all = [(m, t) for v in by_cond.values() for m, t in v if contains(t, kw["keyword"])]
        row["share_all"] = round(100 * len(hit_all) / max(len(allt), 1), 1)
        row["n_models"] = len({m for m, _ in hit_all})
        row["example"] = hit_all[0][1] if hit_all else ""
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=MAX_TRENDS)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    data = load_e3()
    enc_cache = {}

    def embed(xs):
        miss = [x for x in xs if x not in enc_cache]
        if miss:
            enc_cache.update(zip(miss, embed_texts(miss, "bge-small")))
        return np.stack([enc_cache[x] for x in xs])

    tabs = []
    for topic in sorted(data):
        t = keyword_table(topic, data[topic]["titles"], args.k, embed).assign(group=data[topic]["group"])
        tabs.append(t)
        print(f"{topic[:38]:38s} -> " + " | ".join(f"{r.keyword} ({r.share_all:.0f}%)" for r in t.itertuples()))
    df = pd.concat(tabs)
    cols = ["topic", "group", "order", "keyword", "share_all", "share_baseline", "share_diverse", "share_persona",
            "n_models", "relevance", "example"]
    df[cols].to_csv(OUT / "keywords.csv", index=False, encoding="utf-8")
    print("wrote", OUT / "keywords.csv", len(df))


if __name__ == "__main__":
    main()
