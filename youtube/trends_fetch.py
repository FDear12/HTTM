"""A2: lấy "Mức độ quan tâm theo thời gian" trên Google Trends cho các keyword AI sinh ra.

Mở trình duyệt Microsoft Edge HIỆN LÊN MÀN HÌNH (Playwright, không ẩn) tới trang Explore với đúng cấu hình:
Toàn thế giới · 1 tháng qua (today 1-m) · Tìm kiếm trên YouTube (gprop=youtube). Mỗi lượt so sánh tối đa
5 keyword của cùng một chủ đề (giới hạn của Trends), nên chỉ số 0–100 so sánh được TRONG chủ đề đó.
Script đọc dữ liệu biểu đồ mà chính trang Trends tải về (widgetdata/multiline), không vượt CAPTCHA:
nếu Google hiện trang xác minh, script dừng chờ bạn tự xử lý trên cửa sổ trình duyệt.

  python -m youtube.trends_fetch                      # mọi chủ đề trong data/youtube/keywords.csv (resume được)
  python -m youtube.trends_fetch --limit 1            # thử 1 chủ đề
  python -m youtube.trends_fetch --topic "my topic" --keywords "kw a,kw b" --out data/youtube/trends_live.csv

Đầu ra: data/youtube/trends.csv  (topic, keyword, date, value, fetched_at, url)
"""
import argparse
import json
import random
import time
import urllib.parse
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from src.config import ROOT
from youtube.keywords import OUT

PROFILE = ROOT / "logs" / "trends_browser_profile"   # logs/ đã nằm trong .gitignore
EXPLORE = "https://trends.google.com/trends/explore"


def explore_url(keywords, date="today 1-m", gprop="youtube", geo=""):
    q = {"date": date, "q": ",".join(keywords), "gprop": gprop, "hl": "en-US"}
    if geo:
        q["geo"] = geo
    return EXPLORE + "?" + urllib.parse.urlencode(q)


def request_config(req_url):
    """Đọc cấu hình thật mà trang Trends đã dùng cho biểu đồ (tham số req của widgetdata/multiline)."""
    qs = urllib.parse.parse_qs(urllib.parse.urlparse(req_url).query)
    req = json.loads(qs["req"][0])
    items = req.get("comparisonItem", [])
    terms = []
    for it in items:
        t = it.get("complexKeywordsRestriction", {}).get("keyword", [{}])
        terms.append(" ".join(k.get("value", "") for k in t))
    geo = items[0].get("geo", {}) if items else {}
    return {"keywords": terms, "time": req.get("time"), "geo": geo or "worldwide",
            "property": req.get("requestOptions", {}).get("property"), "resolution": req.get("resolution")}


def check_request(req_url, keywords):
    """Dừng nếu biểu đồ lấy về KHÔNG đúng cấu hình: đúng keyword (đúng thứ tự), toàn cầu, YouTube Search."""
    c = request_config(req_url)
    ok = (c["keywords"] == list(keywords) and c["geo"] == "worldwide" and c["property"] == "youtube")
    if not ok:
        raise RuntimeError(f"Cấu hình biểu đồ không khớp: {c}")
    return c


def _parse_multiline(text, keywords):
    data = json.loads(text[text.index("{"):])
    rows = []
    for p in data["default"]["timelineData"]:
        day = datetime.fromtimestamp(int(p["time"]), tz=timezone.utc).date().isoformat()
        for kw, v, has in zip(keywords, p["value"], p.get("hasData", [True] * len(keywords))):
            rows.append({"keyword": kw, "date": day, "value": int(v) if has else 0})
    return rows


class TrendsBrowser:
    def __init__(self, headless=False):
        from playwright.sync_api import sync_playwright
        PROFILE.mkdir(parents=True, exist_ok=True)
        self.pw = sync_playwright().start()
        self.ctx = self.pw.chromium.launch_persistent_context(
            str(PROFILE), channel="msedge", headless=headless, viewport={"width": 1280, "height": 860},
            locale="en-US")
        self.page = self.ctx.pages[0] if self.ctx.pages else self.ctx.new_page()

    def close(self):
        self.ctx.close()
        self.pw.stop()

    def fetch(self, keywords, tries=3, wait_user=180):
        """Trả về (rows, url). rows rỗng nếu Trends không trả dữ liệu."""
        url = explore_url(keywords)
        for attempt in range(1, tries + 1):
            got = {}

            def on_resp(r):
                if "/trends/api/widgetdata/multiline" in r.url:
                    got["status"] = r.status
                    got["req_url"] = r.url
                    if r.status == 200:
                        try:
                            got["text"] = r.text()
                        except Exception:
                            pass

            self.page.on("response", on_resp)
            try:
                self.page.goto(url, wait_until="domcontentloaded", timeout=60000)
                t0 = time.time()
                while time.time() - t0 < 30 and "text" not in got:
                    if "/sorry/" in self.page.url:
                        print("  ⚠ Google yêu cầu xác minh. Hãy tự xử lý trên cửa sổ trình duyệt; script chờ "
                              f"tối đa {wait_user} giây...", flush=True)
                        t1 = time.time()
                        while "/sorry/" in self.page.url and time.time() - t1 < wait_user:
                            self.page.wait_for_timeout(2000)
                        if "/sorry/" in self.page.url:
                            raise RuntimeError("Chưa qua bước xác minh của Google")
                        self.page.goto(url, wait_until="domcontentloaded", timeout=60000)
                        t0 = time.time()
                    self.page.wait_for_timeout(500)
            finally:
                self.page.remove_listener("response", on_resp)
            if "text" in got:
                check_request(got["req_url"], keywords)
                return _parse_multiline(got["text"], keywords), url
            pause = 30 * attempt
            print(f"  lượt {attempt}: chưa có dữ liệu (HTTP {got.get('status', '—')}), chờ {pause}s rồi thử lại", flush=True)
            self.page.wait_for_timeout(pause * 1000)
        return [], url


def summarize(df):
    """Từ chuỗi theo ngày -> mỗi keyword: nhu cầu (TB), xu hướng (10 ngày cuối so với 10 ngày đầu), đỉnh.
    Mẫu số chặn dưới bằng 1/4 mức TB để một đỉnh đột ngột từ 0 không thành +4000%; cắt về [-100, +300]%."""
    out = []
    for (topic, kw), d in df.sort_values("date").groupby(["topic", "keyword"], sort=False):
        v = d["value"].to_numpy(float)
        w = max(1, min(10, len(v) // 3))
        first, last = v[:w].mean() if len(v) else 0, v[-w:].mean() if len(v) else 0
        if v.mean() < 1:          # gần như không ai tìm: xu hướng không có nghĩa
            trend = float("nan")
        else:
            trend = float(np.clip((last - first) / max(first, 0.25 * v.mean(), 1) * 100, -100, 300))
        out.append({"topic": topic, "keyword": kw, "demand": round(v.mean(), 1), "peak": int(v.max()) if len(v) else 0,
                    "trend_pct": round(trend, 1), "n_days": len(v)})
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keywords", help="danh sách keyword ngăn bằng dấu phẩy (tối đa 5)")
    ap.add_argument("--topic", default="custom")
    ap.add_argument("--out", default=str(OUT / "trends.csv"))
    ap.add_argument("--limit", type=int, default=0, help="chỉ lấy N chủ đề đầu (thử)")
    ap.add_argument("--refresh", action="store_true", help="lấy lại cả chủ đề đã có")
    args = ap.parse_args()
    out = __import__("pathlib").Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    if args.keywords:
        jobs = [(args.topic, [k.strip() for k in args.keywords.split(",") if k.strip()][:5])]
    else:
        kw = pd.read_csv(OUT / "keywords.csv")
        jobs = [(t, list(d.sort_values("order")["keyword"])[:5]) for t, d in kw.groupby("topic", sort=False)]
    old = pd.read_csv(out) if out.exists() else pd.DataFrame(columns=["topic", "keyword", "date", "value", "fetched_at", "url"])
    if not args.refresh:
        done = set(old["topic"])
        jobs = [j for j in jobs if j[0] not in done]
    else:
        old = old[~old["topic"].isin([t for t, _ in jobs])]
    if args.limit:
        jobs = jobs[:args.limit]
    print(f"Cần lấy {len(jobs)} chủ đề. Cấu hình: Toàn thế giới · 1 tháng qua · YouTube Search", flush=True)
    if not jobs:
        return

    br = TrendsBrowser(headless=False)
    try:
        for i, (topic, kws) in enumerate(jobs, 1):
            print(f"[{i}/{len(jobs)}] {topic}: {kws}", flush=True)
            rows, url = br.fetch(kws)
            if not rows:
                print("  ✗ không lấy được, bỏ qua (chạy lại sau sẽ thử tiếp)", flush=True)
                continue
            now = datetime.now().isoformat(timespec="seconds")
            new = pd.DataFrame(rows).assign(topic=topic, fetched_at=now, url=url)
            old = pd.concat([old, new[old.columns]], ignore_index=True)
            old.to_csv(out, index=False, encoding="utf-8")
            s = summarize(new.assign(topic=topic))
            print("  ✓ " + " | ".join(f"{r.keyword}: TB {r.demand:.1f}, xu hướng {r.trend_pct:+.0f}%" for r in s.itertuples()),
                  flush=True)
            if i < len(jobs):
                br.page.wait_for_timeout(random.uniform(8, 15) * 1000)   # nghỉ giữa các lượt
    finally:
        br.close()
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
