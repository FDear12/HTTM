"""E4 (tuỳ chọn): thu thập tiêu đề video YouTube THẬT cho 30 chủ đề của E3.

Cần YOUTUBE_API_KEY (Google Cloud Console -> bật "YouTube Data API v3" -> tạo API key),
đặt trong file .env ở thư mục gốc:   YOUTUBE_API_KEY=...
File .env đã nằm trong .gitignore, KHÔNG đẩy lên GitHub.

  python -m src.youtube_collect --pages 2

Quota: search.list = 100 đơn vị/lần gọi; 30 chủ đề x 2 trang = 6.000 đơn vị (< 10.000/ngày miễn phí).
Đầu ra: data/raw/youtube_titles.jsonl  (video_id, topic, group, title, published_at, channel_id)
Chỉ chia sẻ video_id + script này trong repo; tôn trọng Điều khoản dịch vụ API của YouTube.
"""
import argparse
import html
import json
import os
import urllib.parse
import urllib.request

from src.config import RAW, ROOT
from src.prepare_prompts import TOPICS

API = "https://www.googleapis.com/youtube/v3/search"


def load_key():
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith("YOUTUBE_API_KEY="):
                return line.split("=", 1)[1].strip().strip('"')
    return os.environ.get("YOUTUBE_API_KEY")


def search(key, q, page_token=None):
    params = {"part": "snippet", "q": q, "type": "video", "maxResults": 50, "order": "relevance",
              "relevanceLanguage": "en", "key": key}
    if page_token:
        params["pageToken"] = page_token
    with urllib.request.urlopen(API + "?" + urllib.parse.urlencode(params), timeout=30) as r:
        return json.load(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", type=int, default=2)
    args = ap.parse_args()
    key = load_key()
    if not key:
        raise SystemExit("Thiếu YOUTUBE_API_KEY (đặt trong .env). Xem docstring.")
    out = RAW / "youtube_titles.jsonl"
    seen = set()
    with open(out, "w", encoding="utf-8") as f:
        for group, topics in TOPICS.items():
            for topic in topics:
                tok, n = None, 0
                for _ in range(args.pages):
                    res = search(key, topic, tok)
                    for it in res.get("items", []):
                        vid = it["id"]["videoId"]
                        if vid in seen:
                            continue
                        seen.add(vid)
                        sn = it["snippet"]
                        f.write(json.dumps({"video_id": vid, "topic": topic, "group": group,
                                            "title": html.unescape(sn["title"]),
                                            "published_at": sn["publishedAt"], "channel_id": sn["channelId"]},
                                           ensure_ascii=False) + "\n")
                        n += 1
                    tok = res.get("nextPageToken")
                    if not tok:
                        break
                print(f"{topic}: {n} video")
    # bản chỉ có video_id để commit (tôn trọng ToS của YouTube)
    import pandas as pd
    pd.read_json(out, lines=True)[["video_id", "topic", "group"]].to_csv(RAW / "youtube_video_ids.csv", index=False)
    print("wrote", out, "and youtube_video_ids.csv")


if __name__ == "__main__":
    main()
