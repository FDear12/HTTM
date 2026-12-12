"""Sinh tiêu đề YouTube trực tiếp cho một chủ đề mới (dùng cho app, chạy ở TIẾN TRÌNH RIÊNG).

App Streamlit đã giữ sẵn embedding và dữ liệu trong RAM; nạp thêm torch + mô hình trong cùng tiến trình
dễ làm máy 8 GB RAM sập. Chạy riêng thì xong việc là trả lại toàn bộ bộ nhớ.

  python -m youtube.live_generate --topic "night photography with a phone" --models qwen2.5-0.5b,olmo2-1b --n 8 --out x.json
Đầu ra JSON: {"titles": {"baseline": [[model, title], ...], "diverse": [...]}, "keywords": [bảng keyword]}
"""
import argparse
import gc
import json

import numpy as np

from src.config import MODELS
from src.embed import clean_title
from src.prepare_prompts import CONDITIONS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--topic", required=True)
    ap.add_argument("--models", required=True)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--conditions", default="baseline,diverse")
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-keywords", action="store_true")
    args = ap.parse_args()
    models = args.models.split(",")
    if len(models) > 1:
        # mỗi mô hình một tiến trình con: nạp liên tiếp nhiều mô hình trong 1 tiến trình hay làm Windows sập (RAM 8 GB)
        import os
        import subprocess
        import sys
        from pathlib import Path
        out = {c: [] for c in args.conditions.split(",")}
        for m in models:
            part = Path(args.out).with_suffix(f".{m}.json")
            subprocess.run([sys.executable, "-m", "youtube.live_generate", "--topic", args.topic, "--models", m,
                            "--n", str(args.n), "--conditions", args.conditions, "--out", str(part), "--no-keywords"],
                           env={**os.environ, "PYTHONUTF8": "1"})
            if part.exists():
                for c, v in json.loads(part.read_text(encoding="utf-8"))["titles"].items():
                    out[c] += v
                part.unlink()
            else:
                print(f"Bỏ qua {m} (lỗi khi sinh)", flush=True)
        return finish(args, out)
    conds = args.conditions.split(",")
    out = {c: [] for c in conds}
    for m in args.models.split(","):
        print(f"Đang nạp {m}...", flush=True)
        if MODELS[m].get("api") == "openai":   # gọi OpenAI API, không cần GPU
            from src.generate import OpenAIGenerator
            g = OpenAIGenerator(MODELS[m]["name"])
        else:
            from src.generate import HFGenerator
            g = HFGenerator(MODELS[m]["hf"], batch_size=32)   # nạp lần lượt, giải phóng sau mỗi mô hình (GPU 4 GB)
        for c in conds:
            ts = g.generate([CONDITIONS[c].replace("{topic}", args.topic)] * args.n, "top_p", 48,
                            seed=int(np.random.randint(1e6)))
            out[c] += [[m, clean_title(t)] for t in ts]
        del g
        gc.collect()
        if "hf" in MODELS[m]:
            import torch
            torch.cuda.empty_cache()
        print(f"Xong {m}", flush=True)
    return finish(args, out)


def finish(args, out):
    rec = []
    if not args.no_keywords and any(out.values()):
        print("Đang rút keyword...", flush=True)
        from youtube.keywords import keyword_table
        rec = keyword_table(args.topic, {c: [tuple(x) for x in v] for c, v in out.items()}).to_dict("records")
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"titles": out, "keywords": rec}, f, ensure_ascii=False)
    print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
