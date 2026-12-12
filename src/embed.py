"""Tính sentence embedding cho các câu trả lời đã sinh (có cache theo file).

  python -m src.embed --prompts infinity_chat100 --decoding top_p
  python -m src.embed --prompts infinity_chat100 --decoding top_p --embedder openai-3-small

Đầu ra: data/embeddings/<embedder>/<prompts>/<decoding>/<model>.npz
  emb: (n_prompts, n_samples, dim) float32, đã chuẩn hoá L2  |  pids: (n_prompts,)
"""
import argparse
import json
import re

import numpy as np

import os

from src.config import DEFAULT_EMBEDDER, EMB, EMBEDDERS, GEN

_MODEL_CACHE = {}


def clean_title(s):
    """Tiêu đề YouTube: lấy dòng không rỗng đầu tiên, bỏ ngoặc kép, tiền tố 'Title:'."""
    for line in s.splitlines():
        line = line.strip()
        if line:
            line = re.sub(r"^(\*\*)?(video )?title:?(\*\*)?\s*", "", line, flags=re.I)
            return line.strip().strip('"“”*').strip()
    return s.strip()


def get_encoder(embedder):
    if embedder in _MODEL_CACHE:
        return _MODEL_CACHE[embedder]
    name = EMBEDDERS[embedder]
    if embedder.startswith("openai"):
        from openai import OpenAI
        from src.config import load_openai_key
        load_openai_key()
        client = OpenAI()

        def enc(texts):
            out = []
            for i in range(0, len(texts), 512):
                r = client.embeddings.create(model=name, input=[t if t.strip() else " " for t in texts[i:i + 512]])
                out += [d.embedding for d in r.data]
            return np.asarray(out, dtype=np.float32)
    else:
        # Dùng transformers trực tiếp (sentence-transformers 5.x kéo theo torchcodec/FFmpeg, hay lỗi trên Windows).
        # bge: pooling = token [CLS]; MiniLM: mean pooling — đúng như model card.
        import torch
        from transformers import AutoModel, AutoTokenizer
        dev = "cuda" if _cuda() else "cpu"
        tok = AutoTokenizer.from_pretrained(name)
        m = AutoModel.from_pretrained(name).to(dev).eval()
        cls_pool = "bge" in name.lower()

        def enc(texts):
            out = []
            for i in range(0, len(texts), 128):
                b = tok(texts[i:i + 128], padding=True, truncation=True, max_length=512, return_tensors="pt").to(dev)
                with torch.no_grad():
                    h = m(**b).last_hidden_state
                if cls_pool:
                    v = h[:, 0]
                else:
                    mask = b["attention_mask"].unsqueeze(-1).float()
                    v = (h * mask).sum(1) / mask.sum(1)
                out.append(torch.nn.functional.normalize(v, dim=-1).float().cpu().numpy())
            return np.concatenate(out)
    _MODEL_CACHE[embedder] = enc
    return enc


def _cuda():
    if os.environ.get("EMBED_DEVICE") == "cpu":  # dùng CPU khi GPU đang bận sinh văn bản
        return False
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


def embed_texts(texts, embedder):
    e = get_encoder(embedder)(list(texts))
    e /= np.linalg.norm(e, axis=1, keepdims=True) + 1e-12
    return e


def embed_file(path, embedder, is_title=False):
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    rows.sort(key=lambda r: r["pid"])
    n = min(len(r["responses"]) for r in rows)
    texts = [clean_title(t) if is_title else t for r in rows for t in r["responses"][:n]]
    e = embed_texts(texts, embedder)
    return e.reshape(len(rows), n, -1), np.array([r["pid"] for r in rows])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", default="infinity_chat100")
    ap.add_argument("--decoding", default="top_p")
    ap.add_argument("--embedder", default=DEFAULT_EMBEDDER, choices=list(EMBEDDERS))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    src_dir = GEN / args.prompts / args.decoding
    dst = EMB / args.embedder / args.prompts / args.decoding
    dst.mkdir(parents=True, exist_ok=True)
    for f in sorted(src_dir.glob("*.jsonl")):
        out = dst / (f.stem + ".npz")
        if out.exists() and out.stat().st_mtime > f.stat().st_mtime and not args.force:
            print("cached", out.name)
            continue
        emb, pids = embed_file(f, args.embedder, is_title=args.prompts == "creator_prompts")
        np.savez_compressed(out, emb=emb, pids=pids)
        print("embedded", f.stem, emb.shape)


if __name__ == "__main__":
    main()
