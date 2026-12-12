"""Gọi thử ít truy vấn với mô hình OpenAI để đo TOKEN THẬT trước khi chạy hàng loạt.

  python -m src.openai_probe --models gpt-4o-mini,gpt-4.1-mini,gpt-5.4-mini --k 5 --n 5

- E1/E2: k truy vấn đầu của INFINITY-CHAT100, mỗi truy vấn n mẫu (top-p 0.9, T 1.0, tối đa 256 token).
- E3   : k prompt tiêu đề YouTube (baseline), mỗi prompt n tiêu đề (tối đa 40 token).
- Mô hình suy luận (gpt-5.x…): nếu API từ chối temperature/top_p thì chạy cài đặt mặc định,
  reasoning_effort thấp nhất mà API nhận, và ghi lại điều đó.
Lưu TOÀN BỘ lịch sử (yêu cầu, câu trả lời, usage) vào logs/openai_probe/calls.jsonl (logs/ không commit)
và bảng ước tính token cho toàn bộ thí nghiệm vào logs/openai_probe/estimate.csv.
"""
import argparse
import json
import time
from datetime import datetime

import pandas as pd

from src.config import DATA, DECODING, MAX_NEW_TOKENS, N_SAMPLES, ROOT, load_openai_key

LOG = ROOT / "logs" / "openai_probe"
FULL = {"e1e2": (100, N_SAMPLES), "e3": (90, N_SAMPLES)}   # số prompt, số mẫu/prompt khi chạy đầy đủ


def call(client, model, prompt, n, max_tokens, state):
    """Một lần gọi. state nhớ mô hình này nhận tham số nào để không gửi lại tham số bị từ chối."""
    from openai import BadRequestError
    kw = {"model": model, "messages": [{"role": "user", "content": prompt}]}
    if state.get("sampling", True):
        kw.update(temperature=DECODING["top_p"]["temperature"], top_p=DECODING["top_p"]["top_p"])
    if state.get("effort"):
        kw["reasoning_effort"] = state["effort"]
    kw["max_completion_tokens"] = max_tokens + state.get("extra", 0)
    if state.get("n", True):
        kw["n"] = n
    try:
        r = client.chat.completions.create(**kw)
    except BadRequestError as e:
        msg = str(e).lower()
        if ("temperature" in msg or "top_p" in msg) and state.get("sampling", True):
            state["sampling"] = False
            # mô hình suy luận: chừa chỗ cho token suy nghĩ ngầm, đặt mức suy nghĩ thấp
            state.setdefault("effort", "minimal")
            state.setdefault("extra", 2000)
            return call(client, model, prompt, n, max_tokens, state)
        if "reasoning_effort" in msg and state.get("effort"):
            state["effort"] = {"minimal": "low", "low": None}.get(state["effort"])
            return call(client, model, prompt, n, max_tokens, state)
        if "'n'" in msg or " n " in msg or "number of choices" in msg:
            state["n"] = False
        else:
            raise
        return call(client, model, prompt, n, max_tokens, state)
    if state.get("n", True):
        return [r], kw
    rs = [r] + [client.chat.completions.create(**kw) for _ in range(n - 1)]
    return rs, kw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="gpt-4o-mini,gpt-4.1-mini,gpt-5.4-mini")
    ap.add_argument("--k", type=int, default=5, help="số prompt thử mỗi phần")
    ap.add_argument("--n", type=int, default=5, help="số mẫu mỗi prompt")
    args = ap.parse_args()
    print("Dùng key từ biến .env:", load_openai_key())
    from openai import OpenAI
    client = OpenAI()
    LOG.mkdir(parents=True, exist_ok=True)
    ic = [json.loads(l) for l in open(DATA / "prompts" / "infinity_chat100.jsonl", encoding="utf-8")][:args.k]
    yt = [json.loads(l) for l in open(DATA / "prompts" / "creator_prompts.jsonl", encoding="utf-8")
          if '"baseline"' in l][:args.k]
    rows = []
    with open(LOG / "calls.jsonl", "a", encoding="utf-8") as log:
        for model in args.models.split(","):
            state = {}
            for part, prompts, mt in (("e1e2", ic, MAX_NEW_TOKENS), ("e3", yt, 40)):
                for p in prompts:
                    t0 = time.time()
                    try:
                        rs, kw = call(client, model, p["prompt"], args.n, mt, state)
                    except Exception as e:
                        print(f"[{model}] {part} {p['pid']}: LỖI {type(e).__name__}: {str(e)[:200]}", flush=True)
                        rows.append({"model": model, "part": part, "pid": p["pid"], "error": str(e)[:300]})
                        continue
                    texts = [c.message.content for r in rs for c in r.choices]
                    u_in = sum(r.usage.prompt_tokens for r in rs)
                    u_out = sum(r.usage.completion_tokens for r in rs)
                    u_rs = sum(getattr(getattr(r.usage, "completion_tokens_details", None), "reasoning_tokens", 0) or 0
                               for r in rs)
                    rec = {"time": datetime.now().isoformat(timespec="seconds"), "model": model, "part": part,
                           "pid": p["pid"], "prompt": p["prompt"], "params": {k: v for k, v in kw.items() if k != "messages"},
                           "n_calls": len(rs), "responses": texts, "prompt_tokens": u_in, "completion_tokens": u_out,
                           "reasoning_tokens": u_rs, "seconds": round(time.time() - t0, 1)}
                    log.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    log.flush()
                    rows.append({k: rec[k] for k in ("model", "part", "pid", "n_calls", "prompt_tokens",
                                                     "completion_tokens", "reasoning_tokens", "seconds")}
                                | {"n_resp": len(texts), "empty": sum(not (t or "").strip() for t in texts),
                                   "sampling_params": "top_p=0.9,T=1.0" if state.get("sampling", True) else "mặc định",
                                   "effort": state.get("effort")})
                    print(f"[{model}] {part} {p['pid']}: in={u_in} out={u_out} (suy nghĩ {u_rs}) "
                          f"rỗng={rows[-1]['empty']}/{len(texts)} | {(texts[0] or '').strip()[:70]!r}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(LOG / "probe_rows.csv", index=False, encoding="utf-8")
    ok = df[df.get("error").isna()] if "error" in df else df
    est = []
    for (model, part), d in ok.groupby(["model", "part"]):
        n_p, n_s = FULL[part]
        per_resp_out = d.completion_tokens.sum() / d.n_resp.sum()
        per_call_in = d.prompt_tokens.sum() / d.n_calls.sum()
        calls_full = n_p * (1 if d.n_calls.max() == 1 else n_s)
        est.append({"model": model, "part": part, "probe_in": int(d.prompt_tokens.sum()),
                    "probe_out": int(d.completion_tokens.sum()), "probe_reasoning": int(d.reasoning_tokens.sum()),
                    "out_per_response": round(per_resp_out, 1), "full_in_tokens": int(per_call_in * calls_full),
                    "full_out_tokens": int(per_resp_out * n_p * n_s), "sampling": d.sampling_params.iloc[-1],
                    "empty_responses": int(d["empty"].sum())})
    e = pd.DataFrame(est)
    e.to_csv(LOG / "estimate.csv", index=False, encoding="utf-8")
    print("\nƯỚC TÍNH TOKEN KHI CHẠY ĐẦY ĐỦ:\n" + e.to_string(index=False))


if __name__ == "__main__":
    main()
