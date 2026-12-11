"""Sinh nhiều câu trả lời cho mỗi prompt bằng mô hình HF cục bộ hoặc OpenAI API.

Ví dụ:
  python -m src.generate --model qwen2.5-0.5b --prompts infinity_chat100 --decoding top_p --n 20
  python -m src.generate --model qwen3-1.7b --prompts creator_prompts --decoding top_p --n 20 --max-new-tokens 40

Đầu ra: data/generations/<prompts>/<decoding>/<model>.jsonl, mỗi dòng
  {"pid", "prompt", "responses": [...], "inputs": [...] (nếu prompt khác nhau theo mẫu), ...}
Chạy lại lệnh sẽ bỏ qua các pid đã sinh (resume được khi bị ngắt).
"""
import argparse
import json
import os
import random
import time
import zlib

from src.config import DECODING, GEN, MAX_NEW_TOKENS, MODELS, N_SAMPLES, PROMPTS, SEED


def load_prompts(name, limit=None):
    rows = [json.loads(l) for l in open(PROMPTS / f"{name}.jsonl", encoding="utf-8")]
    return rows[:limit] if limit else rows


def expand_inputs(row, n, rng):
    """Trả về n chuỗi đầu vào cho một prompt (điều kiện persona: mỗi mẫu một persona)."""
    if "personas" in row:
        return [row["prompt"].replace("{persona}", rng.choice(row["personas"])) for _ in range(n)]
    return [row["prompt"]] * n


def out_path(prompts, decoding, model):
    p = GEN / prompts / decoding
    p.mkdir(parents=True, exist_ok=True)
    return p / f"{model}.jsonl"


def done_pids(path):
    if not path.exists():
        return set()
    return {json.loads(l)["pid"] for l in open(path, encoding="utf-8") if l.strip()}


# ----------------------------------------------------------------------------- HF backend
class HFGenerator:
    def __init__(self, hf_id, batch_size):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(hf_id)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(hf_id, dtype=dtype)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device).eval()
        self.batch_size = batch_size

    def _chat(self, text):
        msgs = [{"role": "user", "content": text}]
        # enable_thinking=False: tắt chế độ suy nghĩ của Qwen3 (mô hình khác bỏ qua tham số này)
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                            enable_thinking=False)

    def generate(self, inputs, decoding, max_new_tokens, seed):
        torch = self.torch
        texts = [self._chat(t) for t in inputs]
        outs, i, bs = [], 0, self.batch_size
        while i < len(texts):
            chunk = texts[i:i + bs]
            enc = self.tok(chunk, return_tensors="pt", padding=True, add_special_tokens=False).to(self.device)
            torch.manual_seed(seed + i)
            try:
                with torch.no_grad():
                    gen = self.model.generate(**enc, max_new_tokens=max_new_tokens,
                                              pad_token_id=self.tok.pad_token_id, **DECODING[decoding])
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                bs = max(1, bs // 2)
                print(f"  OOM -> batch_size={bs}")
                continue
            new = gen[:, enc["input_ids"].shape[1]:]
            outs += [s.strip() for s in self.tok.batch_decode(new, skip_special_tokens=True)]
            i += len(chunk)
        self.batch_size = bs
        return outs


# ----------------------------------------------------------------------------- OpenAI backend
class OpenAIGenerator:
    def __init__(self, name):
        from openai import OpenAI
        from src.config import load_openai_key
        load_openai_key()
        self.client = OpenAI()
        self.name = name

    import threading
    LOCK = threading.Lock()
    MAX_N = {"gpt-5.4-mini": 8, "gpt-5.4": 8, "gpt-6.1-terra": 8}   # giới hạn số mẫu n mỗi lần gọi
    # Terra mặc định suy nghĩ ngầm và khi đó không nhận top_p; tắt suy nghĩ (effort "none") thì nhận đủ
    # top_p=0.9, T=1.0 như bài gốc và không tốn token ẩn (giống gpt-5.4 / 5.4-mini mặc định không suy nghĩ).
    EXTRA = {"gpt-6.1-terra": {"reasoning_effort": "none"}}

    def _call(self, text, k, max_new_tokens, seed):
        lim = self.MAX_N.get(self.name, 128)
        if k > lim:   # chia nhỏ, mỗi phần một seed khác để không lặp lại cùng mẫu
            outs = []
            for j in range(0, k, lim):
                outs += self._call(text, min(lim, k - j), max_new_tokens, seed + j)
            return outs
        cfg = DECODING["top_p"]
        for attempt in range(6):
            try:
                r = self.client.chat.completions.create(
                    model=self.name, messages=[{"role": "user", "content": text}], n=k, seed=seed,
                    temperature=cfg["temperature"], top_p=cfg["top_p"],
                    max_completion_tokens=max_new_tokens, **self.EXTRA.get(self.name, {}))
                break
            except Exception as e:   # lỗi mạng / quá tải tạm thời: chờ rồi thử lại
                if "insufficient_quota" in str(e) or "invalid_request_error" in str(e) or attempt == 5:
                    raise
                time.sleep(5 * (attempt + 1))
        # lưu lịch sử sử dụng token của từng lần gọi (logs/ không commit)
        log = GEN.parents[1] / "logs" / "openai_calls.jsonl"
        log.parent.mkdir(exist_ok=True)
        with self.LOCK, open(log, "a", encoding="utf-8") as f:   # nhiều luồng: khoá để không ghi chồng dòng
            f.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "model": self.name, "n": k,
                                "prompt_tokens": r.usage.prompt_tokens, "completion_tokens": r.usage.completion_tokens,
                                "reasoning_tokens": getattr(getattr(r.usage, "completion_tokens_details", None),
                                                            "reasoning_tokens", 0) or 0,
                                "prompt": text[:200]}, ensure_ascii=False) + "\n")
        return [(c.message.content or "").strip() for c in r.choices]

    def generate(self, inputs, decoding, max_new_tokens, seed):
        if decoding != "top_p":
            raise ValueError("OpenAI API không hỗ trợ min-p; chỉ dùng top_p.")
        from concurrent.futures import ThreadPoolExecutor
        # gom các input giống nhau để dùng tham số n (input chỉ tính tiền 1 lần), rồi trả về ĐÚNG thứ tự inputs
        pos = {}
        for i, t in enumerate(inputs):
            pos.setdefault(t, []).append(i)
        with ThreadPoolExecutor(8) as ex:
            res = dict(zip(pos, ex.map(lambda t: self._call(t, len(pos[t]), max_new_tokens, seed), pos)))
        outs = [None] * len(inputs)
        for t, idx in pos.items():
            for i, o in zip(idx, res[t]):
                outs[i] = o
        return outs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--prompts", default="infinity_chat100")
    ap.add_argument("--decoding", default="top_p", choices=list(DECODING))
    ap.add_argument("--n", type=int, default=N_SAMPLES)
    ap.add_argument("--limit", type=int, default=None, help="chỉ lấy N prompt đầu")
    ap.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    ap.add_argument("--batch-size", type=int, default=20)
    args = ap.parse_args()

    spec = MODELS[args.model]
    rows = load_prompts(args.prompts, args.limit)
    path = out_path(args.prompts, args.decoding, args.model)
    skip = done_pids(path)
    todo = [r for r in rows if r["pid"] not in skip]
    print(f"[{args.model}] {args.prompts}/{args.decoding}: {len(todo)} prompt cần sinh ({len(skip)} đã có)")
    if not todo:
        return

    gen = OpenAIGenerator(spec["name"]) if spec.get("api") == "openai" else HFGenerator(spec["hf"], args.batch_size)

    # Gom nhiều prompt vào một lần gọi generate để tận dụng GPU (batch = n * prompts_per_call).
    ppc = max(1, args.batch_size // args.n)
    t0, done = time.time(), 0
    with open(path, "a", encoding="utf-8") as f:
        for s in range(0, len(todo), ppc):
            group = todo[s:s + ppc]
            seed = SEED + zlib.crc32(group[0]["pid"].encode()) % 10_000
            rng = random.Random(seed)
            all_inputs = [expand_inputs(r, args.n, rng) for r in group]
            flat = [t for ins in all_inputs for t in ins]
            outs = gen.generate(flat, args.decoding, args.max_new_tokens, seed)
            for j, (row, inputs) in enumerate(zip(group, all_inputs)):
                rec = {k2: v for k2, v in row.items() if k2 != "personas"}
                rec.update({"model": args.model, "decoding": args.decoding,
                            "responses": outs[j * args.n:(j + 1) * args.n]})
                if len(set(inputs)) > 1:
                    rec["inputs"] = inputs
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            done += len(group)
            el = time.time() - t0
            print(f"  {done}/{len(todo)} {group[-1]['pid']}  {el / done:.1f}s/prompt  "
                  f"ETA {el / done * (len(todo) - done) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    main()
