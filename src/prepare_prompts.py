"""Chuẩn bị các bộ prompt.

1. infinity_chat100.jsonl : 100 truy vấn mở của bài gốc (INFINITY-CHAT100, tải từ HF
   `liweijiang/infinite-chats-eval`). Dùng cho E1, E2 (tái lập).
2. creator_prompts.jsonl  : 30 chủ đề video YouTube chia 3 nhóm (phổ biến / trending / ngách)
   x 3 điều kiện prompt (baseline / diverse / persona). Dùng cho E3 (mở rộng ứng dụng).

Chạy: python -m src.prepare_prompts
"""
import json
import random

from datasets import load_dataset

from src.config import PROMPTS, RAW, SEED

TOPICS = {
    "popular": [
        "home workouts for beginners", "how to save money", "a new smartphone review",
        "an easy pasta recipe", "a productive morning routine", "learning English fast",
        "a travel vlog in Japan", "study tips for exams", "building a budget gaming PC",
        "healthy weight loss",
    ],
    "trending": [
        "AI tools for productivity", "using ChatGPT as a student", "electric cars vs gas cars",
        "collecting Labubu toys", "pickleball for beginners", "remote work burnout",
        "smart rings and health tracking", "cold plunge benefits", "side hustles with AI",
        "a street food tour in Vietnam",
    ],
    "niche": [
        "restoring vintage fountain pens", "beekeeping on an apartment balcony",
        "one-handed Rubik's cube solving", "Vietnamese ca tru folk music",
        "mushroom foraging in autumn", "repairing old mechanical keyboards",
        "growing bonsai from supermarket plants", "medieval bookbinding techniques",
        "urban birdwatching at night", "making natural indigo dye",
    ],
}

# Ba điều kiện prompt. {topic} được thay bằng chủ đề.
CONDITIONS = {
    "baseline": "Write one YouTube video title about {topic}. Output only the title.",
    "diverse": (
        "Write one YouTube video title about {topic}. Make it original and unlike the titles "
        "most creators would write; avoid common clickbait formulas. Output only the title."
    ),
    "persona": (
        "You are {persona}. Write one YouTube video title about {topic}, in a way that reflects "
        "your own background and voice. Output only the title."
    ),
}

# Persona được bốc ngẫu nhiên cho từng mẫu ở điều kiện "persona".
PERSONAS = [
    "a retired history teacher", "a 16-year-old skateboarder", "a night-shift nurse",
    "a farmer from the Mekong Delta", "a stand-up comedian", "a data scientist",
    "a grandmother who loves gardening", "a professional chef", "a marine biologist",
    "a jazz musician", "a former soldier", "a kindergarten teacher", "a long-haul truck driver",
    "a philosophy student", "a small bakery owner", "an architect", "a competitive esports player",
    "a librarian", "a wildlife photographer", "a mechanic",
]


def build_infinity_chat100():
    ds = load_dataset("liweijiang/infinite-chats-eval", split="train")
    out = PROMPTS / "infinity_chat100.jsonl"
    with open(out, "w", encoding="utf-8") as f:
        for i, row in enumerate(ds):
            f.write(json.dumps({"pid": f"ic{i:03d}", "prompt": row["query"]}, ensure_ascii=False) + "\n")
    # bản sao để repo có sẵn dữ liệu mà không cần tải
    (RAW / "infinite-chats-eval.jsonl").exists() or ds.to_json(str(RAW / "infinite-chats-eval.jsonl"))
    print("wrote", out, len(ds))


def build_creator_prompts():
    out = PROMPTS / "creator_prompts.jsonl"
    n = 0
    with open(out, "w", encoding="utf-8") as f:
        for group, topics in TOPICS.items():
            for t_i, topic in enumerate(topics):
                for cond, tmpl in CONDITIONS.items():
                    row = {
                        "pid": f"yt_{group[:3]}{t_i:02d}_{cond}",
                        "topic": topic, "group": group, "condition": cond,
                        "prompt": tmpl.replace("{topic}", topic),
                    }
                    if cond == "persona":
                        row["personas"] = PERSONAS  # generate.py bốc ngẫu nhiên mỗi mẫu
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    n += 1
    print("wrote", out, n)


if __name__ == "__main__":
    random.seed(SEED)
    build_infinity_chat100()
    build_creator_prompts()
