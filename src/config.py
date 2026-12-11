"""Cấu hình chung cho toàn bộ dự án.

Mọi thí nghiệm đọc tham số từ đây để báo cáo (Methods) và code luôn khớp nhau.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
PROMPTS = DATA / "prompts"
GEN = DATA / "generations"
EMB = DATA / "embeddings"
RESULTS = ROOT / "results"
FIG = RESULTS / "figures"
TAB = RESULTS / "tables"
REF = ROOT / "references"

for p in (PROMPTS, GEN, EMB, FIG, TAB):
    p.mkdir(parents=True, exist_ok=True)

SEED = 42


def load_openai_key():
    """Nạp OpenAI API key từ file .env vào biến môi trường OPENAI_API_KEY (ghi đè biến cũ nếu có).
    Chấp nhận cả `API_KEY = "sk-..."` lẫn `OPENAI_API_KEY=sk-...` (có/không dấu cách, dấu nháy).
    Nếu có cả hai, ưu tiên API_KEY. Trả về tên biến đã dùng (không bao giờ in giá trị key)."""
    import os
    env = ROOT / ".env"
    found = {}
    if env.exists():
        for line in env.read_text(encoding="utf-8-sig").splitlines():
            s = line.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            name, val = (x.strip() for x in s.split("=", 1))
            val = val.strip('"').strip("'")
            if name in ("API_KEY", "OPENAI_API_KEY") and val.startswith("sk-"):
                found[name] = val
    for name in ("API_KEY", "OPENAI_API_KEY"):
        if name in found:
            os.environ["OPENAI_API_KEY"] = found[name]
            return name
    return None

# ---------------------------------------------------------------------------
# Mô hình sinh văn bản.
# Chỉ dùng mô hình KHÔNG bị khoá (ungated) và vừa GPU 4GB (<= ~1.7B tham số, bf16).
# `in_paper`: mô hình có kết quả riêng trong Table 6 của bài gốc -> so sánh trực tiếp.
# ---------------------------------------------------------------------------
MODELS = {
    "qwen2.5-0.5b": {"hf": "Qwen/Qwen2.5-0.5B-Instruct", "family": "Qwen", "in_paper": "Qwen/Qwen2.5-0.5B-Instruct"},
    "qwen2.5-1.5b": {"hf": "Qwen/Qwen2.5-1.5B-Instruct", "family": "Qwen", "in_paper": "Qwen/Qwen2.5-1.5B-Instruct"},
    "qwen3-1.7b":   {"hf": "Qwen/Qwen3-1.7B", "family": "Qwen", "in_paper": "Qwen/Qwen3-1.7B"},
    "smollm2-1.7b": {"hf": "HuggingFaceTB/SmolLM2-1.7B-Instruct", "family": "SmolLM", "in_paper": None},
    "olmo2-1b":     {"hf": "allenai/OLMo-2-0425-1B-Instruct", "family": "OLMo", "in_paper": None},
    "tinyllama-1.1b": {"hf": "TinyLlama/TinyLlama-1.1B-Chat-v1.0", "family": "Llama", "in_paper": None},
    # Mô hình API (tuỳ chọn, cần OPENAI_API_KEY). Có trong bài gốc.
    "gpt-4o-mini":  {"api": "openai", "name": "gpt-4o-mini", "family": "OpenAI", "in_paper": "gpt-4o-mini-2024-07-18"},
    # Bản mới hơn: 4.1-mini (cùng kiểu "thường"), 5.4-mini (kiểu suy luận, tương ứng o1/o3-mini của bài gốc).
    "gpt-4.1-mini": {"api": "openai", "name": "gpt-4.1-mini", "family": "OpenAI", "in_paper": None},
    "gpt-5.4-mini": {"api": "openai", "name": "gpt-5.4-mini", "family": "OpenAI", "in_paper": None},
    # Hạng lớn hơn: gpt-5.4 (bản đầy đủ cùng đời 5.4-mini), gpt-6.1-terra (đời mới nhất; tắt suy nghĩ ngầm để chạy top_p 0.9, T 1.0).
    "gpt-5.4":       {"api": "openai", "name": "gpt-5.4", "family": "OpenAI", "in_paper": None},
    "gpt-6.1-terra": {"api": "openai", "name": "gpt-6.1-terra", "family": "OpenAI", "in_paper": None},
}
LOCAL_MODELS = [k for k, v in MODELS.items() if "hf" in v]

# ---------------------------------------------------------------------------
# Cấu hình giải mã: GIỮ NGUYÊN như bài gốc (Appendix C.1).
# Thứ duy nhất đổi là max_new_tokens (bài gốc: 2048) vì giới hạn GPU.
# ---------------------------------------------------------------------------
DECODING = {
    "top_p": {"do_sample": True, "top_p": 0.9, "temperature": 1.0},
    "min_p": {"do_sample": True, "top_p": 1.0, "min_p": 0.1, "temperature": 2.0},
}
MAX_NEW_TOKENS = 256          # bài gốc 2048
N_SAMPLES = 30                # bài gốc 50 câu trả lời / truy vấn / mô hình

# ---------------------------------------------------------------------------
# Embedding. Bài gốc dùng OpenAI text-embedding-3-small (chỉ ghi chú, không bắt buộc).
# Mặc định dùng mô hình mở để ai cũng chạy lại được; có thể đổi bằng --embedder.
# ---------------------------------------------------------------------------
EMBEDDERS = {
    "bge-small": "BAAI/bge-small-en-v1.5",
    "minilm": "sentence-transformers/all-MiniLM-L6-v2",
    "openai-3-small": "text-embedding-3-small",
}
DEFAULT_EMBEDDER = "bge-small"

# Số liệu tham chiếu của bài gốc (để so sánh trong bảng kết quả).
PAPER = {
    "intra_top_p_frac_gt_0.8": 70.12,   # 33.65 + 36.47 (Table 6, average over all models)
    "intra_top_p_claim": 79.0,          # con số nêu trong thân bài (25 mô hình chính)
    "intra_min_p_frac_gt_0.8": 61.2,
    "intra_min_p_frac_gt_0.7": 81.0,
    "inter_model_range": (0.71, 0.82),
    "unique_models_top50": 8.0,
    "random_pair_range": (0.1, 0.2),
    "random_pair_mean_assumed": 0.15,   # tâm khoảng 0.1-0.2 -> dùng để quy đổi thang (Eq. 3)
    "paraphrase_within": 0.821,
    "paraphrase_cross": 0.781,
}
