# Ghi chú nghiên cứu — Artificial Hivemind (NeurIPS 2025, D&B Track, Oral)

> Jiang, Chai, Li, Liu, Fok, Dziri, Tsvetkov, Sap, Albalak, Choi. *Artificial Hivemind: The Open-Ended
> Homogeneity of Language Models (and Beyond)*. arXiv:2510.22954.
> Code: https://github.com/liweijiang/artificial-hivemind · Dữ liệu: HF collection `liweijiang/artificial-hivemind`

## 1. Nguồn đã đọc / tải

| Nguồn | Nội dung | Trạng thái |
|---|---|---|
| Bài báo (70 trang, PDF trong thư mục gốc) | Toàn văn, phụ lục B, C, D | Đã trích text → `references/paper_text.txt` (không commit) |
| Repo GitHub gốc | 17 script phân tích; **không có** code sinh văn bản, không có dữ liệu sinh | Clone → `references/original_repo/` (không commit) |
| `liweijiang/infinite-chats-eval` | 100 truy vấn INFINITY-CHAT100 (chỉ có cột `query`) | `data/raw/`, `data/prompts/infinity_chat100.jsonl` |
| `liweijiang/infinite-chats-taxonomy` | 26.066 truy vấn mở + nhãn phân loại (184 MB) | `data/raw/` (không commit) |
| `liweijiang/infinite-chats-human-absolute` | 750 cặp (query, response) × 25 nhãn người 1–5 | `data/raw/` — dùng cho E5 |
| `liweijiang/infinite-chats-human-pairwise` | 500 bộ ba × 25 nhãn so sánh cặp | Chưa dùng |
| Trang NeurIPS / SlidesLive | Bài được chọn Oral, trình bày 3/12/2025 tại San Diego | Chỉ tham khảo |

Tìm kiếm diễn đàn: hầu như không có tranh luận phản biện công khai (chủ yếu bài giới thiệu, LinkedIn). Không thấy
nhóm nào công bố tái lập độc lập → đây là khoảng trống mà báo cáo của nhóm có thể nêu.

## 2. Thiết lập gốc (Appendix C.1) — những gì phải "giữ" và những gì được "đổi"

| Thành phần | Bài gốc | Dự án này | Lý do |
|---|---|---|---|
| Truy vấn | INFINITY-CHAT100 (100) | **Giữ nguyên 100** | Có sẵn trên HF |
| Giải mã top-p | p=0.9, T=1.0 | **Giữ nguyên** | |
| Giải mã min-p | top-p=1.0, min-p=0.1, T=2.0 | **Giữ nguyên** (3 mô hình) | Giới hạn thời gian GPU |
| Độ dài tối đa | 2048 token | 256 token | GPU 4 GB |
| Số mẫu / truy vấn / mô hình | 50 | 30 | Thời gian |
| Mô hình | 25 chính (70+ tổng), tới 405B, A100/H100 + API | 6 mô hình mở 0.5–1.7B, 4 họ (Qwen, SmolLM, OLMo, Llama-TinyLlama) | RTX 3050 Ti 4 GB; Llama/Gemma bị khoá (gated) |
| Embedding | OpenAI `text-embedding-3-small` | `BAAI/bge-small-en-v1.5` (mặc định) + tuỳ chọn OpenAI | Chạy lại được không cần trả phí |
| Độ đo | cos trung bình theo cặp, chia 10 khoảng | Giữ nguyên + thêm **hiệu chỉnh theo baseline cặp ngẫu nhiên** | Embedder khác có thang khác |

## 3. Con số gốc để so sánh

- **Intra-model (Fig. 4)**: 79% truy vấn có cos TB > 0.8 (25 mô hình chính). Trung bình **mọi** mô hình (Table 6): 33.65% ở 0.9–1.0 + 36.47% ở 0.8–0.9 = **70.1%**.
- Mô hình nhỏ trong Table 6 (cùng mô hình ta chạy): Qwen2.5-0.5B **24%** >0.8; Qwen2.5-1.5B **42%**; Qwen3-1.7B **74%** → bài gốc cho thấy mô hình nhỏ *ít* lặp hơn mô hình lớn. Toàn bộ bảng: `references/paper_table6_intra_model.csv`.
- **Min-p (Fig. 5)**: 61.2% > 0.8, 81% > 0.7.
- **Cặp ngẫu nhiên** (khác truy vấn) với text-embedding-3-small: 100% nằm trong 0.1–0.2.
- **Inter-model (Fig. 6)**: cos TB giữa các mô hình 0.71–0.82 (DeepSeek-V3 vs qwen-max 0.82).
- **Top-N unique models (Fig. 8)**: TB ~8 mô hình khác nhau trong 50 phản hồi gần nhất (trên 25 mô hình × 50).
- **Ẩn dụ thời gian (Fig. 1)**: 2 cụm: "time is a river" (chính) và "time is a weaver".
- **Paraphrase (C.4)**: within-prompt 0.821, cross-paraphrase 0.781.
- **Hiệu chỉnh (Fig. 10)**: Spearman giữa điểm mô hình và điểm TB người giảm rõ trên tập chất lượng tương đương (Tukey) và tập bất đồng cao (entropy).

## 4. Cách code gốc tính (đã đọc để làm đúng)

- `main_analysis_within_model.py`: với mỗi truy vấn, cos của mọi cặp (tam giác trên) → trung bình → `np.histogram(bins=10, range=(0,1))` → %.
- `main_analysis_across_models.py`: cos TB giữa toàn bộ phản hồi của mô hình A và B, trung bình theo truy vấn.
- `main_analysis_unique_model_counts.py`: gộp phản hồi mọi mô hình cho 1 truy vấn; với mỗi phản hồi lấy N láng giềng gần nhất (khoảng cách cosine, bỏ chính nó), đếm số mô hình khác nhau; trung bình.
- `human_annotations/main_analysis_abs.py`: Tukey fences trên điểm TB người (k = 0.5…3.0); tập bất đồng = top x% entropy Shannon (log2) của 25 nhãn; **Spearman** gộp.
- `main_run_lm_ppl.py`: perplexity của cả hội thoại (chat template). Dự án này dùng perplexity **chỉ phần câu trả lời** có điều kiện theo truy vấn (ghi rõ trong Methods).

## 5. Hạn chế tác giả tự nêu → khoảng trống cho báo cáo

1. Chỉ tiếng Anh. 2. Chỉ đo đa dạng bằng embedding. 3. Chưa giải thích nguyên nhân.
4. Mô hình lớn, tài nguyên lớn → chưa rõ hiện tượng có ở mô hình nhỏ chạy cục bộ (thứ mà nhiều nhà sáng tạo/doanh nghiệp nhỏ thực sự dùng).
5. Chưa đo trên **tác vụ ứng dụng cụ thể** (tiêu đề video) và chưa thử **can thiệp bằng prompt** (diversity / persona prompting).
