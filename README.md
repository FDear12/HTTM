# 🐝 Artificial Hivemind ở mô hình nhỏ: tái lập và mở rộng sang ý tưởng nội dung YouTube

| | |
|---|---|
| **Tên học phần** | Các hệ thống thông minh |
| **Lớp học phần** | Các HTTM 22.10 |
| **Nhóm** | 08 |
| **Đơn vị** | Khoa Công nghệ Thông tin, Trường Đại học Bách khoa – Đại học Đà Nẵng |
| **Tên đề tài** | Tái lập và mở rộng bài báo *Artificial Hivemind: The Open-Ended Homogeneity of Language Models (and Beyond)* (Jiang et al., NeurIPS 2025) sang ý tưởng nội dung YouTube |

**Thành viên nhóm** (GitHub ID để theo dõi đóng góp code):

| Thành viên | MSSV | GitHub ID |
|---|---|---|
| Đỗ Nguyễn Hữu Nhân | 102220076 | [@FDear12](https://github.com/FDear12) |
| Hồ Thanh Phú | 102220078 | [@threadfine5-cloud](https://github.com/threadfine5-cloud) |
| Nguyễn Tuấn Huy | 102220066 | [@enlivosonyz](https://github.com/enlivosonyz) |

Đồ án tái lập một phần các thí nghiệm của bài báo

> Liwei Jiang et al. *Artificial Hivemind: The Open-Ended Homogeneity of Language Models (and Beyond)*.
> NeurIPS 2025 (Datasets & Benchmarks, Oral). [arXiv:2510.22954](https://arxiv.org/abs/2510.22954) ·
> [Code gốc](https://github.com/liweijiang/artificial-hivemind) ·
> [Dữ liệu INFINITY-CHAT](https://huggingface.co/collections/liweijiang/artificial-hivemind-6826e108da3260c02a1a2ec0)

Toàn bộ code trong repo do nhóm tự viết. Code gốc của tác giả chỉ được đọc để làm đúng cách tính chỉ số (xem
[references/RESEARCH_NOTES.md](references/RESEARCH_NOTES.md)).

**Nhật ký tiến độ theo ngày:** [DEVLOG.md](DEVLOG.md)

---

## 1. Câu hỏi nghiên cứu

| # | Câu hỏi | Thí nghiệm |
|---|---|---|
| RQ1 | Hiện tượng *lặp lại trong cùng một mô hình* (intra-model repetition) có còn ở **mô hình mở nhỏ (0.5–1.7B)** chạy trên GPU 4 GB không? | **E1** (tái lập Fig. 4, 5) |
| RQ2 | Các mô hình **khác họ** có hội tụ về cùng ý tưởng (inter-model homogeneity) không? | **E2** (tái lập Fig. 1, 6, 8) |
| RQ3 | Với tác vụ thực tế của nhà sáng tạo nội dung (**viết tiêu đề YouTube**), LLM có đồng nhất không, và **diversity / persona prompting** có giảm được không? Dùng nhiều mô hình có cho nhiều ý hơn không? | **E3** (mở rộng) |
| RQ4 | Tiêu đề LLM có đồng nhất hơn tiêu đề **người thật** trên YouTube không? | **E4** (chưa làm: cần YouTube Data API key; hướng phát triển) |
| RQ5 | Perplexity của LM nhỏ và reward model nhỏ có khớp với điểm người, nhất là khi chất lượng tương đương hoặc người bất đồng? | **E5** (tái lập một phần Fig. 10) |

## 2. Khác biệt so với bài gốc (thay đổi settings theo tài nguyên)

| | Bài gốc | Dự án này |
|---|---|---|
| Truy vấn | INFINITY-CHAT100 | **giữ nguyên** 100 truy vấn |
| Giải mã | top-p 0.9 / T 1.0 ; min-p 0.1 / T 2.0 | **giữ nguyên** |
| Mô hình | 25 (70+) mô hình, tới 405B, GPU A100/H100 | 11 mô hình: 6 mô hình mở 0.5–1.7B (RTX 3050 Ti 4 GB) + 5 mô hình OpenAI qua API |
| Số mẫu | 50 / truy vấn / mô hình | 30 |
| Độ dài tối đa | 2048 token | 256 token (tiêu đề: 48) |
| Embedding | OpenAI text-embedding-3-small | **giữ nguyên** (dùng để so với bài gốc) + bge-small-en-v1.5, all-MiniLM-L6-v2 |
| Thêm mới | — | hiệu chỉnh theo baseline cặp ngẫu nhiên; tác vụ tiêu đề YouTube; diversity/persona prompting; đường cong "số mô hình → số ý"; app demo |

Mô hình (`src/config.py`): `Qwen2.5-0.5B-Instruct`, `Qwen2.5-1.5B-Instruct`, `Qwen3-1.7B` (có trong Table 6 của bài gốc),
`SmolLM2-1.7B-Instruct`, `OLMo-2-0425-1B-Instruct`, `TinyLlama-1.1B-Chat-v1.0`; OpenAI: `gpt-4o-mini` (có trong
Table 6), `gpt-4.1-mini`, `gpt-5.4-mini`, `gpt-5.4`, `gpt-6.1-terra` (chạy với `reasoning_effort="none"` để dùng được
top-p 0.9 như các mô hình khác). Tổng chi phí API khoảng 8–9 USD.

**Kết quả chính (embedder text-embedding-3-small):** 4 mô hình có trong bài gốc lệch ≤ 1 điểm % so với Table 6
(ví dụ gpt-4o-mini 86% so với 87% truy vấn có độ giống > 0.8). Các mô hình OpenAI mới vẫn ở mức 80–90%.
Với tiêu đề YouTube, gán vai (persona) giảm độ giống trung bình 0.21 và tăng số ý khoảng 3 lần.

## 3. Cấu trúc thư mục

```
ck/
├── README.md               ← file này
├── DEVLOG.md               ← nhật ký cập nhật mỗi ngày
├── requirements.txt
├── .env.example            ← mẫu khai báo API key (file .env thật KHÔNG commit)
├── src/
│   ├── config.py           ← mọi tham số thí nghiệm (mô hình, giải mã, số mẫu, embedder)
│   ├── prepare_prompts.py  ← tải INFINITY-CHAT100 + tạo 90 prompt tiêu đề YouTube
│   ├── generate.py         ← sinh văn bản (HF cục bộ / OpenAI), resume được
│   ├── run_all.py          ← chạy toàn bộ phần sinh + E5 theo thứ tự
│   ├── embed.py            ← sentence embedding (bge-small / MiniLM / OpenAI)
│   ├── metrics.py          ← các công thức (Eq. 1–6)
│   ├── analyze_e1e2.py     ← E1 + E2: heatmap, ma trận, top-N, PCA, ví dụ
│   ├── analyze_e3.py       ← E3 (+E4 nếu có dữ liệu YouTube)
│   ├── youtube_collect.py  ← E4: thu thập tiêu đề YouTube thật (cần YOUTUBE_API_KEY)
│   ├── e5_calibration.py   ← E5: perplexity / reward model vs điểm người
│   ├── make_results_md.py  ← gom số liệu thành results/RESULTS.md
│   ├── openai_probe.py     ← thử API OpenAI, ước tính chi phí
│   └── hivemind.py         ← lõi "Hivemind Detector" cho app
├── youtube/
│   ├── keywords.py         ← rút từ khoá 2–3 từ từ tiêu đề AI
│   ├── trends_fetch.py     ← lấy Google Trends (trình duyệt Edge hiển thị, không vượt CAPTCHA)
│   ├── opportunity.py      ← điểm cơ hội = khác biệt × nhu cầu
│   └── live_generate.py    ← sinh tiêu đề trực tiếp cho chủ đề mới (dùng trong app)
├── app/app.py              ← demo Streamlit "Hivemind Checker"
├── data/
│   ├── raw/                ← dữ liệu tải từ HF (eval, human-absolute)
│   ├── prompts/            ← infinity_chat100.jsonl, creator_prompts.jsonl
│   ├── generations/        ← toàn bộ câu trả lời đã sinh (dataset của nhóm, 11 mô hình)
│   └── youtube/            ← keywords.csv, trends.csv (30 chủ đề E3)
├── results/
│   ├── figures/            ← hình cho báo cáo
│   ├── tables/             ← bảng CSV
│   └── summary_*.json      ← số liệu tổng hợp
├── references/
│   ├── RESEARCH_NOTES.md   ← ghi chú đọc bài báo, repo, dữ liệu
│   └── paper_table6_intra_model.csv ← số liệu gốc Table 6 để so sánh
└── (báo cáo Word và slide nộp riêng, không đưa lên repo)
```

## 4. Cài đặt

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
copy .env.example .env      # rồi điền API_KEY nếu dùng mô hình OpenAI
```

Không cần tài khoản Hugging Face: mọi mô hình và dữ liệu đều công khai, không bị khoá.
Chỉ phần OpenAI (sinh bằng gpt-*, embedder text-embedding-3-small, sinh trực tiếp trong app) cần `API_KEY`.
Phần lấy Google Trends cần thêm `pip install playwright` và trình duyệt Microsoft Edge.

## 5. Dữ liệu (dataset)

| Dữ liệu | Nguồn | Trong repo |
|---|---|---|
| INFINITY-CHAT100 (100 truy vấn mở) | [Hugging Face – liweijiang](https://huggingface.co/collections/liweijiang/artificial-hivemind-6826e108da3260c02a1a2ec0) | `data/raw/infinite-chats-eval.jsonl`, `data/prompts/infinity_chat100.jsonl` |
| Nhãn điểm người (cho E5) | Hugging Face, cùng bộ | `data/raw/infinite-chats-human-absolute.jsonl` |
| 90 prompt tiêu đề YouTube (30 chủ đề × 3 cách hỏi) | nhóm tự tạo (`src/prepare_prompts.py`) | `data/prompts/creator_prompts.jsonl` |
| Câu trả lời đã sinh của 11 mô hình | nhóm tự sinh | `data/generations/` (top-p, min-p, tiêu đề) |
| Từ khoá và Google Trends của 30 chủ đề | nhóm tự rút và thu thập | `data/youtube/keywords.csv`, `data/youtube/trends.csv` |

Toàn bộ dữ liệu cần để chạy lại phân tích và demo đã có sẵn trong repo, không cần tải thêm.
`python -m src.prepare_prompts` tải lại dữ liệu gốc từ Hugging Face nếu muốn làm từ đầu.

## 6. Chạy lại toàn bộ thí nghiệm

```powershell
# 1) Chuẩn bị prompt (tải INFINITY-CHAT100 từ Hugging Face)
python -m src.prepare_prompts

# 2) Sinh văn bản + E5 (≈ 6–8 giờ trên RTX 3050 Ti; ngắt và chạy lại thoải mái, có resume)
python -m src.run_all
#    hoặc từng phần: python -m src.run_all --stage e1 e3 minp e5

# 3) Embedding
python -m src.embed --prompts infinity_chat100 --decoding top_p
python -m src.embed --prompts infinity_chat100 --decoding min_p
python -m src.embed --prompts creator_prompts --decoding top_p

# 4) Phân tích → results/
python -m src.analyze_e1e2
python -m src.analyze_e3
python -m src.make_results_md       # cập nhật results/RESULTS.md
```

Tuỳ chọn:

```powershell
# Sinh bằng mô hình OpenAI (cần API_KEY trong .env)
python -m src.generate --model gpt-4o-mini --prompts infinity_chat100 --n 30
python -m src.generate --model gpt-4o-mini --prompts creator_prompts --n 30 --max-new-tokens 48

# Dùng đúng embedder của bài gốc (cần API_KEY, chi phí < 1 USD)
python -m src.embed --prompts infinity_chat100 --decoding top_p --embedder openai-3-small
python -m src.analyze_e1e2 --embedder openai-3-small

# Phần ứng dụng: từ khoá + Google Trends cho 30 chủ đề
python -m youtube.keywords
python -m youtube.trends_fetch --refresh

# E4 (chưa làm): tiêu đề YouTube thật, cần YOUTUBE_API_KEY trong .env
python -m src.youtube_collect --pages 2
```

## 7. Demo

```powershell
python -m streamlit run app/app.py --server.address localhost --server.headless true
```

Mở http://localhost:8501 trên trình duyệt.

- **Tab 1 – Kiểm tra ý tưởng AI:** chọn chủ đề → xem nhiều mô hình viết gì, heatmap độ giống, bản đồ PCA,
  **điểm Hivemind**, và **Diverse Picker** (mỗi cụm ý một đại diện). Chế độ "Dữ liệu có sẵn" không cần GPU.
- **Tab 2 – Kiểm tra tiêu đề của bạn:** dán tiêu đề tự viết → điểm độc đáo so với "bầy" tiêu đề AI.
- **Tab 3 – Kết quả thí nghiệm:** 4 hình chính (E1, E2, E3, E5) kèm giải thích, sau đó là hình bổ sung và các bảng CSV.
- **Tab 4 – Cơ hội nội dung:** từ khoá trong tiêu đề AI, mức quan tâm trên Google Trends và điểm cơ hội
  (từ khoá ít bị AI lặp lại nhưng vẫn có người tìm).

Chế độ "Dữ liệu có sẵn" dùng dữ liệu của cả 11 mô hình và không gọi API. Chế độ sinh trực tiếp chọn được
mô hình cục bộ (cần GPU) hoặc mô hình OpenAI (cần `API_KEY` trong `.env`, tốn phí).

## 8. Kết quả

Xem [results/RESULTS.md](results/RESULTS.md), file này được cập nhật sau mỗi lần chạy phân tích.

## 9. Đạo đức và giấy phép dữ liệu

- INFINITY-CHAT được tác giả công bố công khai trên Hugging Face. Repo này chỉ lưu bản sao 100 truy vấn eval và 750 nhãn người để chạy lại được.
- Repo không chứa tiêu đề YouTube thật (E4 chưa làm). Nếu thu thập sau này, chỉ chia sẻ `video_id` cùng script, không phân phối lại nội dung thô, theo Điều khoản API của YouTube.
- API key để trong `.env`, file này đã có trong `.gitignore` và không được commit.
