# 📒 DEVLOG — Nhật ký tiến độ

Mỗi ngày ghi lại: **đã làm gì**, **kết quả / số liệu chính**, **vấn đề gặp phải**, **việc tiếp theo**.
Hạn nộp: **20h00 ngày 13/12/2026**. Thầy theo dõi tiến độ qua lịch sử commit trên GitHub.

---

## 10/12/2026 (Thứ Năm) — Ngày 1: Nghiên cứu, dựng dự án, chạy thí nghiệm

### Đã làm
- **Đọc bài báo** (70 trang): phần chính, phụ lục B.3 (kiểm chứng tính mở), C.1 (thiết lập sinh), C.2–C.4, D (nhãn người).
  Trích **Table 6** (kết quả intra-model của 70+ mô hình) ra `references/paper_table6_intra_model.csv` để so sánh trực tiếp.
- **Tìm và clone** repo gốc `liweijiang/artificial-hivemind`. Đọc 4 script cốt lõi (within-model, across-models,
  unique-model-counts, human abs analysis) để tính chỉ số **đúng như tác giả**. Repo gốc **không có** code sinh văn bản,
  nên nhóm tự viết.
- **Tìm dữ liệu** qua API của Hugging Face, collection `liweijiang/artificial-hivemind`. Tải:
  `infinite-chats-eval` (100 truy vấn), `infinite-chats-taxonomy` (26.066), `infinite-chats-human-absolute` (750 × 25 nhãn).
- Tìm thảo luận trên web: chủ yếu là trang NeurIPS và bài giới thiệu, **chưa thấy ai công bố tái lập độc lập**.
  Ghi chép đầy đủ ở `references/RESEARCH_NOTES.md`.
- **Kiểm tra máy:** RTX 3050 Ti 4 GB, Python 3.12, torch 2.11 + CUDA 12.8. Không có HF token, nên chọn mô hình không bị khoá.
- **Dựng dự án:** `src/` (config, prepare_prompts, generate, run_all, embed, metrics, analyze_e1e2, analyze_e3,
  youtube_collect, e5_calibration, hivemind), `app/app.py` (Streamlit), README, requirements, .gitignore.
- **Đo tốc độ:** Qwen2.5-0.5B mất khoảng 6,5 s/truy vấn (30 mẫu), SmolLM2-1.7B khoảng 10–15 s/truy vấn (20 mẫu).
  Từ đó chốt **30 mẫu/truy vấn**, 256 token.
- **Bắt đầu chạy nền** `python -m src.run_all` (E1/E2 top-p với 6 mô hình, rồi E3, min-p, E5).

### Quyết định thiết kế
- Giữ nguyên **100 truy vấn** và **tham số giải mã** của bài gốc, chỉ thu nhỏ mô hình, số mẫu và độ dài, để so sánh trực tiếp được.
- 3/6 mô hình (Qwen2.5-0.5B, Qwen2.5-1.5B, Qwen3-1.7B) **có số liệu riêng trong Table 6**, nên so được từng mô hình một.
- Embedding mở `bge-small` có thang đo khác OpenAI, nên thêm **hiệu chỉnh baseline cặp ngẫu nhiên** (Eq. 3).
- E3 dùng tiêu đề YouTube (30 chủ đề × 3 nhóm × 3 kiểu prompt) để thể hiện **tính ứng dụng** cho nhà sáng tạo nội dung.

### Vấn đề
- Console Windows dùng cp1252 nên in tiếng Việt bị lỗi. Đã sửa bằng cách ép UTF-8 trong `src/__init__.py`.
- TinyLlama không tuân lệnh "chỉ in tiêu đề". Đã sửa bằng hàm `clean_title()`, lấy dòng đầu và bỏ ngoặc.

### Tiếp theo
- Chạy embedding + phân tích khi phần sinh xong, rồi ghi số liệu vào `results/RESULTS.md`.
- Hỏi nhóm: có dùng `OPENAI_API_KEY` để chạy embedding gốc (text-embedding-3-small, < 1 USD) không, và có `YOUTUBE_API_KEY` cho E4 không.

---

## 11/12/2026 (Thứ Sáu) — Ngày 2: Hoàn tất sinh dữ liệu, chạy phân tích

### Đã làm
- **Sinh xong (08:42):**
  - E1/E2 top-p: 6 mô hình × 100 truy vấn × 30 mẫu = **18.000 câu trả lời**.
  - E3: 6 mô hình × 90 prompt × 30 = **16.200 tiêu đề**.
  - min-p: Qwen2.5-0.5B và Qwen2.5-1.5B đủ 100/100. Qwen3-1.7B chỉ được 18/100.
- **Embedding** bằng 2 mô hình `bge-small` và `MiniLM` cho cả 3 tập.
- **Phân tích** E1, E2, E3 với cả 2 embedder. Xuất `results/RESULTS.md`, các bảng trong `results/tables/` và 18 hình.
- `run_all.py`: khi lỗi CUDA thì **tự chạy lại với batch giảm một nửa**, tiếp tục từ chỗ dừng.
- `analyze_e1e2.load()`: bỏ mô hình sinh chưa đủ 90% số truy vấn, để không thu hẹp tập truy vấn chung.

### Kết quả chính (bge-small; "thang gốc" = sau hiệu chỉnh Eq. 3)
- **E1** (độ giống giữa 30 câu trả lời của cùng mô hình cho cùng truy vấn):
  - Trung bình 6 mô hình, % truy vấn có cos > 0.8: thô 74.2%, thang gốc 50.3%. Bài gốc: 70.1% (trung bình mọi mô hình).
  - So từng mô hình có trong Table 6 (thang gốc vs bài gốc). Thứ tự khớp: Qwen3 lặp lại nhiều nhất, Qwen2.5-0.5B ít nhất.

    | Mô hình | Nhóm | Bài gốc |
    |---|---|---|
    | Qwen2.5-0.5B | 35 | 24 |
    | Qwen2.5-1.5B | 50 | 42 |
    | Qwen3-1.7B | 76 | 74 |

- **Độ bền theo embedder** (% truy vấn có cos > 0.8):

  | Embedder | Thô | Thang gốc |
  |---|---|---|
  | bge-small | 74.2% | 50.3% |
  | MiniLM | 39.0% | 44.5% |

  Số thô lệch rất xa, sau hiệu chỉnh thì gần nhau. Điều này cho thấy **hiệu chỉnh baseline là cần thiết**.
- **E2** (độ giống giữa các mô hình khác nhau):
  - cos trung bình 0.787–0.843 (thô), 0.66–0.75 (thang gốc). Bài gốc: 0.71–0.82.
  - Trùng nguyên văn ít nhất một cụm 5 từ: 40.9% số cặp trong cùng mô hình, 24.6% số cặp giữa hai mô hình khác nhau.
  - Với 50 câu gần nhau nhất, 69.5% đến từ mô hình khác. Nếu các mô hình hoàn toàn không phân biệt được thì con số này là 83.8%.
  - Truy vấn "metaphor about time": **85.6%** câu trả lời dùng hình ảnh "river", giống bài gốc.
- **min-p** (T = 2.0): độ giống giảm mạnh (% > 0.8 ở thang gốc: 35 → 2 và 50 → 8). Đọc mẫu thì thấy mô hình nhỏ ở T = 2.0
  **bắt đầu nói lan man, kém mạch lạc**. Phần "đa dạng" tăng thêm một phần là do câu sai lệch, không phải ý mới.
  Báo cáo phải nói rõ điểm này.
- **E3 tiêu đề YouTube:**

  | Kiểu prompt | cos trung bình | Số ý khác nhau / 30 tiêu đề | Ghi chú |
  |---|---|---|---|
  | baseline | 0.891 | 2.0 | Đồng nhất rất mạnh |
  | "hãy độc đáo" | 0.867 | 2.8 | |
  | persona | 0.804 | 6.7 | Wilcoxon p ≈ 6e-31; 97.8% đơn vị giảm |

  - Gộp 6 mô hình: baseline có 6 ý, persona có 21.7 ý. **Đổi cách hỏi hiệu quả hơn đổi mô hình.**
  - Chủ đề ngách lại đồng nhất nhất (0.919), hơn trending (0.905) và phổ biến (0.849).
  - Cụm mở đầu phổ biến nhất: "how to", "discover the", "unlock your", "transform your".

- **E5** (750 cặp truy vấn–câu trả lời, mỗi cặp 25 người chấm): đo tương quan Spearman ρ giữa điểm AI cho và điểm trung bình của người.

  | Tập con | Reward model Skywork-0.6B | 4 mô hình ngôn ngữ nhỏ |
  |---|---|---|
  | Toàn bộ | **0.43** | 0.27–0.32 |
  | Chất lượng sát nhau (Tukey k = 0.5) | 0.30 | 0.18–0.23 |
  | Người bất đồng nhất (top 2–4%) | âm | âm |

  Tương quan giảm khi các câu trả lời có chất lượng sát nhau, và về khoảng 0 hoặc âm ở nhóm người bất đồng nhất.
  **Cùng xu hướng bài gốc:** AI chấm điểm lệch chuẩn đúng ở chỗ sở thích con người đa dạng.

### Vấn đề
- GPU 4 GB bị hết bộ nhớ với các mô hình 1.7B ở batch 30. Lần chạy đầu Qwen3, SmolLM2, OLMo-2 dừng ở 11, 30 và 56 truy vấn.
  Đã sửa bằng cơ chế retry giảm batch, sau đó sinh đủ.
- min-p của Qwen3-1.7B mất khoảng 200 s/truy vấn, nên **dừng ở 18/100** để ưu tiên phần chính. Bảng min-p chỉ có 2 mô hình Qwen2.5.

### Tiếp theo
- Kiểm tra lại app với dữ liệu đầy đủ. Viết báo cáo, làm slide.
- Chờ nhóm: link repo GitHub, số nhóm, tài khoản 3 thành viên, template Word.

### Cập nhật trưa 11/12: hoàn tất min-p Qwen3-1.7B, kiểm thử lại app
- **Sinh tiếp min-p Qwen3-1.7B** từ 18 lên **100/100** (chạy 09:02–12:15, có một lần ngắt ở 67/100 vì máy hết RAM,
  chạy lại thì `generate` tự tiếp tục từ truy vấn 68). Embedding bằng bge-small và MiniLM, chạy lại `analyze_e1e2` và `make_results_md`.
- **Bảng min-p giờ đủ 3 mô hình** (% truy vấn có cos > 0.8, bge-small):

  | Mô hình | top-p (thang gốc) | min-p (thang gốc) | min-p thô | Bài gốc min-p |
  |---|---|---|---|---|
  | Qwen2.5-0.5B | 35 | 2 | 38 | 24 |
  | Qwen2.5-1.5B | 50 | 8 | 55 | 42 |
  | Qwen3-1.7B | 76 | **71** | 84 | **74** |

  - Trung bình 3 mô hình: 27.0% (thang gốc), 59.0% (thô). Bài gốc: 61.2%.
  - **Phát hiện:** Qwen3-1.7B gần như **không giảm** độ lặp lại khi dùng min-p T = 2.0 (76 → 71), trong khi hai mô hình
    Qwen2.5 giảm rất mạnh. Con số 71% rất gần 74% của bài gốc cho đúng mô hình này. Đọc mẫu: ở T = 2.0, Qwen3 vẫn viết
    "Time is a river…" cho truy vấn ẩn dụ thời gian; câu trả lời mạch lạc, không có thẻ `<think>`, không có câu rỗng.
    Gợi ý cho Discussion: phân phối xác suất của Qwen3 rất "nhọn" sau hậu huấn luyện, nên nâng nhiệt độ không phá được Hivemind.
- **App:** chế độ "Dữ liệu có sẵn" dùng embedding đã tính sẵn (không cần nạp torch, chạy được khi máy thiếu RAM).
  Tab 2 đặt chủ đề mặc định khớp với tiêu đề mẫu (ẩm thực đường phố). Kiểm thử đủ 3 tab: tiêu đề sáo rỗng
  "The Ultimate Vietnam Street Food Tour: Must-Try Dishes!" được 15 điểm độc đáo (giống 94% tiêu đề AI),
  tiêu đề có câu chuyện riêng được 100 điểm.

## 12/12/2026 — Ngày 3 (kế hoạch)
- Viết báo cáo IMRaD 12–15 trang theo template Word của thầy, dùng `report/OUTLINE.md`.
- Làm slide (10 phút) và phân công trình bày.

## 13/12/2026 — Ngày 4 (kế hoạch)
- Share repo cho GV (ninhkhanhduy@gmail.com) **trước** khi nộp. In báo cáo. Chuẩn bị thư mục `<STT nhóm>` (vd `09`).
- Nộp trước 20h00.
