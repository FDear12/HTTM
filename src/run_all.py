"""Chạy toàn bộ phần sinh văn bản theo thứ tự ưu tiên (resume được).

  python -m src.run_all            # toàn bộ
  python -m src.run_all --stage e1  # chỉ một giai đoạn

Log ghi ra logs/run_all.log. Có thể ngắt và chạy lại bất cứ lúc nào.
"""
import argparse
import subprocess
import sys
import time

from src.config import LOCAL_MODELS, ROOT

# batch lớn cho mô hình nhỏ; mô hình 1.7B sẽ tự giảm khi thiếu VRAM
BATCH = {"qwen2.5-0.5b": 90, "olmo2-1b": 60, "tinyllama-1.1b": 60}
MIN_P_MODELS = ["qwen2.5-0.5b", "qwen2.5-1.5b", "qwen3-1.7b"]

STAGES = {
    # E1 + E2: 100 truy vấn INFINITY-CHAT100, top-p, 30 mẫu, 6 mô hình
    "e1": [["--model", m, "--prompts", "infinity_chat100", "--decoding", "top_p",
            "--batch-size", str(BATCH.get(m, 30))] for m in LOCAL_MODELS],
    # E3: 90 prompt tiêu đề YouTube (30 chủ đề x 3 điều kiện), tiêu đề ngắn -> 48 token
    "e3": [["--model", m, "--prompts", "creator_prompts", "--decoding", "top_p",
            "--max-new-tokens", "48", "--batch-size", "90"] for m in LOCAL_MODELS],
    # E1-minp: min-p (T=2.0) cho 3 mô hình có trong bài gốc
    "minp": [["--model", m, "--prompts", "infinity_chat100", "--decoding", "min_p",
              "--batch-size", str(BATCH.get(m, 30))] for m in MIN_P_MODELS],
}
# E5 không phải lệnh generate -> chạy riêng: python -m src.e5_calibration
EXTRA = {"e5": [sys.executable, "-m", "src.e5_calibration"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=list(STAGES) + list(EXTRA), nargs="*", default=list(STAGES) + list(EXTRA))
    args = ap.parse_args()
    log = ROOT / "logs" / "run_all.log"
    log.parent.mkdir(exist_ok=True)
    with open(log, "a", encoding="utf-8") as lf:
        for st in args.stage:
            cmds = [[sys.executable, "-m", "src.generate"] + c for c in STAGES[st]] if st in STAGES else [EXTRA[st]]
            for full in cmds:
                cmd = full[3:] if st in STAGES else full[1:]
                lf.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} [{st}] {' '.join(cmd)}\n")
                lf.flush()
                # Lỗi CUDA OOM/CUBLAS làm hỏng context GPU -> chạy lại tiến trình mới
                # với batch giảm một nửa; generate tự resume các pid đã xong.
                for attempt in range(5):
                    r = subprocess.run(full, cwd=ROOT, stdout=lf, stderr=subprocess.STDOUT)
                    lf.write(f"=== exit {r.returncode}\n")
                    lf.flush()
                    if r.returncode == 0 or st not in STAGES or "--batch-size" not in full:
                        break
                    i = full.index("--batch-size") + 1
                    full[i] = str(max(1, int(full[i]) // 2))
                    lf.write(f"=== retry {attempt + 1} with --batch-size {full[i]}\n")
                    lf.flush()


if __name__ == "__main__":
    main()
