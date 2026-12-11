import os
import sys

# Windows console mặc định cp1252 -> in tiếng Việt bị lỗi. Ép UTF-8.
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")
    except Exception:
        pass
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
