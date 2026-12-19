"""Cho phép chạy trực tiếp các lệnh python scripts/... từ thư mục dự án."""

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
