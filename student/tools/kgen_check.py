"""`gpu/kgen` 생성 커널 대조 (`kgen.selftest` -- `train_gpu --selftest` 의 "생성 커널" 칸과 같은 것, 크기만 고른다).

    cd student && PYTHONUTF8=1 python tools/kgen_check.py --n 2048 --steps 300
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gpu"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import gpu_cap  # noqa: E402

gpu_cap.cap()

import gpu.train_gpu  # noqa: E402,F401  -- 학습 기본 환경 변수 (보상 플러그인 v10 · 행동 격자 q27)
from gpu import kgen as KG  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=1024)
ap.add_argument("--steps", type=int, default=300)
a = ap.parse_args()
sys.exit(KG.selftest(a.n, a.steps))
