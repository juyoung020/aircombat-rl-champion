"""극좌표 바둑판 + 속도 띠를 상대 여럿에 -- 뷰어 일꾼 없이 프로세스 하나 (병렬로 여러 개 띄운다, 12-01 사용자 "GPU 로 병렬로 돌려 데이터 추출").

    python polar_batch.py --red <우리 zip> --foes a.zip,b.zip [--speed-q train_speed_q.npy] [--out C:/aircombat-ab/hunt/sim_lab]

상대마다 기록 하나 (`sim_worker.run_polar`) 를 `--out` 에 쓰고 뷰어 목록 (`index.jsonl`) 에 한 줄 붙인다.  번호는 `_save_grid` 가 배타적으로 예약한다.
GPU 메모리가 빠듯하면 `AIRCOMBAT_GRID_CHUNK` (기본 600) 를 줄여 띄운다.
`--speed-q` = 우리 모델이 학습 때 낸 속도 분위 값 (0 ~ 100 %, 0.5 % 간격 201 개, `np.save`) -- 속도를 그 분포 안에서 뽑는다.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
STUDENT = HERE.parent
sys.path.insert(0, str(STUDENT / "viewer"))
sys.path.insert(0, str(STUDENT))
os.chdir(STUDENT)
import sim_worker as W  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--red", required=True)
    ap.add_argument("--foes", required=True, help="쉼표로 zip 경로들")
    ap.add_argument("--speed-q", default=None)
    ap.add_argument("--out", default="C:/aircombat-ab/hunt/sim_lab")
    ap.add_argument("--name", default="속도 띠 극좌표")
    ap.add_argument("--confirm", type=int, default=120)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    sq = np.load(a.speed_q).tolist() if a.speed_q else None
    red = dict(spec=a.red, label=Path(a.red).stem, x=0, y=0, hdg=0, kt=450, health=1)
    out = Path(a.out)
    for spec in [x for x in a.foes.split(",") if x]:
        t0 = time.time()
        blue = dict(spec=spec, label=Path(spec).stem, x=0, y=0, hdg=0, kt=450, health=1)
        req = dict(kind="grid", layout="polar", engine="gpu", red=red, blue=blue, bstep=30, hstep=45, confirm=a.confirm, confirm_reps=3,
                   speed_q=sq, t_max=120.0, seed=a.seed, name=f"{a.name} vs {blue['label']}", out_dir=str(out))
        m = W.run(req, lambda o: print(f"[{blue['label']}] {o.get('text', o.get('type'))}", flush=True))["meta"]
        line = {k: v for k, v in m.items() if k != "cells"}
        with open(out / "index.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(line, ensure_ascii=False) + "\n")
        print(f"[{blue['label']}] 기록 #{m['no']} {m['summary']['n']} 판 -- {m['summary'].get('polar')} ({time.time() - t0:.0f} 초)", flush=True)


if __name__ == "__main__":
    main()
