"""바둑판 기록의 출발을 다른 모델로 그대로 다시 돌려 원래 결과와 짝지어 비교 (12-01 -- 가중치 직접 수정 평가용).

    python rerun_cells.py --model <고친 zip> [--src 18,19,20,21,22,23] [--pick robust|near|all] [--max 400] [--rerun-base] [--out 결과.json]

기본 기록 #18 ~ #23 = s68_it19300 의 극좌표 + 속도 바둑판 (검증 상대 6, 상대마다 3,960 판).  고른 칸의 출발 (npz 첫 상태 · 같은 상대) 을 `--model` 로 GPU 에서 돌린다.
  robust  2 단계에서 "반복해도 지는" 배치 (원판 + 흔든 3 번 중 2/3 넘게 패) 의 칸 전부 -- 고쳐야 할 약점
  near    1 단계 중 2.2 km 안 방어 · 측면 위협 · 기타 중립 출발
  all     1 단계 전부
원래 결과는 기록의 것 (같은 GPU 시뮬 · 같은 출발).  `--rerun-base` 면 바탕 모델도 같이 다시 돌려 짝지음 (묶음 크기 차 잡음까지 맞춤).
GPU 는 학습과 같이 쓴다 -- `AIRCOMBAT_GRID_CHUNK` (기본 300) 판씩.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDENT = HERE.parent
sys.path.insert(0, str(STUDENT / "viewer"))
sys.path.insert(0, str(STUDENT))
sys.path.insert(0, str(HERE))
os.chdir(STUDENT)
os.environ.setdefault("AIRCOMBAT_GRID_CHUNK", "300")
import numpy as np  # noqa: E402

import sim_worker as W  # noqa: E402
import board_weakness as BW  # noqa: E402

LAB = Path("C:/aircombat-ab/hunt/sim_lab")
BASE = "C:/aircombat-ab/hunt/s68/snaps/s68_it19300.zip"


def pick_cells(m: dict, mode: str) -> list:
    cells = m["cells"]
    if mode == "all":
        return [c for c in cells if c.get("stage", 1) == 1]
    if mode == "near":
        out = []
        for c in cells:
            if c.get("stage", 1) != 1:
                continue
            s, band, r = BW.situation(c["red"], c["blue"])
            if r < 2200 and s in ("방어 출발", "측면 위협", "기타 중립"):
                out.append(c)
        return out
    grp = defaultdict(list)
    for c in cells:
        grp[(c["geo"], c["band"])].append(c)
    out = []
    for v in grp.values():
        if len(v) > 1 and sum(c["result"]["red"] == "loss" for c in v) >= 2 * len(v) / 3:
            out += v
    return out


def run(model: str, foe: str, S0: list) -> list:
    res = []
    for a in range(0, len(S0), W.GRID_CHUNK):
        B = W._gpu_batch(model, foe, S0[a:a + W.GRID_CHUNK], [[1.0, 1.0]] * len(S0[a:a + W.GRID_CHUNK]), 120.0, 0, record_obs=False)
        for i in range(len(S0[a:a + W.GRID_CHUNK])):
            res.append(W._game(B, i, "red")[4]["red"])
    return res


def wdl(lst):
    c = Counter(lst)
    n = max(1, len(lst))
    return f"승 {c['win']} ({c['win'] / n:.0%}) · 무 {c['draw']} ({c['draw'] / n:.0%}) · 패 {c['loss']} ({c['loss'] / n:.0%})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--src", default="18,19,20,21,22,23")
    ap.add_argument("--pick", default="robust", choices=("robust", "near", "all"))
    ap.add_argument("--max", type=int, default=400, help="기록마다 최대 칸 (고르게 솎음)")
    ap.add_argument("--rerun-base", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    report = dict(model=a.model, pick=a.pick, per_src=[])
    tot_b, tot_n = [], []
    for no in [int(x) for x in a.src.split(",") if x]:
        m = json.loads((LAB / f"{no:04d}.json").read_text(encoding="utf-8"))["meta"]
        z = np.load(LAB / f"{no:04d}.npz")
        cells = pick_cells(m, a.pick)
        if len(cells) > a.max:
            idx = np.linspace(0, len(cells) - 1, a.max).round().astype(int)
            cells = [cells[i] for i in sorted(set(idx.tolist()))]
        S0 = [z["S"][int(z["off"][c["k"]])].tolist() for c in cells]
        foe = m["blue"]["spec"]
        new = run(a.model, foe, S0)
        base = run(BASE, foe, S0) if a.rerun_base else [c["result"]["red"] for c in cells]
        flips = Counter(f"{b}->{n_}" for b, n_ in zip(base, new) if b != n_)
        tot_b += base
        tot_n += new
        row = dict(src=no, opp=m["blue"].get("label"), n=len(cells), base=dict(Counter(base)), new=dict(Counter(new)), flips=dict(flips))
        report["per_src"].append(row)
        print(f"#{no} {m['blue'].get('label')}: {len(cells)} 판 | 바탕 {wdl(base)} | 고친 것 {wdl(new)} | 바뀜 {dict(flips)}", flush=True)
    sc = {"win": 1.0, "draw": 0.5, "loss": 0.0}
    d = np.mean([sc[n_] - sc[b] for b, n_ in zip(tot_b, tot_n)]) if tot_b else 0.0
    report.update(total_base=dict(Counter(tot_b)), total_new=dict(Counter(tot_n)), score_delta=round(float(d), 4))
    print(f"합 {len(tot_b)} 판 | 바탕 {wdl(tot_b)} | 고친 것 {wdl(tot_n)} | 점수 차 (승 1 · 무 0.5 · 패 0) {d:+.3f}")
    if a.out:
        Path(a.out).write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
