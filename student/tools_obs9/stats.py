"""판 9 칸의 실측 범위와 겹침 (CPU).

    python student/tools_obs9/stats.py [--thr 0.95]

칸마다 평균 · 표준편차 · 1 / 50 / 99 분위수 · 눈금 끝 (|값| >= 0.999) 에 붙은 비율, 그리고 |상관| 이 `--thr` 를 넘는
칸 쌍을 낸다.  상수 칸 (표준편차 0) 이나 0.99 넘게 겹치는 쌍이 있으면 실패로 끝난다.

`cmd_bank` ~ `cmd_heading_err` 는 예외다: 교수님 9 칸 격자 (+-30 도) 로 모은 자료에서는 기수 목표 오차가 늘 4 도를
넘어 뱅크 목표가 끝에 붙는다 (둘이 같은 부호만 남는다).  잘게 자른 격자에서 0 ~ 4 도 명령을 가르려고 둔 칸이다.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import distill as D  # noqa: E402


#: 9 칸 격자 자료에서 겹치는 것이 설계인 쌍 (머리말)
EXPECTED = {frozenset(("cmd_bank", "cmd_heading_err"))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default=D.DEF_NPZ)
    ap.add_argument("--thr", type=float, default=0.95)
    ap.add_argument("--exp", default="v9")
    args = ap.parse_args()
    sys.path.insert(0, D.ROOT)
    sys.path.insert(0, D.STUDENT)
    import my_observation_v9 as V9

    d = D.load(args.npz)
    X, names = D.columns(args.exp, d, V9)
    X = X.astype(np.float64)
    grp = {n: g for g, ns in V9.GROUPS for n in ns}
    print(f"{len(X)} 스텝, {X.shape[1]} 칸")
    print(f"{'#':>3s} {'칸':20s} {'묶음':10s} {'평균':>7s} {'표준편차':>7s} {'1 %':>7s} {'50 %':>7s} {'99 %':>7s} {'끝 %':>6s}")
    bad = []
    for i, n in enumerate(names):
        x = X[:, i]
        q = np.percentile(x, (1, 50, 99))
        sat = (np.abs(x) >= 0.999).mean() * 100
        print(f"{i:3d} {n:20s} {grp.get(n, '후보'):10s} {x.mean():7.3f} {x.std():7.3f} {q[0]:7.3f} {q[1]:7.3f} {q[2]:7.3f} {sat:6.1f}")
        if x.std() < 1e-4:
            bad.append(f"상수 칸 {n}")
    C = np.corrcoef(X.T)
    pairs = [(abs(C[i, j]), names[i], names[j]) for i in range(len(names)) for j in range(i + 1, len(names))
             if abs(C[i, j]) > args.thr]
    print(f"\n|상관| > {args.thr} 인 쌍 {len(pairs)} 개")
    for c, a, b in sorted(pairs, reverse=True):
        print(f"  {c:.3f}  {a}  ~  {b}")
        if c > 0.99 and frozenset((a, b)) not in EXPECTED:
            bad.append(f"겹침 {a} ~ {b} ({c:.3f})")
    print("\n" + ("문제 없음" if not bad else "문제: " + "; ".join(bad)))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
