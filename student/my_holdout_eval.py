"""성역 홀드아웃 판정 (11-30 계획 T2-2) -- 학습에 넣지 않은 상대 (`my_holdout_bots.HOLDOUT_V1`) 로만 잰다.

    python my_holdout_eval.py <A> [--games 32] [--procs 16] [--json 출력.json]

A 는 `my_h2h` 표기 (가중치 zip 또는 `team:<제출 폴더>`).  교수님 CPU 환경, 결정론, 시드마다 좌석 교대, 시간초과는 대회 규칙
(체력 차 0.02) 으로 재판정 (`my_buckets`).  내는 것:

    홀드아웃 승 / 패 / 무        상대 전부를 합친 비율
    Worst-5                      상대별 승률이 가장 낮은 5 개의 평균 승률 (약점 방어력)
    Elo 차 평균                  상대별 점수율 s (승 1 · 무 0.5) 를 400 log10(s / (1 - s)) 로 바꿔 평균 (+-800 에서 자름)
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def summarize(per: dict) -> dict:
    rows = {}
    for o, rs in per.items():
        c = Counter(r["res"] for r in rs)
        n = len(rs)
        s = (c["W"] + 0.5 * c["D"]) / n
        s = min(max(s, 1e-3), 1 - 1e-3)
        rows[o] = dict(n=n, w=c["W"] / n, l=c["L"] / n, d=c["D"] / n,
                       elo=max(-800.0, min(800.0, 400.0 * math.log10(s / (1.0 - s)))))
    n_all = sum(r["n"] for r in rows.values())
    tot = {k: sum(r[k] * r["n"] for r in rows.values()) / n_all for k in ("w", "l", "d")}
    worst = sorted(rows.values(), key=lambda r: r["w"])[:5]
    return dict(rows=rows, total=tot, worst5=sum(r["w"] for r in worst) / max(1, len(worst)),
                elo=sum(r["elo"] for r in rows.values()) / len(rows))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("a")
    ap.add_argument("--games", type=int, default=32, help="시드 수 (판 수는 두 배)")
    ap.add_argument("--procs", type=int, default=16)
    ap.add_argument("--json", default=None)
    args = ap.parse_args(argv)
    import my_buckets
    import my_weird_bots  # noqa: F401  -- hb_* 를 BY_NAME 에
    from my_holdout_bots import HOLDOUT_V1
    per = my_buckets.run(args.a, list(HOLDOUT_V1), args.games, args.procs, save=args.json)
    S = summarize(per)
    print(f"A = {args.a}  -- 성역 홀드아웃 v1 ({len(HOLDOUT_V1)} 상대, 상대마다 {2 * args.games} 판, 대회 규칙)")
    print(f"{'상대':24s} {'승':>6s} {'패':>6s} {'무':>6s} {'Elo 차':>7s}")
    for o, r in S["rows"].items():
        print(f"{Path(o).stem[:24]:24s} {r['w']:6.1%} {r['l']:6.1%} {r['d']:6.1%} {r['elo']:+7.0f}")
    t = S["total"]
    print(f"합: 승 {t['w']:.1%}  패 {t['l']:.1%}  무 {t['d']:.1%}   Worst-5 승 {S['worst5']:.1%}   Elo 차 평균 {S['elo']:+.0f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
