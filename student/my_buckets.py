"""패 · 무 판 유형 분류 (11-30 계획 T0-3) -- 교수님 CPU 환경에서 판을 돌려 스텝 기록으로 나눈다.

    python my_buckets.py <A> <상대 ...> [--games 32] [--procs 16] [--json 출력.json]

A · 상대는 `my_h2h.py` 와 같은 표기 (가중치 zip, `team:<제출 폴더>`, 봇 이름).  시드마다 좌석을 바꿔 두 번, 결정론.

판정은 교수님 대회 규칙 (`templates/project_wvr/arena.py`) 으로 다시 한다: 시간초과는 체력 차가 0.02 를 넘어야 승패,
아니면 무승부 (`my_env_config` 는 1 틱 차도 승패로 센다).

유형 (원안 개선안 D):
  패  첫교차열세   첫 교차 (거리가 줄다가 늘기 시작한 첫 순간) 4 초 뒤 체력이 2 틱 (0.033) 이상 뒤짐
      고도실격     끝에 내 고도가 20,000 +- 1,000 ft 밖
      그밖패       위 둘이 아닌 패 (교차 뒤 역전패 등 -- 시간초과 판정패인지 격추인지 같이 센다)
  무  상대도주     시간초과 무, 끝 20 초의 70 % 이상에서 상대가 나를 등지고 (기수각 > 110 도) 2 km 밖에서 벌어지며 곧게 (방위 변화 < 6 도/초)
      선회교착     시간초과 무, 끝 30 초의 70 % 이상에서 4 km 안 · 두 기체 다 6 도/초 넘게 선회
      동시격추     동시 격추 (둘 다 0 이거나 살아남은 쪽 0.02 이하) · 둘 다 고도 실격
      무피해       시간초과 무, 120 초 동안 둘 다 한 발도 못 맞힘 (11-30 제출본 무승부의 71 % -- 원안에 없던 유형)
      그밖무       위가 아닌 무
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

DT = 0.05
TICK = 0.33 * DT
TOL = 0.02
FT = 3.28084
BUCKETS = ("첫교차열세", "고도실격", "그밖패", "상대도주", "선회교착", "동시격추", "무피해", "그밖무")


def _own_view(tr: np.ndarray, a_red: bool) -> np.ndarray:
    """빨강 원시 관측 -> A 쪽에서 본 39 칸 (A 가 파랑이면 own / opp 묶음과 짝 칸을 맞바꾼다)."""
    if a_red:
        return tr
    v = tr.copy()
    v[:, 0:15], v[:, 15:30] = tr[:, 15:30], tr[:, 0:15]
    for i in (30, 32, 34, 36):
        v[:, i], v[:, i + 1] = tr[:, i + 1], tr[:, i]
    return v


def classify(tr: np.ndarray, a_red: bool, outcome: str, t_end: float) -> dict:
    v = _own_view(tr, a_red)
    hp_me, hp_op = float(v[-1, 30]), float(v[-1, 31])
    timeout = t_end >= 119.9 and outcome in ("kill", "died", "timeout")
    # 교수님 대회 규칙으로 다시 판정
    if timeout:
        lead = hp_me - hp_op
        res = "W" if lead > TOL else "L" if lead < -TOL else "D"
    else:
        res = {"kill": "W", "died": "L"}.get(outcome, "D")
    dx, dy = v[:, 15] - v[:, 0], v[:, 16] - v[:, 1]               # 나 -> 상대 (동, 북)
    rng = np.hypot(dx, dy)
    rr = np.gradient(rng) / DT
    psi_me, psi_op = np.unwrap(v[:, 11]), np.unwrap(v[:, 26])
    turn_me, turn_op = np.degrees(np.gradient(psi_me) / DT), np.degrees(np.gradient(psi_op) / DT)
    brg_op_to_me = np.arctan2(-dx, -dy)
    ata_op = np.degrees(np.abs(np.angle(np.exp(1j * (brg_op_to_me - v[:, 26])))))
    closing = np.where(rr < 0)[0]
    t_cross = None
    if len(closing):
        after = np.where((rr > 0) & (np.arange(len(rr)) > closing[0]))[0]
        if len(after):
            t_cross = int(after[0])
    k4 = None if t_cross is None else min(len(v) - 1, t_cross + int(4.0 / DT))
    lead4 = None if k4 is None else (float(v[k4, 30]) - float(v[k4, 31])) / TICK
    alt_out = abs(float(v[-1, 2]) * FT - 20000.0) > 1000.0
    bucket = None
    if res == "L":
        if alt_out:
            bucket = "고도실격"
        elif lead4 is not None and lead4 <= -2.0:
            bucket = "첫교차열세"
        else:
            bucket = "그밖패"
    elif res == "D":
        n20, n30 = int(20.0 / DT), int(30.0 / DT)
        flee = (ata_op[-n20:] > 110.0) & (rng[-n20:] > 2000.0) & (rr[-n20:] > 0) & (np.abs(turn_op[-n20:]) < 6.0)
        stall = (rng[-n30:] < 4000.0) & (np.abs(turn_me[-n30:]) > 6.0) & (np.abs(turn_op[-n30:]) > 6.0)
        if not timeout:
            bucket = "동시격추"
        elif flee.mean() >= 0.7 and hp_me >= hp_op - TOL:
            bucket = "상대도주"
        elif stall.mean() >= 0.7:
            bucket = "선회교착"
        elif hp_me >= 0.999 and hp_op >= 0.999:
            bucket = "무피해"
        else:
            bucket = "그밖무"
    return dict(res=res, bucket=bucket, outcome=outcome, t=round(t_end, 2), hp_me=round(hp_me, 4), hp_op=round(hp_op, 4),
                lead4_ticks=None if lead4 is None else round(lead4, 1), t_cross=None if t_cross is None else round(t_cross * DT, 2),
                timeout=bool(timeout))


def _job(job):
    import my_h2h
    out, t, a_red, tr, a_is_red = my_h2h._play(job[:5] + (True,))
    g = classify(tr, a_is_red, out, t)
    g.update(seed=job[0], a_red=bool(a_red))
    return g


def run(a: str, opps, games: int, procs: int, seed0: int = 50_000, save=None):
    """상대 하나가 끝날 때마다 `save` (json) 에 쓰고, 이미 있는 상대는 건너뛴다 (중간에 멈춰도 이어서 돈다)."""
    per = {}
    if save and Path(save).is_file():
        per = json.loads(Path(save).read_text(encoding="utf-8"))
    with mp.get_context("spawn").Pool(procs) as pool:
        for o in opps:
            if o in per and len(per[o]) == 2 * games:
                continue
            jobs = [(seed0 + i, a, o, a_red, True) for i in range(games) for a_red in (True, False)]
            per[o] = pool.map(_job, jobs, chunksize=1)
            if save:
                Path(save).write_text(json.dumps(per, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"  {Path(o).stem}: {Counter(r['res'] for r in per[o])}", flush=True)
    return {o: per[o] for o in opps}


def report(per) -> str:
    lines = [f"{'상대':28s} {'판':>4s} {'승':>6s} {'패':>6s} {'무':>6s}  " + "  ".join(f"{b:>6s}" for b in BUCKETS)]
    tot = Counter()
    n_all = 0
    for o, rs in per.items():
        c = Counter(r["res"] for r in rs)
        b = Counter(r["bucket"] for r in rs if r["bucket"])
        tot.update(b)
        tot.update({"_" + k: v for k, v in c.items()})
        n = len(rs)
        n_all += n
        lines.append(f"{Path(o).stem[:28]:28s} {n:4d} {c['W'] / n:6.1%} {c['L'] / n:6.1%} {c['D'] / n:6.1%}  "
                     + "  ".join(f"{b[k]:6d}" for k in BUCKETS))
    lines.append(f"{'합':28s} {n_all:4d} {tot['_W'] / n_all:6.1%} {tot['_L'] / n_all:6.1%} {tot['_D'] / n_all:6.1%}  "
                 + "  ".join(f"{tot[k]:6d}" for k in BUCKETS))
    nb = sum(tot[k] for k in BUCKETS)
    if nb:
        lines.append("패 · 무 중 비중: " + "  ".join(f"{k} {tot[k] / nb:.0%}" for k in BUCKETS))
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("a")
    ap.add_argument("opps", nargs="+")
    ap.add_argument("--games", type=int, default=32, help="시드 수 (판 수는 두 배)")
    ap.add_argument("--procs", type=int, default=16, help="작업 프로세스 하나가 torch + CUDA 라이브러리로 커밋 약 2.4 GB")
    ap.add_argument("--seed0", type=int, default=50_000)
    ap.add_argument("--json", default=None)
    args = ap.parse_args(argv)
    per = run(args.a, args.opps, args.games, args.procs, args.seed0, save=args.json)
    print(f"A = {args.a}  (교수님 대회 규칙으로 재판정, 결정론)")
    print(report(per))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
