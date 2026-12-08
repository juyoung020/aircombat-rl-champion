"""상대 묶음 평가 -- "모두를 이기는가" 를 잰다.

    python my_gauntlet.py <내 정책> [<내 정책> ...] [--games 50] [--procs 8] [--opp 이름=스펙 ...]

정책 스펙은 `my_h2h` 와 같다: 가중치 zip, 스크립트 봇 이름, `team:<폴더>` (교수님 형식),
`hyb:<체력 차>,<거리 m>,<zip>` (정책 + 앞서면 도망).  상대마다 `my_h2h` 를 결정론으로 (좌석 바꿔 2 x games 판)
돌려 결판 승률 · 전체 승 · 패 · 무를 표로 찍고, 맨 아래에 **가장 약한 상대 승률**(최악)과 평균을 낸다.
조건은 학습과 같다 (`my_env_config.TRAIN_SPAWN` · `TRAIN_T_MAX`, 고도 띠 실격, 시간초과 체력 판정).

판정 기준 (2026-11-17): 학습이 잘 되었나는 승패로만 보고, "모두를 이기는 정책" 이 목표라 평균보다 **최악**을 먼저 본다.
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import my_h2h  # noqa: E402

TEAMS = HERE.parent / "templates" / "project_wvr" / "players"

#: 기본 상대 묶음.  없는 파일은 건너뛴다.
DEFAULT_OPP = {
    "교수님 연습 1": f"team:{(TEAMS / 'policy_01_share').as_posix()}",
    "교수님 연습 2": f"team:{(TEAMS / 'policy_02_share').as_posix()}",
    "ace": "ace", "pursuit": "pursuit", "lead": "lead", "circler": "circler", "evader": "evader",
    "v2 출발점": (HERE / "runs" / "v2obs" / "last.zip").as_posix(),
}


def _jobs(me: str, opp: str, games: int, seed0: int):
    return [(seed0 + i, me, opp, a_red, True) for i in range(games) for a_red in (True, False)]


def _row(pool, me: str, opp: str, games: int, seed0: int):
    return _stats(pool.map(my_h2h._play, _jobs(me, opp, games, seed0), chunksize=1))


def _stats(rows):
    c = Counter(o for o, _, _ in rows)
    n = len(rows)
    dec = c["kill"] + c["died"]
    return dict(n=n, win=c["kill"] / n, loss=c["died"] / n, draw=(c["mutual"] + c["timeout"]) / n,
                dec=(c["kill"] / dec if dec else float("nan")), k=c["kill"], d=c["died"])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("me", nargs="+", help="평가할 정책 스펙 (여럿이면 차례로)")
    ap.add_argument("--games", type=int, default=50, help="상대마다 시드 수 (판 수는 두 배)")
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--seed0", type=int, default=90_000)
    ap.add_argument("--opp", nargs="*", default=None, help="이름=스펙 (없으면 기본 묶음)")
    a = ap.parse_args(argv)
    opps = dict(DEFAULT_OPP)
    if a.opp:
        opps = dict(o.split("=", 1) for o in a.opp)
    opps = {k: v for k, v in opps.items()
            if v in ("ace", "pursuit", "lead", "circler", "evader", "runner", "staller", "randomer", "weaver", "lagger", "hider", "breaker", "bt", "bt2", "bt3", "bt4") or Path(v.split(":", 1)[-1].split(",")[-1]).exists()}
    with mp.get_context("spawn").Pool(a.procs) as pool:
        for me in a.me:
            print(f"\n== {me}  (상대마다 {2 * a.games} 판, 결정론)", flush=True)
            print(f"  {'상대':<14} {'결판 승률':>9} {'승':>6} {'패':>6} {'무':>6}", flush=True)
            decs = []
            # 상대 전부의 판을 **한 번에** 작업자에게 나눈다 (상대마다 차례로 돌리면 판이 적을 때
            # 작업자 대부분이 논다 -- 10 판 x 17 상대를 30 작업자로: 128 초).  결과는 상대 순서대로 찍는다.
            names = list(opps)
            jobs = [j for nm in names for j in _jobs(me, opps[nm], a.games, a.seed0)]
            done = pool.map(my_h2h._play, jobs, chunksize=1)
            per = 2 * a.games
            for k, name in enumerate(names):
                r = _stats(done[k * per:(k + 1) * per])
                decs.append((r["dec"] if r["dec"] == r["dec"] else 0.5, name))
                print(f"  {name:<14} {r['dec']:>8.1%} {r['win']:>6.1%} {r['loss']:>6.1%} {r['draw']:>6.1%}"
                      f"   ({r['k']} : {r['d']})", flush=True)
            worst = min(decs)
            print(f"  최악 {worst[1]} {worst[0]:.1%}   평균 {sum(d for d, _ in decs) / len(decs):.1%}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
