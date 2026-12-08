"""룰베이스 BT (`my_bt.py`) 의 값을 한 모델에 맞춰 찾는다 -- 단순 진화 전략.

    python my_bt_tune.py <모델 zip> [--gens 14] [--games 20] [--procs 14] [--start '<json>']

찾는 값 여덟 개: 비낌 각도 여섯 칸 (8 · 5 · 3.5 · 2.5 · 1.8 · 1.2 km), 접근 속도, 기수 이득.
한 세대 = 지금 평균점 둘레에서 뽑은 후보 10 개 + 평균점.  후보마다 `my_h2h._play` 로 모델(결정론)과 `2 x games` 판을
끝까지 붙여 (봇 승 - 봇 패) / 판 수 를 점수로 삼고, 위 셋의 평균을 다음 평균점으로 한다.  시드 묶음은 세대마다 돌린다
(다섯 묶음, 61,000 부터) -- 한 묶음에만 맞는 값을 줄인다.  끝나면 값을 찍는다; `my_bt.py` 의 상수에 옮겨 적고
다른 시드로 확인한다 (`python my_h2h.py <모델 zip> bt --games 100 --deterministic`).

판정 · 배치 · 좌석은 `my_h2h` 그대로다 (봇은 늘 파랑 좌석, 시드마다 출발을 맞바꿔 두 번).
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import my_bt  # noqa: E402
import my_h2h  # noqa: E402

NAMES = ("b8", "b5", "b3.5", "b2.5", "b1.8", "b1.2", "v_in", "gain")
#: 후보를 뽑는 처음 폭과 범위 (각도 [도] 여섯, 속도 [kt], 이득)
SPREAD = np.array([12.0, 10.0, 8.0, 5.0, 4.0, 3.0, 25.0, 0.8])
LOW = np.array([0.0, 0.0, -20.0, -20.0, -15.0, -10.0, 480.0, 1.0])
HIGH = np.array([90.0, 80.0, 60.0, 40.0, 25.0, 15.0, 650.0, 8.0])
N_CANDIDATES, N_ELITE = 10, 3


def current() -> np.ndarray:
    """`my_bt.py` 에 적힌 값 (먼 거리 칸부터)."""
    return np.array(list(reversed(my_bt.BETA_DEG)) + [my_bt.V_IN_KT, my_bt.GAIN])


def params(x) -> dict:
    return dict(beta=[float(v) for v in reversed(x[:6])], v_in=float(x[6]), gain=float(x[7]))


def _game(args):
    tune, job = args
    my_bt.TUNE.clear()
    my_bt.TUNE.update(tune)
    return my_h2h._play(job)


def score(pool, x, model: str, games: int, seed0: int) -> tuple[float, float, float]:
    """(점수, 봇 승 비율, 봇 패 비율).  `my_h2h` 결과는 모델(A) 기준이라 died = 봇 승."""
    jobs = [(params(x), (seed0 + i, model, "bt", a_red, True)) for i in range(games) for a_red in (True, False)]
    rows = pool.map(_game, jobs, chunksize=1)
    win = sum(o == "died" for o, _, _ in rows) / len(rows)
    loss = sum(o == "kill" for o, _, _ in rows) / len(rows)
    return win - loss, win, loss


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("model", help="맞출 모델 (가중치 zip)")
    ap.add_argument("--gens", type=int, default=14)
    ap.add_argument("--games", type=int, default=20, help="후보마다 시드 수 (판 수는 두 배)")
    ap.add_argument("--procs", type=int, default=14)
    ap.add_argument("--start", default=None, help="시작 값 json (8 개, 먼 거리 칸부터).  없으면 my_bt.py 의 값")
    a = ap.parse_args(argv)

    mean = np.array(json.loads(a.start), dtype=float) if a.start else current()
    spread = SPREAD.copy()
    rng = np.random.default_rng(0)
    t0 = time.time()
    with mp.get_context("spawn").Pool(a.procs) as pool:
        for gen in range(a.gens):
            seed0 = 61_000 + (gen % 5) * 100
            pop = [np.clip(mean + spread * rng.standard_normal(len(mean)), LOW, HIGH) for _ in range(N_CANDIDATES)]
            pop.append(mean.copy())
            fit = [score(pool, x, a.model, a.games, seed0) for x in pop]
            order = np.argsort([-f[0] for f in fit])
            elite = [pop[i] for i in order[:N_ELITE]]
            mean = np.mean(elite, axis=0)
            spread = np.maximum(0.6 * spread + 0.4 * (np.std(elite, axis=0) + 0.15 * SPREAD), 0.1 * SPREAD)
            best, at_mean = fit[order[0]], fit[-1]
            print(f"세대 {gen:2d} 시드 {seed0} | 최고 후보 승 {best[1]:.0%} 패 {best[2]:.0%} · 직전 평균점 승 {at_mean[1]:.0%} 패 {at_mean[2]:.0%} | "
                  + " ".join(f"{n}={v:.1f}" for n, v in zip(NAMES, mean)) + f"  [{time.time() - t0:.0f}s]", flush=True)
    p = params(mean)
    print("\nmy_bt.py 에 옮겨 적을 값:")
    print(f"BETA_DEG = ({', '.join(f'{v:.2f}' for v in p['beta'])})")
    print(f"V_IN_KT = {p['v_in']:.1f}")
    print(f"GAIN = {p['gain']:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
