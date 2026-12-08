"""기체 응답 자료: 단독 비행, 무작위 조각 명령 (+ 강하 조작).  판마다 (스텝, 15 관측 + 명령 2) 배열."""
import math
import multiprocessing as mp
import sys

import numpy as np

sys.path.insert(0, r"C:\aircombat-rl-private\student")
sys.path.insert(0, r"C:\aircombat-rl-private")
SEG = 5                      # 명령은 0.25 초 (5 스텝) 단위로 바꾼다


def episode(seed):
    from aircombat_gym.core.aircraft import Aircraft
    from aircombat_gym.wvr.obs import _aircraft
    from my_bt2 import Dive
    rng = np.random.default_rng(seed)
    ac = Aircraft(h0_ft=20000.0)
    ac.reset(x=0.0, y=0.0, psi=rng.uniform(-3.1, 3.1), v_kt=rng.uniform(430.0, 560.0))
    rows, k = [], 0
    d, dv, left, dive = 1e-3, 20.0, 0, None
    v_tgt = rng.uniform(450.0, 650.0)
    while k < 2400:
        o = _aircraft(ac.state)
        if left <= 0 and dive is None:
            u = rng.random()
            if u < 0.30:
                d = 30.0 * rng.choice([-1.0, 1.0])
            elif u < 0.65:
                d = rng.uniform(-6.0, 6.0)
            elif u < 0.80:
                d = 1e-3
            elif u < 0.93:
                d = rng.uniform(6.0, 30.0) * rng.choice([-1.0, 1.0])
            else:
                dive = Dive(rng.choice([-1.0, 1.0]), rng.uniform(104.0, 128.0), 19150.0)
            left = SEG * int(rng.integers(1, 13))
            if rng.random() < 0.15:
                v_tgt = rng.uniform(440.0, 650.0)
        if dive is not None:
            d, st = dive.step(o)
            if st != "run":
                dive, left = None, 0
        v_kt = math.sqrt(o[3] ** 2 + o[4] ** 2 + o[5] ** 2) / 0.514444
        dv = 20.0 if v_kt < v_tgt else -20.0
        if dive is not None:
            dv = 20.0
        rows.append(list(o) + [d, dv, k / 20.0])
        ac.step(d, dv, 0.0)
        left -= 1
        k += 1
        h = ac.state.h_ft
        if h < 18300.0 or h > 21800.0:
            break
    return np.asarray(rows, dtype=np.float32)


if __name__ == "__main__":
    n, seed0, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    with mp.get_context("spawn").Pool(int(sys.argv[4]) if len(sys.argv) > 4 else 12) as pool:
        eps = pool.map(episode, range(seed0, seed0 + n), chunksize=2)
    np.savez_compressed(out, lens=np.array([len(e) for e in eps]), data=np.concatenate(eps))
    L = np.array([len(e) for e in eps]); D = np.concatenate(eps)
    print("판", n, "스텝", len(D), "끝까지 간 판", int((L == 2400).sum()), "고도", D[:, 2].min() / 0.3048, D[:, 2].max() / 0.3048,
          "뱅크>100 비율", float(np.mean(np.abs(D[:, 9]) > math.radians(100))))
