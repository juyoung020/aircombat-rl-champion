"""`gpu/league_math.py` CPU 시험.  python test/test_league_math.py"""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gpu"))
import league_math as L  # noqa: E402

V4 = (1.0, 0.5, 0.0, 0.0)        # 승 · 동시 · 시간초과 (점수 0, league.TIMEOUT_SCORE) · 패


def close(a, b, tol):
    assert abs(a - b) <= tol, (a, b, tol)


def test_interval():
    # 판이 없으면 넓다
    m, lo, hi = L.score_interval([0, 0, 0, 0], V4)
    assert lo < 0.1 and hi > 0.7, (lo, hi)
    # 전승 20 판도 하한이 1 이 아니다
    m, lo, hi = L.score_interval([20, 0, 0, 0], V4)
    assert 0.8 < lo < 1.0 and hi <= 1.0
    # 큰 표본은 평균에 붙고 폭이 좁다 (승 600 · 패 400 -> 0.6, 정규 근사 폭 +-0.030)
    m, lo, hi = L.score_interval([600, 0, 0, 400], V4)
    close(m, 0.6, 0.002)
    close(hi - lo, 2 * L.Z95 * math.sqrt(0.24 / 1000), 0.006)
    # 같은 판수 -> 같은 구간 (재현)
    assert L.score_interval([7, 3, 2, 5], V4) == L.score_interval([7, 3, 2, 5], V4)
    # 무승부 (동시 0.5) 가 많으면 같은 평균의 승패 반반보다 구간이 좁다 -- 반 승 베르누이로 세지 않는 효과
    _, lo_d, hi_d = L.score_interval([0, 200, 0, 0], V4)
    _, lo_b, hi_b = L.score_interval([100, 0, 0, 100], V4)
    assert hi_d - lo_d < (hi_b - lo_b) / 3


def test_admit_recover():
    ok, m, lo = L.admit([200, 20, 10, 70], V4)          # 300 판, 0.70
    assert ok and m > 0.65 and lo > 0.60
    ok, *_ = L.admit([120, 0, 0, 80], V4)               # 200 판 < 256
    assert not ok
    ok, *_ = L.admit([170, 0, 0, 130], V4)              # 0.567
    assert not ok
    ok, hi = L.recover([50, 0, 0, 50], V4)              # 반반 -> 상한 < 0.7 -> 복귀
    assert ok and hi < 0.70
    ok, hi = L.recover([90, 0, 0, 10], V4)              # 본체가 확실히 이긴다 -> 복귀 안 함
    assert not ok


def test_ema():
    close(L.ema_alpha(512, 512), 0.5, 1e-12)
    close(L.ema_alpha(0, 512), 0.0, 1e-12)


def test_mix():
    q = np.array([0.80, 0.30, 0.50, 0.90, 0.70, 0.60])
    peak = np.array([0.80, 0.30, 0.50, 0.90, 0.95, 0.60])
    lat = np.array([True, False, False, False, False, False])
    w = L.mix_weights(q, peak, lat, cap=0.25)
    close(w.sum(), 1.0, 1e-9)
    assert w[0] <= L.LATEST_CAP + 1e-9
    assert w[1] > w[3]                     # 못 이기는 상대 (0.30) 가 잘 이기는 상대 (0.90) 보다 많이
    assert w[4] > w[5]                     # 잊은 상대 (0.95 -> 0.70) 가 같은 수준의 안 잊은 상대보다 많이
    assert np.all(w[1:] <= 0.25 + 1e-9)
    # 상대가 적어 상한을 못 지키면 상한을 늘려 맞춘다 (합 1)
    w = L.mix_weights(np.array([0.5, 0.5]), np.array([0.5, 0.5]), np.array([True, False]))
    close(w.sum(), 1.0, 1e-9)
    # 상대 24 (최신 1) 면 12 % 상한이 지켜진다
    rng = np.random.default_rng(0)
    q = rng.uniform(0.2, 0.95, 24)
    lat = np.zeros(24, dtype=bool)
    lat[0] = True
    w = L.mix_weights(q, q, lat)
    close(w.sum(), 1.0, 1e-9)
    assert np.all(w[1:] <= L.NON_LATEST_CAP + 1e-9) and w[0] <= L.LATEST_CAP + 1e-9


def test_bandit():
    b = L.ProfileBandit(["a", "b", "c"])
    assert [b.pick() for _ in range(1)] == ["a"]
    for n, s in (("a", 0.2), ("b", 0.8), ("c", 0.4)):
        b.update(n, s)
    assert b.pick("exploit") == "b"
    b.update("b", 0.8)
    assert b.pick("explore") == "a"        # 덜 써 본 것 중 효용이 낮은 것
    assert L.ProfileBandit(["a", "b", "c"], b.state()).state() == b.state()


def test_decay():
    f = lambda it: L.step_decay(it, 3e-4, 300, 5e-5)   # noqa: E731
    assert f(1) == 3e-4 and f(300) == 3e-4
    close(f(301), 1.5e-4, 1e-15)
    close(f(601), 7.5e-5, 1e-15)
    assert f(901) == 5e-5 and f(100_000) == 5e-5
    assert L.step_decay(5000, 1e-3, 0, 1e-4) == 1e-3


if __name__ == "__main__":
    for k, fn in list(globals().items()):
        if k.startswith("test_"):
            fn()
            print("통과", k)
