"""행동 격자 -- 이산 정책이 고르는 칸과 그 칸의 (기수 변화 [deg], 속도 변화 [kt]).

정책은 카테고리 하나를 고른다 (PPO Categorical).  그 칸의 값은 여기 격자에서 읽는다.

    기본 (환경 변수 없음)   기수 (-30, 0, +30) x 속도 (-20, 0, +20) = 9 칸 -- 교수님 `Discrete(9)` 그대로
    AIRCOMBAT_ACTION_GRID   더 잘게 자른 격자.  학습은 그대로 카테고리, 제출은 교수님 **continuous** 모드
                            (`Policy.ACTION_MODE = "continuous"`, 고른 칸의 값을 [-1, 1] 두 칸으로 보낸다)

        q27   기수 9 단계 (0, +-1, +-2.5, +-3.5, +-30) x 속도 3 단계 = 27 칸     <- 권장
        q33   기수 11 단계 (0, +-0.5, +-1.5, +-2.5, +-3.5, +-30) x 속도 3 = 33 칸
        q21   기수 7 단계 (0, +-1.5, +-3, +-30) x 속도 3 = 21 칸
        q15   기수 5 단계 (0, +-15, +-30) x 속도 3 = 15 칸  (비교용 -- +-15 는 누르고 있으면 +-30 과 같은 선회다)
        h=-30,-3.5,...,30;v=-20,0,20      직접 적기 (오름차순, 0 포함, 끝값 +-30 · +-20)

왜 작은 각인가: 교수님 오토파일럿은 `뱅크 목표 = clip(20 x 기수 오차, +-최대 뱅크)` 다
(`aircombat_gym/core/control/autopilot.py` `k_psi = 20`).  행동이 매 스텝 `목표 = 지금 기수 + 변화량` 으로 다시
잡히므로 변화량을 누르고 있으면 뱅크 = 20 x 변화량 -- 1 도 = 뱅크 20 도, 2.5 도 = 50 도, 3.5 도 = 70 도, 약 4 도
이상은 전부 최대 뱅크 (15 도와 30 도가 같은 선회).  속도도 `스로틀 = 0.45 + 0.1 x 오차` 라 +-5 kt 이상은 전부
최대 · 최소 추력이다.  측정값과 고른 근거는 `docs/행동_양자화_연속.md`.

칸 번호는 `기수 자리 x 속도 단계 수 + 속도 자리` (기수가 윗자리 -- 9 칸 격자와 같은 규칙).
격자의 값은 **교수님 continuous 해석이 내는 값 그대로**다: float32(값 / 끝값) x 끝값.  학습(GPU) · CPU 맞대결 ·
제출이 같은 수를 쓴다.
"""
from __future__ import annotations

import math
import os

import numpy as np

#: 교수님 격자 (`aircombat_gym/wvr/actions.py`) -- 연속 모드의 크기이기도 하다 ([-1, 1] x 끝값)
LEGACY_H = (-30.0, 0.0, 30.0)
LEGACY_V = (-20.0, 0.0, 20.0)
SCALE = (30.0, 20.0)

_SYM = lambda half: tuple(-x for x in reversed(half)) + (0.0,) + tuple(half)      # noqa: E731

PRESETS = {
    "q27": (_SYM((1.0, 2.5, 3.5, 30.0)), LEGACY_V),
    "q33": (_SYM((0.5, 1.5, 2.5, 3.5, 30.0)), LEGACY_V),
    "q21": (_SYM((1.5, 3.0, 30.0)), LEGACY_V),
    "q15": (_SYM((15.0, 30.0)), LEGACY_V),
}


def _check(h, v) -> tuple:
    h, v = tuple(float(x) for x in h), tuple(float(x) for x in v)
    for name, g, end in (("기수", h, SCALE[0]), ("속도", v, SCALE[1])):
        if list(g) != sorted(set(g)):
            raise ValueError(f"행동 격자 {name} 단계는 오름차순 · 중복 없이: {g}")
        if g[0] != -end or g[-1] != end:
            raise ValueError(f"행동 격자 {name} 단계는 끝값 +-{end:g} 을 담아야 한다: {g}")
        # 0 은 없어도 된다 (11-30 착취자 출력층 실험: 기수 +-30 · 속도 +-20 만).  9 칸 상대는 그때 `GridRival` 이 델타로 푼다
    return h, v


def parse(spec: str):
    """`AIRCOMBAT_ACTION_GRID` 값 -> (기수 단계, 속도 단계).  빈 값 · legacy 는 None (교수님 9 칸)."""
    s = (spec or "").strip()
    if s.lower() in ("", "0", "off", "legacy", "q9"):
        return None
    if s.lower() in PRESETS:
        return _check(*PRESETS[s.lower()])
    try:
        parts = dict(p.strip().split("=", 1) for p in s.split(";") if p.strip())
        h = [float(x) for x in parts["h"].split(",")]
        v = [float(x) for x in parts.get("v", ",".join(map(str, LEGACY_V))).split(",")]
    except Exception as e:                                   # noqa: BLE001
        raise ValueError(f"AIRCOMBAT_ACTION_GRID={spec!r} 를 못 읽었다 -- {sorted(PRESETS)} 중 하나 또는 "
                         f"'h=-30,...,30;v=-20,0,20' ({e})") from None
    return _check(h, v)


def _as_env(x: float, end: float) -> float:
    """교수님 continuous 해석이 내는 값 -- clip(float32(x / end), -1, 1) x end."""
    return float(np.float32(x / end)) * end


def env_values(h, v) -> tuple:
    """(기수 단계, 속도 단계) 를 교수님 continuous 해석이 내는 값으로 (0 과 끝값은 그대로)."""
    return (tuple(_as_env(x, SCALE[0]) for x in h), tuple(_as_env(x, SCALE[1]) for x in v))


SPEC = os.environ.get("AIRCOMBAT_ACTION_GRID", "")
_G = parse(SPEC)
#: 잘게 자른 격자를 쓰는 프로세스인가 (학습 실행은 환경 변수로 켠다, 평가 · 제출은 체크포인트가 정한다)
QUANT = _G is not None
#: 이름값 (문서 · 로그용) -- 예: 1.0, 2.5
NOMINAL_H, NOMINAL_V = _G if QUANT else (LEGACY_H, LEGACY_V)
#: 이 프로세스의 격자 (환경이 실제로 받는 값)
H, V = env_values(NOMINAL_H, NOMINAL_V) if QUANT else (LEGACY_H, LEGACY_V)
NH, NV = len(H), len(V)
N = NH * NV
#: 기수 · 속도 출력 분리 (12-01 사용자) -- 정책이 기수 NH 칸 · 속도 NV 칸을 **따로** 고른다 (확률 = 곱, 결정론 = 각각 argmax).
#: 행동 번호는 그대로 하나 (`기수 자리 x NV + 속도 자리`, 칸 수 N) 라 환경 · 버퍼 · 리그 기록은 격자 그대로다.
#: 머리 출력은 NH + NV 칸 (`my_network.FactorCategoricalDistribution`).  `AIRCOMBAT_ACTION_FACTOR=1` 로 켠다.
FACTOR = QUANT and os.environ.get("AIRCOMBAT_ACTION_FACTOR", "0") == "1"
#: 변화 0 (목표 유지) 칸
NOOP = (min(range(NH), key=lambda i: abs(H[i])) * NV           # 0 이 없는 격자는 0 에 가장 가까운 칸
        + min(range(NV), key=lambda j: abs(V[j])))


def table(h=None, v=None) -> np.ndarray:
    """(칸 수, 2) float64 -- 칸마다 (기수 변화 [deg], 속도 변화 [kt])."""
    h = H if h is None else h
    v = V if v is None else v
    return np.array([(a, b) for a in h for b in v], dtype=np.float64)


def unit_table(h=None, v=None) -> np.ndarray:
    """(칸 수, 2) float32 [-1, 1] -- 교수님 continuous 모드에 보내는 값 (x30 deg, x20 kt 로 풀린다)."""
    h = NOMINAL_H if h is None else h
    v = NOMINAL_V if v is None else v
    return np.array([(a / SCALE[0], b / SCALE[1]) for a in h for b in v], dtype=np.float32)


LEGACY_TABLE = table(LEGACY_H, LEGACY_V)
TABLE = table()


def is_legacy(tbl) -> bool:
    t = np.asarray(tbl, dtype=np.float64)
    return t.shape == LEGACY_TABLE.shape and bool(np.array_equal(t, LEGACY_TABLE))


def same(a, b) -> bool:
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return a.shape == b.shape and bool(np.allclose(a, b, rtol=0.0, atol=1e-5))


def embed(src, dst=None):
    """`src` 격자의 칸마다 `dst` 격자에서 **같은 값**인 칸 번호.  하나라도 없으면 None.

    9 칸 정책을 더 잘게 자른 격자의 리그에 앉힐 때 쓴다 -- 잘게 자른 격자는 끝값과 0 을 담으므로 9 칸은 늘 들어간다."""
    src = np.asarray(src, dtype=np.float64)
    dst = TABLE if dst is None else np.asarray(dst, dtype=np.float64)
    out = []
    for row in src:
        d = np.abs(dst - row).max(axis=1)
        j = int(d.argmin())
        if d[j] > 1e-5:
            return None
        out.append(j)
    return out


def nearest(deltas, tbl=None):
    """(…, 2) 델타 -> `tbl` 에서 가장 가까운 칸 번호 (기록 · 화면용)."""
    t = TABLE if tbl is None else np.asarray(tbl, dtype=np.float64)
    d = np.asarray(deltas, dtype=np.float64)[..., None, :] - t
    return (np.abs(d / np.array(SCALE)).sum(-1)).argmin(-1)


def name(h=None, v=None) -> str:
    h = NOMINAL_H if h is None else h
    v = NOMINAL_V if v is None else v
    f = lambda g: ",".join(f"{x:g}" for x in g)             # noqa: E731
    return f"기수 {len(h)} 단계 ({f(h)}) x 속도 {len(v)} 단계 ({f(v)}) = {len(h) * len(v)} 칸"


def ent_target(base: float, n: int, base_n: int = 9) -> float:
    """9 칸에서 쓰던 엔트로피 목표를 `n` 칸으로 옮긴다 -- **가장 자주 고르는 칸의 확률을 같게** 둔다.

    한 칸에 p, 나머지에 고르게 (1 - p) / (n - 1) 이면 H = -p ln p - (1 - p) ln((1 - p) / (n - 1)).
    9 칸 1.40 은 p = 0.64 (약 3 스텝에 한 번 다른 칸) -- 27 칸에서 같은 p 면 1.83, 33 칸 1.90."""
    if n == base_n:
        return float(base)

    def ent(p, k):
        return -p * math.log(p) - (1 - p) * math.log((1 - p) / (k - 1))

    lo, hi = 1.0 / base_n, 1.0 - 1e-9                        # ent 는 p 가 커질수록 준다
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if ent(mid, base_n) > base:
            lo = mid
        else:
            hi = mid
    return round(ent(0.5 * (lo + hi), n), 2)
