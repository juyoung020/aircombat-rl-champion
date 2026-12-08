"""리그 판정 수학 -- 2026  리그가 쓴 식을 우리 손으로 다시 짠 것 (2026-11-26).

 (공개된 다른 대회 저장소, `research/competition_36500/runtime/cuda_fdm/league.py`
· `ppo_gpu.py`) 는 라이선스가 없어 코드를 옮기지 않았다.  가져온 것은 **식과 기준값**뿐이다.
분석 · 근거: (비공개 조사 문서) · (비공개 조사 문서) · `docs/리그_개편안_1위참고.md`.

    score_interval   결과 칸마다의 판수 -> 점수의 평균과 95 % 구간.  무승부를 "반 승 베르누이" 로 세지 않고
                     결과 칸 전체에 디리클레 사후 분포 (제프리스 사전 +0.5) 를 두고 표본을 뽑는다.
    admit · recover  입장 (점수 >= 0.65 이고 하한 >= 0.60) · 복귀 (본체 점수 상한 <= 0.70) 판정
    mix_weights      자가대전 상대를 만나는 비율 -- 최신 / 어려운 (1-q)^2 / 반반 q(1-q) / 잊은 (최고 q - 지금 q) 몫,
                     최신을 뺀 한 상대의 상한
    ProfileBandit    착취자 보상 방식 고르기 (UCB 로 가장 잘 통한 것 / 가장 덜 써 본 것)
    step_decay       학습률 · 엔트로피 계수를 일정 간격마다 반으로, 바닥 아래로는 안 내림

`torch` 를 쓰지 않는다 (CPU 시험 `test/test_league_math.py`).
"""
from __future__ import annotations

import math

import numpy as np

#: 95 % 양쪽 구간의 정규 분위수
Z95 = 1.959963984540054

ADMIT_SCORE = 0.65
ADMIT_LCB = 0.60
ADMIT_GAMES = 256
RECOVER_UCB = 0.70

#: 상대 몫 (1위 `ROLE_MIXTURE` 의 비율).  우리에게는 '최근' 묶음이 따로 없어서 그 몫 (15 %) 은 현역 전체에 고르게 준다.
MIX = dict(latest=0.20, even=0.15, hard=0.35, variance=0.15, forgotten=0.10, coverage=0.05)
#: 최신을 뺀 한 상대가 가져갈 수 있는 비율의 상한 (1위 `league_non_latest_cap`)
NON_LATEST_CAP = 0.12
LATEST_CAP = 0.20


def score_interval(counts, values, conf: float = 0.95, samples: int = 4096, seed: int = 0) -> tuple[float, float, float]:
    """결과 칸 판수 `counts` (예: 승 · 동시 · 시간초과 · 패) 와 칸마다의 점수 `values` (예: 1, 0.5, 0, 0)
    -> `(평균, 하한, 상한)`.

    사후 분포 = 디리클레(판수 + 0.5) (제프리스 사전).  판이 0 이어도 구간이 0 폭이 되지 않는다 --
    전승 · 전패 몇 판으로 "확실하다" 고 말하지 않게.  표본 `samples` 개의 점수 분위수로 구간을 낸다.
    난수는 `seed` 로 고정한다 (같은 판수 -> 같은 구간, 이어받기 · 시험이 재현된다).
    """
    c = np.asarray(counts, dtype=np.float64)
    v = np.asarray(values, dtype=np.float64)
    if c.shape != v.shape or c.ndim != 1 or len(c) < 2:
        raise ValueError("counts 와 values 는 같은 길이 (2 이상) 의 1 차원이어야 한다")
    if not np.all(np.isfinite(c)) or np.any(c < 0):
        raise ValueError("판수는 0 이상 유한해야 한다")
    a = c + 0.5
    rng = np.random.default_rng(seed)
    p = rng.dirichlet(a, size=int(samples))
    s = p @ v
    lo_q = (1.0 - conf) / 2.0
    mean = float((a @ v) / a.sum())
    return mean, float(np.quantile(s, lo_q)), float(np.quantile(s, 1.0 - lo_q))


def admit(counts, values, games_min: int = ADMIT_GAMES) -> tuple[bool, float, float]:
    """입장 판정 -> `(통과, 평균, 하한)`.  판수 `games_min` 이상, 평균 >= 0.65, 하한 >= 0.60."""
    n = float(np.sum(counts))
    mean, lo, _ = score_interval(counts, values)
    return (n >= games_min and mean >= ADMIT_SCORE and lo >= ADMIT_LCB), mean, lo


def recover(counts, values) -> tuple[bool, float]:
    """복귀 판정 (보관본 -> 다시 상대로) -> `(복귀, 본체 점수 상한)`.

    본체가 그 상대에게 내는 점수의 95 % 상한이 0.70 이하 = "본체가 이 상대를 확실히 이긴다고 할 수 없다".
    """
    _, _, hi = score_interval(counts, values)
    return hi <= RECOVER_UCB, hi


def ema_alpha(games: float, half_life: float = 512.0) -> float:
    """판수로 잰 반감기의 이동평균 계수.  `games` 판이 새로 들어오면 옛 값의 비중이 `2 ** (-games / half_life)` 로 준다."""
    games, half_life = float(games), float(half_life)
    if games < 0 or half_life <= 0 or not math.isfinite(games) or not math.isfinite(half_life):
        raise ValueError("games >= 0, half_life > 0")
    return 1.0 - 2.0 ** (-games / half_life)


def _norm(x: np.ndarray) -> np.ndarray:
    s = float(x.sum())
    return x / s if s > 0 else np.full(len(x), 1.0 / len(x))


def capped_normalise(w: np.ndarray, caps: np.ndarray) -> np.ndarray:
    """합이 1 이 되게 나누되 칸마다 `caps` 를 넘지 않게 (넘친 몫은 아직 여유 있는 칸에 비율대로 다시 나눈다).
    상한의 합이 1 보다 작아 맞출 수 없으면 상한을 같은 비율로 늘려 맞춘다 (상대가 적은 실행)."""
    w = np.asarray(w, dtype=np.float64).copy()
    caps = np.asarray(caps, dtype=np.float64).copy()
    if len(w) == 0:
        return w
    if caps.sum() < 1.0:
        caps = caps / caps.sum()
    w = _norm(np.maximum(w, 0.0))
    out = np.zeros_like(w)
    free = np.ones(len(w), dtype=bool)
    left = 1.0
    for _ in range(len(w) + 1):
        share = _norm(w[free]) * left if w[free].sum() > 0 else np.full(int(free.sum()), left / max(1, free.sum()))
        over = share > caps[free] + 1e-12
        if not over.any():
            out[free] = share
            break
        idx = np.flatnonzero(free)[over]
        out[idx] = caps[idx]
        left -= float(caps[idx].sum())
        free[idx] = False
        if not free.any():
            break
    return out / out.sum()


def mix_weights(q, peak, is_latest, cap: float = NON_LATEST_CAP, mix: dict | None = None) -> np.ndarray:
    """자가대전 현역에게 줄 판 비율.

    q          본체가 그 상대에게 내는 점수 추정 (0 ~ 1)
    peak       본체가 그 상대에게 냈던 가장 높은 점수 (없으면 q).  잊은 정도 = max(0, peak - q)
    is_latest  최신 스냅샷이면 True (그 상대는 '최신' 몫 20 % 를 따로 받는다)

    몫: 최신 20 · 고르게 15 · 어려운 35 ((1-q)^2) · 반반 15 (q(1-q)) · 잊은 10 · 다양성 5.
    다양성 (상성표 무늬) 은 상성표가 있어야 해서 여기서는 그 몫을 나머지에 비율대로 돌린다.
    받을 상대가 없는 몫도 마찬가지로 돌린다.  최신은 20 %, 나머지는 한 상대 `cap` 을 넘지 않는다.
    """
    m = dict(MIX if mix is None else mix)
    q = np.clip(np.asarray(q, dtype=np.float64), 0.0, 1.0)
    peak = np.maximum(np.asarray(peak, dtype=np.float64), q)
    lat = np.asarray(is_latest, dtype=bool)
    n = len(q)
    if n == 0:
        return np.zeros(0)
    rest = ~lat
    reg = np.maximum(0.0, peak - q)
    chans = {
        "latest": (lat, np.ones(n)),
        "even": (rest, np.ones(n)),
        "hard": (rest, np.square(1.0 - q)),
        "variance": (rest, q * (1.0 - q)),
        "forgotten": (rest & (reg > 0), reg),
    }
    live = {k: v for k, v in chans.items() if v[0].any() and v[1][v[0]].sum() > 0}
    mass = sum(m[k] for k in live)
    if mass <= 0:
        return np.full(n, 1.0 / n)
    w = np.zeros(n)
    for k, (mask, raw) in live.items():
        r = np.where(mask, raw, 0.0)
        w += (m[k] / mass) * _norm(r)
    caps = np.where(lat, LATEST_CAP, cap)
    return capped_normalise(w, caps)


class ProfileBandit:
    """착취자 보상 방식 고르기.  성향 (보상 방식) 마다 `(써 본 수, 평균 효용)` 을 들고 있다.

    효용 = 그 착취자가 끝에 낸 본체 상대 점수 + 0.25 x 새로움 (1위 식).  고르기는 두 가지:
      exploit  아직 안 써 본 것이 있으면 그것, 아니면 UCB (평균 + sqrt(ln(전체 + 2) / (수 + 1)))
      explore  아직 안 써 본 것이 있으면 그것, 아니면 가장 덜 써 본 것 (같으면 효용이 낮은 것)
    """

    def __init__(self, names, state: dict | None = None) -> None:
        self.names = list(names)
        self.stat = {n: [0, 0.0] for n in self.names}
        for n, v in (state or {}).items():
            if n in self.stat:
                self.stat[n] = [int(v[0]), float(v[1])]

    def state(self) -> dict:
        return {n: list(v) for n, v in self.stat.items()}

    def pick(self, mode: str = "exploit") -> str:
        untried = [n for n in self.names if self.stat[n][0] == 0]
        if untried:
            return untried[0]
        if mode == "explore":
            return min(self.names, key=lambda n: (self.stat[n][0], self.stat[n][1]))
        total = sum(v[0] for v in self.stat.values())
        return max(self.names, key=lambda n: self.stat[n][1] + math.sqrt(math.log(total + 2.0) / (self.stat[n][0] + 1.0)))

    def update(self, name: str, score: float, novelty: float = 0.0) -> None:
        if not (math.isfinite(score) and math.isfinite(novelty)):
            raise ValueError("효용이 유한하지 않다")
        c, u = self.stat[name]
        c += 1
        self.stat[name] = [c, u + ((score + 0.25 * novelty) - u) / c]


def step_decay(it: int, start: float, every: int, floor: float, factor: float = 0.5) -> float:
    """`it` 이터의 값: `start x factor ** ((it - 1) // every)` 를 `floor` 아래로는 내리지 않는다.
    `every` <= 0 이면 `start` 그대로."""
    if every <= 0:
        return float(start)
    k = max(0, (int(it) - 1) // int(every))
    return float(max(floor, start * factor ** k))
