"""룰베이스 BT 둘의 배치판 -- `bt` (`my_bt.RuleBT`) · `bt2` (`my_bt2.RuleBT2`).

GPU 리그의 **고정 상대 좌석**에 앉히려고 옮긴 것이다 (`league` 의 `SCRIPT_KIND`, `train_gpu --bot-seats`).
값(비낌 표 · 강하 값 · 지문 표)은 CPU 모듈에서 그대로 읽는다 -- 여기에 옮겨 적지 않는다.

    bot = BatchBT2(n, device="cuda")          # 또는 BatchBT(n)
    d = bot.act(own, foe, k)                 # (n, 2) float -- (기수 델타 [도], 속도 델타 [kt])

`own` · `foe` 는 엔진 상태 `S (B, 2, 9)` 의 한 좌석씩 `[x, y, h, phi, theta, psi, vx, vy, vz]` (ENU · 라디안,
교수님 관측 39 채널의 같은 값).  `k (B,)` 는 그 판에서 몇 번째 결정인가 (1 부터) -- 엔진 `n_step + 1`.
`k == 1` 인 판은 봇 상태를 처음으로 되돌린다 (CPU 봇의 `reset` 과 위치 점프 검출 자리).

## CPU 원본과 같게 짠 방법

* 모든 계산은 **float64** 로 한다 (CPU 원본은 파이썬 float).  입력은 float32 그대로 받아 넓힌다.
* 파이썬 분기는 전부 `torch.where` 다.  상태는 **제자리 `copy_`** 로만 바꾼다 -- 롤아웃 CUDA 그래프가 이 계산을
  녹화해도 다음 재생이 같은 주소의 상태를 읽는다.  호스트 동기화도 없다.
* `wrap` 은 파이썬 `%` 와 같은 식 (`fmod` 뒤 부호 맞춤).  `degrees` 는 `x * (180 / pi)`.
* 지문 표 k-NN (`Fingerprints.first` · `second`) 은 매 스텝 전 배치에 돈다 (그 스텝에 필요한 판만 결과를 쓴다).
  float32 전개식으로 후보 32 개를 고른 뒤 float64 로 거리를 다시 재서 가까운 3 · 9 개를 고른다 -- 원본의 float64
  거리 순서와 같다 (후보 32 개 밖으로 밀리는 일은 표 5,280 행에서 생기지 않는다, `script_bots_verify.py`).

대조: `python gpu/script_bots_verify.py` (CPU 판에서 기록한 관측을 그대로 넣어 행동 · 부류를 비교, 닫힌 고리 승패).
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
for _p in (str(HERE), str(HERE.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import my_bt as B1                                         # noqa: E402
import my_bt2 as B2                                        # noqa: E402

#: 리그 태그 -> 클래스 (`league.SCRIPT_BOTS`)
NAMES = ("bt", "bt2", "bt3", "bt4", "bt5")
#: cuda 에서 한 스텝을 `torch.compile` 로 묶는다 (커널 수백 개 -> 수십 개, 그래프 재생 배치 4,092 에서
#: bt2 약 4 ms -> 0.1 ms).  끄기 `AIRCOMBAT_SCRIPT_COMPILE=0` (그러면 eager -- 같은 값, 느리다).
COMPILE = os.environ.get("AIRCOMBAT_SCRIPT_COMPILE", "1") != "0"

F64 = torch.float64
DEG = 180.0 / math.pi
# 엔진 상태 칸 (`combat.IX ...`)
X, Y, H, PHI, THETA, PSI, VX, VY, VZ = range(9)


def wrap(a: torch.Tensor) -> torch.Tensor:
    """파이썬 `(a + pi) % (2 pi) - pi` 와 같은 값 (`fmod` 뒤 부호를 나누는 수 쪽으로)."""
    w = 2.0 * math.pi
    x = a + math.pi
    m = torch.fmod(x, w)
    m = torch.where((m != 0.0) & (m < 0.0), m + w, m)
    return m - math.pi


def clip(v, lo, hi):
    """`_clip(v, lo, hi)`: lo if v < lo else hi if v > hi else v.  lo · hi 는 텐서나 수."""
    v = torch.where(v < lo, lo if torch.is_tensor(lo) else torch.full_like(v, lo), v)
    return torch.where(v > hi, hi if torch.is_tensor(hi) else torch.full_like(v, hi), v)


def interp(xs, ys, x: torch.Tensor) -> torch.Tensor:
    """`_interp(xs, ys, x)` -- 꺾은선, 밖은 끝값.  xs · ys 는 수 목록."""
    out = torch.full_like(x, float(ys[-1]))
    for i in range(len(xs) - 1, 0, -1):                       # 앞 구간이 이기게 (원본은 처음 맞는 구간)
        t = (x - xs[i - 1]) / (xs[i] - xs[i - 1])
        seg = ys[i - 1] + (ys[i] - ys[i - 1]) * t
        out = torch.where(x <= xs[i], seg, out)
    out = torch.where(x >= xs[-1], torch.full_like(x, float(ys[-1])), out)
    return torch.where(x <= xs[0], torch.full_like(x, float(ys[0])), out)


def interp2(x0, x1, y0, y1, x: torch.Tensor) -> torch.Tensor:
    """두 점 `_interp((x0, x1), (y0, y1), x)` -- 값이 판마다 다르다 (텐서)."""
    t = (x - x0) / (x1 - x0)
    seg = y0 + (y1 - y0) * t
    out = torch.where(x >= x1, y1, seg)
    return torch.where(x <= x0, y0, out)


def sgn(c: torch.Tensor) -> torch.Tensor:
    """`1.0 if c else -1.0`."""
    return torch.where(c, 1.0, -1.0).to(F64)


def or_hold(v: torch.Tensor, hold: float) -> torch.Tensor:
    """파이썬 `v or HOLD` (0.0 · -0.0 이면 HOLD)."""
    return torch.where(v == 0.0, torch.full_like(v, hold), v)


def geometry(me: torch.Tensor, foe: torch.Tensor):
    """`my_bt2._geometry` -- (거리, 상대 방위, 리드 조준점 방위, 거리 변화율).  me · foe (B, 9) float64."""
    dx, dy, dz = foe[:, X] - me[:, X], foe[:, Y] - me[:, Y], foe[:, H] - me[:, H]
    r = torch.sqrt(dx * dx + dy * dy + dz * dz)
    rvx, rvy, rvz = foe[:, VX] - me[:, VX], foe[:, VY] - me[:, VY], foe[:, VZ] - me[:, VZ]
    tof = r / B2.MUZZLE_MS
    psi = me[:, PSI]
    bearing = wrap(torch.atan2(dx, dy) - psi)
    lead = wrap(torch.atan2(dx + rvx * tof, dy + rvy * tof) - psi)
    r_dot = (dx * rvx + dy * rvy + dz * rvz) / torch.clamp(r, min=1e-6)
    return r, bearing, lead, r_dot


def bearing_of(me: torch.Tensor, foe: torch.Tensor) -> torch.Tensor:
    """`_geometry(me, foe)[1]` 만."""
    return wrap(torch.atan2(foe[:, X] - me[:, X], foe[:, Y] - me[:, Y]) - me[:, PSI])


def speed_kt(a: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(a[:, VX] ** 2 + a[:, VY] ** 2 + a[:, VZ] ** 2) / B2.KT_TO_MS


# =====================================================================================================================
# bt (v1)
# =====================================================================================================================

class _Bot:
    """두 봇 공통 -- `act` 가 cuda 면 컴파일한 한 스텝 (`_act`) 을 부른다."""

    def _setup(self) -> None:
        self._fn = self._act
        if self.device.type == "cuda" and COMPILE:
            # 봇 하나(인스턴스 · 모양)마다 캐시 한 칸 -- 재배치로 새 봇이 생겨도 eager 로 떨어지지 않게 넉넉히
            import torch._dynamo
            torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
            self._fn = torch.compile(self._act, dynamic=False)

    def act(self, own: torch.Tensor, foe: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        """(B, 2) float32 -- (기수 델타 [도], 속도 델타 [kt]).  출력은 고정 버퍼다 (복사해서 들고 있어라)."""
        return self._fn(own, foe, k)

    def warm(self) -> None:
        """컴파일을 지금 끝낸다 (롤아웃 그래프 녹화 중에 컴파일이 돌면 안 된다).  리그가 쓰는 모양 그대로
        (`S[lo:hi, 1]` 처럼 (n, 2, 9) 의 한 좌석) 한 번 부르고 상태를 처음으로 되돌린다."""
        S = torch.zeros(self.n, 2, 9, device=self.device)
        k = torch.ones(self.n, dtype=torch.int64, device=self.device)
        self.act(S[:, 1], S[:, 0], k)
        self.reset()


class BatchBT(_Bot):
    """`my_bt.RuleBT` 의 배치판.  상태: 교차를 지났나 · 비끼는 쪽."""

    name = "bt"

    def __init__(self, n: int, device="cuda") -> None:
        self.n, self.device = int(n), torch.device(device)
        t = dict(device=self.device)
        self.passed = torch.zeros(self.n, dtype=torch.bool, **t)
        self.side = torch.zeros(self.n, dtype=F64, **t)
        self.beta = tuple(B1.TUNE.get("beta", B1.BETA_DEG))
        self.v_in = float(B1.TUNE.get("v_in", B1.V_IN_KT))
        self.gain = float(B1.TUNE.get("gain", B1.GAIN))
        self.out = torch.zeros(self.n, 2, dtype=torch.float32, **t)
        self._setup()

    def reset(self, mask: torch.Tensor | None = None) -> None:
        if mask is None:
            self.passed.fill_(False)
            self.side.zero_()
            return
        self.passed.copy_(self.passed & ~mask)
        self.side.copy_(torch.where(mask, 0.0, self.side))

    @torch.no_grad()
    def _act(self, own: torch.Tensor, foe: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        self.reset(k == 1)
        me, fo = own.to(F64), foe.to(F64)
        r, bearing, lead, r_dot = geometry(me, fo)
        v_kt = speed_kt(me)
        self.passed.copy_(self.passed | ((r < B1.PASS_RANGE_M) & (r_dot > 0.0)))
        passed = self.passed

        # 1. 이탈 -> 다시 붙기 (12-01, `my_bt.RE_GAIN` 주석 -- 전에는 상대를 꼬리에 두고 곧게 달아났다)
        h_out = or_hold(clip(lead * DEG * B1.RE_GAIN, -B1.D_HEADING_MAX, B1.D_HEADING_MAX), 1e-3)
        v_out = torch.where(v_kt < B1.RE_V_KT, B1.D_SPEED_MAX, -B1.D_SPEED_MAX).to(F64)

        # 2. 비낀 접근
        need = ~passed & ((self.side == 0.0) | (r > B1.SIDE_LOCK_M))
        self.side.copy_(torch.where(need, sgn(bearing_of(fo, me) >= 0.0), self.side))
        beta = interp(B1.BETA_RANGE_M, self.beta, r)
        h_in = clip((lead * DEG - self.side * beta) * self.gain, -B1.D_HEADING_MAX, B1.D_HEADING_MAX)
        v_in = torch.where(v_kt < self.v_in, B1.D_SPEED_MAX, -B1.D_SPEED_MAX).to(F64)

        self.out[:, 0].copy_(torch.where(passed, h_out, h_in))
        self.out[:, 1].copy_(torch.where(passed, v_out, v_in))
        return self.out


# =====================================================================================================================
# bt2
# =====================================================================================================================

#: 강하 값 표의 열 (`my_bt2.DIVE` 의 키)
PKEYS = ("v_in", "b_far", "r_far", "b_dive", "r_dive", "gain", "t_dive", "t_late", "t_min", "r_bottom",
         "v_lo", "v_hi", "phi_ret", "floor", "floor_tgt", "m_span", "k_h", "tau", "w_h", "v0")
PKEYS = PKEYS + ("kv", "q_max", "band", "v_lead")          # v4 피치 조절 (`my_bt4.DIVE`)
#: 원본 DIVE 에 없는 키의 값 (v2 · v3 는 피치 조절이 없다 -- kv 0)
PDEFAULT = {"kv": 0.0, "q_max": 13.5, "band": 3.0, "v_lead": 0.0}
_PK = {k: i for i, k in enumerate(PKEYS)}
# 전술 · 강하 접근 안의 단계 · 강하 조작 단계
T_OPEN, T_DIVE, T_LEVEL, T_EVADE = 0, 1, 2, 3
M_IN, M_DIVE, M_TRACK = 0, 1, 2
D_PRE, D_WIND, D_FLICK, D_PUSH, D_RETURN, D_DONE = 0, 1, 2, 3, 4, 5
def _knn_triton():
    """지문 표 k-NN Triton 커널 (지연 생성).  판(행)마다 프로그램 하나 -- **`due` 가 아닌 판은 곧바로 끝난다**.
    그래서 매 스텝 전 배치에 띄워도 비용은 실행 한 번이고, 실제 계산은 그 스텝에 부류를 가르는 판만 한다.
    거리는 float64 로 원본과 같은 식 (표 - 질의)^2 의 합, 가까운 K 개를 고른다 (같으면 앞 번호)."""
    import triton
    import triton.language as tl

    @triton.jit
    def kern(Q, X, DUE, OUT, N, D: tl.constexpr, DP: tl.constexpr, K: tl.constexpr, KP: tl.constexpr,
             BN: tl.constexpr):
        row = tl.program_id(0)
        if tl.load(DUE + row) == 0:
            return
        od = tl.arange(0, DP)
        q = tl.load(Q + row * D + od, mask=od < D, other=0.0)
        kk = tl.arange(0, KP)
        inf = float("inf")
        bd = tl.where(kk < K, inf, -inf).to(tl.float64)
        bi = tl.zeros((KP,), dtype=tl.int64)
        ar = tl.arange(0, BN)
        for start in range(0, N, BN):
            on = start + ar
            x = tl.load(X + on[:, None] * D + od[None, :], mask=(on[:, None] < N) & (od[None, :] < D), other=0.0)
            df = x - q[None, :]
            d = tl.sum(df * df, axis=1)
            d = tl.where(on < N, d, inf)
            for _j in tl.static_range(K):
                m = tl.min(d, axis=0)
                am = tl.argmin(d, axis=0)
                worst = tl.max(bd, axis=0)
                wi = tl.argmax(bd, axis=0)
                take = (m < worst) & (kk == wi)
                bd = tl.where(take, m, bd)
                bi = tl.where(take, (start + am).to(tl.int64), bi)
                d = tl.where(ar == am, inf, d)
        tl.store(OUT + row * K + kk, bi, mask=kk < K)
    return kern


_KERN = None


def _kern():
    global _KERN
    if _KERN is None:
        _KERN = _knn_triton()
    return _KERN


class _Knn:
    """지문 표 한 벌 -- 판마다 가까운 `k` 개의 라벨.  `due` 인 판만 새로 고르고 나머지는 지난 값 그대로 (안 쓴다)."""

    def __init__(self, X: torch.Tensor, y: torch.Tensor, k: int, n: int) -> None:
        self.X = X.contiguous()                               # (N, d) float64
        self.y = y
        self.k = int(k)
        self.idx = torch.zeros(n, self.k, dtype=torch.int64, device=X.device)
        self.cuda = X.device.type == "cuda"
        self.kern = _kern() if self.cuda else None

    def labels(self, q: torch.Tensor, due: torch.Tensor) -> torch.Tensor:
        """`(B, k)` 라벨 (가까운 순은 아니다 -- 다수결 · 평균만 쓴다)."""
        if self.cuda:
            import triton
            N, D = self.X.shape
            self.kern[(q.shape[0],)](q.contiguous(), self.X, due.to(torch.int8), self.idx, N, D=D,
                                 DP=triton.next_power_of_2(D), K=self.k, KP=triton.next_power_of_2(self.k),
                                 BN=64)
        else:
            d = ((self.X.unsqueeze(0) - q.unsqueeze(1)) ** 2).sum(2)                    # (B, N)
            o = torch.argsort(d, dim=1, stable=True)[:, :self.k]
            self.idx.copy_(torch.where(due.view(-1, 1), o, self.idx))
        return self.y[self.idx]


class BatchBT2(_Bot):
    """`my_bt2.RuleBT2` (전술 `auto`) 의 배치판."""

    name = "bt2"

    def __init__(self, n: int, device="cuda", table=None, mod=None, forced: str = "auto") -> None:
        """`mod` -- CPU 원본 모듈 (`my_bt2` 기본 · `my_bt3` · `my_bt4`), `forced` -- 원본의 `tactic` ("auto" 면 지문으로 고름)."""
        self.M = B2 if mod is None else mod
        self.forced = str(forced)
        table = self.M.TABLE if table is None else table
        self.n, self.device = int(n), torch.device(device)
        dev = self.device
        z = lambda dt=F64: torch.zeros(self.n, dtype=dt, device=dev)       # noqa: E731
        # 강하 값 표 -- 부류 번호마다 한 줄 (수평 접근 자리는 DIVE: 원본도 `self.P` 를 안 바꾼다)
        rows = []
        for c in range(len(self.M.PROFILES)):
            p = self.M.PROFILES[c][1] or self.M.DIVE
            rows.append([float(p.get(k, PDEFAULT.get(k, 0.0))) for k in PKEYS])
        self.ptab = torch.tensor(rows, dtype=F64, device=dev)
        # 지문 표 (`Fingerprints` 와 같은 전처리)
        t = self.M.Fingerprints(table).t
        self.W1 = torch.tensor(t["W1"], dtype=F64, device=dev)
        self.knn1 = _Knn(torch.tensor(t["X1w"], dtype=F64, device=dev),
                         torch.tensor(t["y1"].astype("int64"), device=dev), self.M.K_FIRST, self.n)
        self.sd2 = torch.tensor(t["sd2"], dtype=F64, device=dev)
        self.knn2 = _Knn(torch.tensor(t["X2s"], dtype=F64, device=dev),
                         torch.tensor(t["y2"], dtype=F64, device=dev), self.M.K_SECOND, self.n)
        self.n_cls = len(self.M.PROFILES)
        self.has_kv = any(float((self.M.PROFILES[c][1] or {}).get("kv", 0.0)) > 0.3 for c in range(self.n_cls))
        self.n_rows = int(self.M.T_RECHECK_S)
        # 상태
        self.tactic = z(torch.int64)
        self.pidx = z(torch.int64)
        self.side = z()
        self.passed = z(torch.bool)
        self.mode = z(torch.int64)
        self.dived = z(torch.bool)
        self.rechecked = z(torch.bool)
        self.fresh = z(torch.bool)
        self.s0, self.v0, self.lpsi, self.turned = z(), z(), z(), z()
        self.rows = torch.zeros(self.n, self.n_rows, 4, dtype=F64, device=dev)
        self.nrows = z(torch.int64)
        self.aim_set = z(torch.bool)
        self.aim = torch.zeros(self.n, 4, dtype=F64, device=dev)
        self.wside = z()
        self.d_s, self.d_phase, self.d_k, self.d_kh, self.d_over = (
            z(), z(torch.int64), z(torch.int64), z(torch.int64), z(torch.bool))
        self._ar = torch.arange(self.n_rows, device=dev)
        self._cls = torch.arange(self.n_cls, device=dev)
        self.out = torch.zeros(self.n, 2, dtype=torch.float32, device=dev)
        self.reset()
        self._setup()

    def reset(self, mask: torch.Tensor | None = None) -> None:
        """판이 새로 시작된 자리 (CPU `RuleBT2.reset`)."""
        m = torch.ones(self.n, dtype=torch.bool, device=self.device) if mask is None else mask

        def put(x, v):                     # 제자리 · 스칼라 값 (그래프 녹화 중 호스트 복사가 없게)
            x.masked_fill_(m.view(-1, *([1] * (x.dim() - 1))), v)
        for x, v in ((self.tactic, T_OPEN), (self.pidx, 0), (self.side, 0.0), (self.passed, False),
                     (self.mode, M_IN), (self.dived, False), (self.rechecked, False), (self.fresh, True),
                     (self.s0, 0.0), (self.v0, 0.0), (self.lpsi, 0.0), (self.turned, 0.0),
                     (self.rows, 0.0), (self.nrows, 0), (self.aim_set, False), (self.aim, 0.0),
                     (self.d_s, 0.0), (self.d_phase, D_PRE), (self.d_k, 0), (self.d_kh, 0),
                     (self.d_over, False), (self.wside, 1.0)):
            put(x, v)

    def _P(self, key: str) -> torch.Tensor:
        return self.ptab[self.pidx, _PK[key]]

    # --- 지문 ---------------------------------------------------------------------------------------------------
    def _first(self, due: torch.Tensor) -> torch.Tensor:
        x = self.rows[:, :int(self.M.T_CLASSIFY_S)].reshape(self.n, -1)
        lab = self.knn1.labels(x @ self.W1, due)                          # (B, 3)
        votes = (lab.unsqueeze(-1) == self._cls).sum(1)                   # (B, C)  (one_hot 은 값 검사로 동기화한다)
        # bincount().argmax(): 표가 같으면 작은 번호
        score = votes * (self.n_cls + 1) - self._cls
        return score.argmax(1)

    def _second(self, due: torch.Tensor) -> torch.Tensor:
        x = self.rows.reshape(self.n, -1) / self.sd2
        return self.knn2.labels(x, due).mean(1) > self.M.WIN_SHARE

    # --- 한 스텝 --------------------------------------------------------------------------------------------------
    @torch.no_grad()
    def _act(self, own: torch.Tensor, foe: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        self.reset(k == 1)
        me, fo = own.to(F64), foe.to(F64)
        k = k.to(torch.int64)
        t = k.to(F64) / 20.0
        FT, KT = self.M.FT, self.M.KT_TO_MS

        # --- 서두 기록 (`Opening.update`) ---
        v_foe = speed_kt(fo)
        init = self.fresh
        s0n = sgn(wrap(torch.atan2(me[:, X] - fo[:, X], me[:, Y] - fo[:, Y]) - fo[:, PSI]) >= 0.0)
        self.s0.copy_(torch.where(init, s0n, self.s0))
        self.v0.copy_(torch.where(init, v_foe, self.v0))
        self.lpsi.copy_(torch.where(init, fo[:, PSI], self.lpsi))
        self.fresh.fill_(False)
        self.turned.add_(wrap(fo[:, PSI] - self.lpsi))
        self.lpsi.copy_(fo[:, PSI])
        idx = torch.div(k, 20, rounding_mode="floor") - 1
        rec = (k % 20 == 0) & (idx == self.nrows) & (idx < self.n_rows)
        row = torch.stack((self.s0 * (self.turned * DEG), v_foe - self.v0, self.s0 * (fo[:, PHI] * DEG),
                           fo[:, H] / FT - 20000.0), 1)
        hit = rec.view(-1, 1, 1) & (self._ar.view(1, -1, 1) == idx.view(-1, 1, 1))
        self.rows.copy_(torch.where(hit, row.unsqueeze(1), self.rows))
        self.nrows.add_(rec.to(torch.int64))

        r, bearing, lead, r_dot = geometry(me, fo)
        v_kt = speed_kt(me)
        h_ft, hdot = me[:, H] / FT, me[:, VZ] / FT
        lead_d = lead * DEG

        # --- 3. 부류 가르기 ---
        cls_now = (self.tactic == T_OPEN) & (t >= self.M.T_CLASSIFY_S)
        if self.forced == "auto":
            ok8 = self.nrows >= int(self.M.T_CLASSIFY_S)
            c1 = torch.where(ok8, self._first(cls_now & ok8), torch.zeros_like(k))
        else:                                             # 원본 `_classify` 의 forced -- 서두 뒤 그 전술 하나
            c1 = torch.full_like(k, int(self.M.FORCED[self.forced]))
        lvl1 = self.M.FORCED["level"]
        sure = self.M.FORCED.get("level_sure", -1)        # v3 · v4: 수평 접근인데 20 초에 다시 견주지 않는 부류
        lvl = (c1 == lvl1) | (c1 == sure)
        self.tactic.copy_(torch.where(cls_now, torch.where(lvl, T_LEVEL, T_DIVE), self.tactic))
        self.pidx.copy_(torch.where(cls_now & ~lvl, c1, self.pidx))
        self.rechecked.copy_(self.rechecked | (cls_now & (c1 == sure)))
        rc = (self.tactic == T_LEVEL) & ~self.rechecked & (t >= self.M.T_RECHECK_S)
        if self.forced != "auto":                         # 원본: 다시 견주기는 auto 일 때만
            rc = rc & False
        self.rechecked.copy_(self.rechecked | rc)
        far = rc & (r > self.M.FAMILY_MAX_M)
        self.tactic.copy_(torch.where(far, T_DIVE, self.tactic))
        self.side.copy_(torch.where(far, 0.0, self.side))
        due2 = rc & ~far & (self.nrows >= self.n_rows)
        ev = due2 & ~self._second(due2)
        self.tactic.copy_(torch.where(ev, T_EVADE, self.tactic))

        self.passed.copy_(self.passed | ((r < self.M.PASS_RANGE_M) & (r_dot > 0.0)))
        tac, passed = self.tactic, self.passed

        # --- 1. 이탈 -> 다시 붙기 (12-01, `my_bt2.RE_GAIN` 주석 -- 전에는 상대를 꼬리에 두고 곧게 달아났다) ---
        b_out = passed | (tac == T_EVADE)
        h = or_hold(clip(lead_d * self.M.RE_GAIN, -self.M.D_HEADING_MAX, self.M.D_HEADING_MAX), self.M.HOLD)
        v = torch.where(v_kt < self.M.RE_V_KT, self.M.D_SPEED_MAX, -self.M.D_SPEED_MAX).to(F64)

        need = ~b_out & ((self.side == 0.0) | ((r > self.M.SIDE_LOCK_M) & (tac == T_LEVEL)))
        self.side.copy_(torch.where(need, sgn(bearing_of(fo, me) >= 0.0), self.side))
        side = self.side

        # --- 2. 서두 ---
        b_open = ~b_out & (tac == T_OPEN)
        h = torch.where(b_open, clip((lead_d - side * self.M.OPEN_BETA_DEG) * self.M.OPEN_GAIN,
                                     -self.M.D_HEADING_MAX, self.M.D_HEADING_MAX), h)
        v = torch.where(b_open, torch.where(v_kt < self.M.OPEN_V_KT, self.M.D_SPEED_MAX, -self.M.D_SPEED_MAX).to(F64), v)

        # --- 5. 수평 접근 ---
        b_lvl = ~b_out & (tac == T_LEVEL)
        e_l = lead_d - side * interp(self.M.LEVEL_RANGE_M, self.M.LEVEL_BETA_DEG, r)
        h = torch.where(b_lvl, clip(e_l * self.M.LEVEL_GAIN, -self.M.D_HEADING_MAX, self.M.D_HEADING_MAX), h)
        v = torch.where(b_lvl, torch.where(v_kt < self.M.LEVEL_V_KT, self.M.D_SPEED_MAX, -self.M.D_SPEED_MAX).to(F64), v)

        # --- 4. 강하 접근 ---
        b_dv = ~b_out & (tac == T_DIVE)
        P = self._P
        m_in = b_dv & (self.mode == M_IN)
        t_go = (r - P("r_bottom")) / torch.clamp(-r_dot, min=150.0)
        s = sgn(lead >= 0.0)
        v_ok = (P("v_lo") <= v_kt) & (v_kt <= P("v_hi") + clip((t - 14.0) * 2.5, 0.0, 12.0))
        bank_ok = me[:, PHI] * DEG * s > -15.0
        enter = (m_in & ~self.dived & (r_dot < 0.0) & (t >= P("t_min")) & v_ok & bank_ok
                 & (P("t_dive") - P("t_late") <= t_go) & (t_go <= P("t_dive")))
        beta = interp2(P("r_dive"), P("r_far"), P("b_dive"), P("b_far"), r)
        cmd = clip((lead_d - side * beta) * P("gain"), -self.M.D_HEADING_MAX, self.M.D_HEADING_MAX)
        cmd = torch.where(~self.dived & (t_go < P("t_dive") + 2.0) & (cmd * s < -1.0), -1.0 * s, cmd)
        app = m_in & ~enter
        h = torch.where(app, cmd, h)
        v = torch.where(app, torch.where(v_kt < P("v_in"), self.M.D_SPEED_MAX, -self.M.D_SPEED_MAX).to(F64), v)
        # 강하 시작 -- 같은 스텝에 조작 첫 걸음까지 간다 (원본도 `mode = DIVE` 뒤 아래로 흘러간다)
        self.mode.copy_(torch.where(enter, M_DIVE, self.mode))
        self.d_s.copy_(torch.where(enter, s, self.d_s))
        self.d_phase.copy_(torch.where(enter, D_PRE, self.d_phase))
        self.d_k.copy_(torch.where(enter, 0, self.d_k))
        self.d_kh.copy_(torch.where(enter, 0, self.d_kh))
        self.d_over.copy_(self.d_over & ~enter)
        m_dv = b_dv & (self.mode == M_DIVE)
        cmd_d, run = self._dive_step(me, m_dv, P("phi_ret"), P("floor"))
        go = m_dv & run
        h = torch.where(go, cmd_d, h)
        v = torch.where(go, torch.full_like(v, self.M.D_SPEED_MAX), v)
        fin = m_dv & ~run
        self.dived.copy_(self.dived | fin)
        self.mode.copy_(torch.where(fin, M_TRACK, self.mode))
        # TRACK -- 3 차원 조준
        m_tr = b_dv & (self.mode == M_TRACK)
        bottom = B2_predicted_bottom(h_ft, hdot, me[:, PHI] * DEG, t)
        cap = self.M.BANK_MAX_DEG * clip((bottom - P("floor_tgt")) / P("m_span"), 0.0, 1.0)
        cap = torch.where((h_ft > 19700.0) & (hdot > -50.0), self.M.BANK_MAX_DEG, cap)
        bank_cmd = self._aim_bank(me, fo, m_tr, cap)
        h = torch.where(m_tr, or_hold(bank_cmd / 20.0, self.M.HOLD), h)
        v = torch.where(m_tr, torch.full_like(v, self.M.D_SPEED_MAX), v)

        # --- 0. 안전 (강하 조작 중은 뺀다) ---
        bank = me[:, PHI] * DEG
        roll = bank.abs() > self.M.ROLLOVER_DEG
        not_dv = self.mode != M_DIVE
        h = torch.where(not_dv & roll, sgn(bank > 0.0) * self.M.D_HEADING_MAX, h)
        b2 = B2_predicted_bottom(h_ft, hdot, bank, t)
        g = not_dv & ~roll & (self.mode != M_TRACK) & (b2 < self.M.GUARD_ALT_FT) & (hdot < 0.0)
        capg = 3.9 * clip((b2 - self.M.GUARD_FLOOR_FT) / (self.M.GUARD_ALT_FT - self.M.GUARD_FLOOR_FT), 0.0, 1.0)
        h = torch.where(g, or_hold(clip(h, -capg, capg), self.M.HOLD), h)

        self.out[:, 0].copy_(h)
        self.out[:, 1].copy_(v)
        return self.out

    def _dive_step(self, me, m: torch.Tensor, phi_ret: torch.Tensor, floor: torch.Tensor):
        """`Dive.step` -- (기수 델타, 진행 중인가).  상태는 `m` 인 판만 바꾼다."""
        D = self.M.Dive
        ds = self.d_s
        phi = me[:, PHI] * DEG * ds
        h_ft, hdot = me[:, H] / self.M.FT, me[:, VZ] / self.M.FT
        dk = self.d_k + 1
        turn, back = self.M.D_HEADING_MAX * ds, -self.M.D_HEADING_MAX * ds
        ph, kh, over = self.d_phase, self.d_kh, self.d_over
        new_ph, new_k, new_kh, new_over = ph.clone(), dk.clone(), kh.clone(), over.clone()
        out = turn.clone()
        run = torch.ones_like(m)
        # PRE
        p = ph == D_PRE
        kh_p = torch.where(phi >= 76.0, kh + 1, kh)
        go = p & ((kh_p >= D.HOLD_S * 20) | (dk > 80))
        new_kh = torch.where(p, kh_p, new_kh)
        new_ph = torch.where(go, D_WIND, new_ph)
        new_k = torch.where(go, 0, new_k)
        # WIND
        w = ph == D_WIND
        wgo = w & (phi <= D.PHI_WIND)
        new_ph = torch.where(wgo, D_FLICK, new_ph)
        new_k = torch.where(wgo, 0, new_k)
        wfail = w & ~wgo & (dk > 50)
        out = torch.where(w & ~wgo & ~wfail, back, out)
        run = run & ~wfail
        # FLICK
        f = ph == D_FLICK
        fgo = f & (phi > D.PHI_PUSH)
        new_ph = torch.where(fgo, D_PUSH, new_ph)
        new_k = torch.where(fgo, 0, new_k)
        out = torch.where(fgo, back, out)
        run = run & ~(f & ~fgo & (dk > 40))
        # PUSH
        u = ph == D_PUSH
        ov = over | (phi > D.PHI_OVER)
        new_over = torch.where(u, ov, new_over)
        ufail = u & ~ov & (dk > 14)
        run = run & ~ufail
        hd = hdot
        bot = torch.where(hd >= 0.0, h_ft, h_ft + hd * (0.35 + phi.abs() / 200.0) - hd * hd / 250.0)
        ret = u & ~ufail & ((ov & (phi >= phi_ret)) | (bot < floor))
        new_ph = torch.where(ret, D_RETURN, new_ph)
        new_k = torch.where(ret, 0, new_k)
        out = torch.where(u & ~ufail & ~ret, back, out)
        # RETURN (88 도 위면 계속) / 그 밖 -> DONE
        keep = (ph == D_RETURN) & (phi > D.PHI_DONE)
        done = ((ph == D_RETURN) & ~keep) | (ph == D_DONE)
        new_ph = torch.where(done, D_DONE, new_ph)
        run = run & ~done
        self.d_phase.copy_(torch.where(m, new_ph, ph))
        self.d_k.copy_(torch.where(m, new_k, self.d_k))
        self.d_kh.copy_(torch.where(m, new_kh, kh))
        self.d_over.copy_(torch.where(m, new_over, over))
        return out, run

    def _aim_bank(self, me, fo, m: torch.Tensor, cap: torch.Tensor) -> torch.Tensor:
        """`RuleBT2._aim_bank` -- 조준 상태는 `m` 인 판만 바꾼다."""
        P = self._P
        dx, dy, dz = fo[:, X] - me[:, X], fo[:, Y] - me[:, Y], fo[:, H] - me[:, H]
        tof = torch.sqrt(dx * dx + dy * dy + dz * dz) / self.M.MUZZLE_MS
        ax = dx + (fo[:, VX] - me[:, VX]) * tof
        ay = dy + (fo[:, VY] - me[:, VY]) * tof
        az = dz + (fo[:, VZ] - me[:, VZ]) * tof
        e_h = wrap(torch.atan2(ax, ay) - me[:, PSI]) * DEG
        e_v = (torch.atan2(az, torch.hypot(ax, ay)) - torch.atan(torch.sin(me[:, THETA]))) * DEG
        a = self.aim
        init = ~self.aim_set
        a0 = torch.where(init, e_h, a[:, 0])
        a1 = torch.where(init, e_v, a[:, 1])
        a2 = torch.where(init, 0.0, a[:, 2])
        a3 = torch.where(init, 0.0, a[:, 3])
        a2 = 0.6 * a2 + 0.4 * clip((e_h - a0) * 20.0, -60.0, 60.0)
        a3 = 0.6 * a3 + 0.4 * clip((e_v - a1) * 20.0, -60.0, 60.0)
        ahead_h, ahead_v = e_h + P("tau") * a2, e_v + P("tau") * a3
        bank = torch.clamp(P("k_h") * ahead_h.abs(), max=self.M.BANK_MAX_DEG)
        up = ahead_v - P("v0")
        bank = torch.where(up > 0.0, torch.minimum(bank, torch.atan2(ahead_h.abs() * P("w_h"), up) * DEG), bank)
        res = sgn(ahead_h >= 0.0) * torch.minimum(bank, cap)
        if self.has_kv:
            # v4 피치 조절 (`RuleBT4._aim_bank` 의 kv 갈래) -- 올리고 싶은 만큼만 날개를 펴고 나머지는 뱅크를 세운다
            kvb = (P("kv") > 0.3) & (me[:, H] / self.M.FT < 19900.0)
            q = clip(P("kv") * (ahead_v - P("v_lead")), 0.0, P("q_max"))
            bank_v = torch.acos(q / P("q_max")) * DEG
            flip = (ahead_h.abs() > P("band")) | (self.wside == 0.0)
            ws = torch.where(flip, sgn(ahead_h >= 0.0), self.wside)
            same = (ahead_h >= 0.0) == (ws > 0.0)
            bm = float(self.M.BANK_MAX_DEG)
            bk = torch.where(same, torch.maximum(torch.clamp(bank_v, max=bm),
                                                 torch.clamp(P("k_h") * ahead_h.abs(), max=bm)),
                             torch.clamp(bank_v, max=bm))
            res = torch.where(kvb, ws * torch.minimum(bk, torch.clamp(cap, min=0.0)), res)
            self.wside.copy_(torch.where(m & kvb, ws, self.wside))
        new = torch.stack((e_h, e_v, a2, a3), 1)
        self.aim.copy_(torch.where(m.view(-1, 1), new, a))
        self.aim_set.copy_(self.aim_set | m)
        return res

    # --- 시험용 ------------------------------------------------------------------------------------------------
    def tactic_name(self) -> list[str]:
        """판마다 지금 전술 이름 (CPU `RuleBT2.tactic` 과 같은 말: None · dive · level · evade)."""
        names = {T_OPEN: None, T_DIVE: "dive", T_LEVEL: "level", T_EVADE: "evade"}
        return [names[int(x)] for x in self.tactic.tolist()]


def B2_predicted_bottom(h_ft, hdot, bank_deg, t):
    """`my_bt2.predicted_bottom_ft` 의 배치판."""
    late = 1.0 + B2.LATE_GAIN * torch.clamp(t - B2.LATE_FROM_S, min=0.0)
    loss = torch.where(hdot >= 0.0, torch.zeros_like(hdot),
                       torch.clamp(0.0096 * hdot * hdot - 0.16 * hdot.abs(), min=0.0))
    return h_ft - loss * late - torch.clamp(hdot, max=0.0).abs() * bank_deg.abs() / 200.0


# =====================================================================================================================
# 교수님 봇 넷 -- pursuit · lead · circler · evader (`aircombat_gym.wvr.baselines`)
# =====================================================================================================================

#: 교수님 봇 (`templates/project_wvr` 의 scripted pilot 중 ace 를 뺀 넷 -- ace 는 `--ace-seats` 가 따로 앉힌다)
PROF = ("pursuit", "lead", "circler", "evader")


def _hash_u(ctr: torch.Tensor, idx: torch.Tensor, salt: int) -> torch.Tensor:
    """(n,) float32 [0, 1) -- 판 번호 · 스텝 계수로 만든 정수 해시 (CUDA 그래프 안에서도 도는 난수 -- 생성기 상태가 없다).
    곱하는 수를 2^31 아래로 두어 int64 곱이 넘치지 않는다."""
    x = ((ctr & 0xFFFFFFFF) * 0x4F1BBCDD + idx * 0x2545F491 + salt) & 0xFFFFFFFF
    x = x ^ (x >> 16)
    x = (x * 0x7FEB352D) & 0xFFFFFFFF
    x = x ^ (x >> 15)
    x = (x * 0x5BD1E995) & 0xFFFFFFFF
    x = x ^ (x >> 16)
    return (x >> 8).to(torch.float32) * (1.0 / 16777216.0)


class BatchProf(_Bot):
    """교수님 봇 하나 (`baselines.Pursuit` · `Lead` · `Circler` · `Evader`) 의 배치판 -- 계산은 `gpu/league_bots.py` 의 것
    (원본과 대조된 식, `league_bots --verify`) 을 그대로 부른다.  출력 `(n, 3)` = (기수 deg, 속도 kt, 고도 ft) --
    원본 봇의 3-튜플은 `TaskEnv.decode` 를 안 거치므로 고도 채널도 쓴다 (`combat.ace_deltas` 와 같다).

    상태가 있는 둘: circler (누산기 · 판마다 선회율 U(1, 5) deg/s 에 무작위 부호 -- 학습 환경 `my_env_config.Task._foe_for`
    와 같다.  교수님 `arena.py` 는 +4 deg/s 하나라 그 경우를 포함한다), evader (브레이크 · 회복 · 방향, 판마다 난수).
    난수는 `_hash_u` (그래프 안전).  `k == 1` 인 판은 상태를 처음으로 (`BatchBT` 와 같은 약속).
    `force` 를 주면 (대조 도구) evader 의 난수 대신 그 값 -- `(dur 스텝 (n,) int32, side (n,) float32)`."""

    def __init__(self, name: str, n: int, device="cuda") -> None:
        if name not in PROF:
            raise ValueError(f"교수님 봇 {name!r} 없음 -- {PROF}")
        self.name = name
        self.n, self.device = int(n), torch.device(device)
        t = dict(device=self.device)
        self.ctr = torch.zeros(self.n, dtype=torch.int64, **t)
        self.idx = torch.arange(self.n, dtype=torch.int64, **t)
        self.salt = {"pursuit": 11, "lead": 23, "circler": 37, "evader": 41}[name]
        # circler 누산은 float64 (원본은 파이썬 float -- float32 로 0.2 를 150 번 더하면 30 을 한 스텝 먼저 넘는다)
        self.carry = torch.zeros(self.n, dtype=F64, **t)
        self.rate = torch.ones(self.n, dtype=F64, **t)
        self.breaking = torch.zeros(self.n, dtype=torch.int32, **t)
        self.cooldown = torch.zeros(self.n, dtype=torch.int32, **t)
        self.side = torch.ones(self.n, dtype=torch.float32, **t)
        self.out = torch.zeros(self.n, 3, dtype=torch.float32, **t)
        self.force = None
        self.fixed_rate = None          # 대조 도구: circler 선회율 고정 (교수님 arena 는 4.0)
        # 컴파일하지 않는다 -- 커널 수십 개라 롤아웃 그래프 안에서는 eager 와 값이 같고, 학습 중 켜기 (live.json) 로
        # 구간 크기가 바뀔 때마다 30 초씩 컴파일하며 멈추지 않게
        self._fn = self._act

    def reset(self, mask: torch.Tensor | None = None) -> None:
        import league_bots as LB
        m = torch.ones(self.n, dtype=torch.bool, device=self.device) if mask is None else mask
        u = _hash_u(self.ctr, self.idx, self.salt)
        u2 = _hash_u(self.ctr, self.idx, self.salt + 1000)
        lo, hi = LB.CIRCLER_RATE
        rate = ((lo + (hi - lo) * u) * torch.where(u2 < 0.5, -1.0, 1.0)).to(F64)
        if self.fixed_rate is not None:
            rate = torch.full_like(rate, float(self.fixed_rate))
        self.carry.copy_(torch.where(m, 0.0, self.carry))
        self.rate.copy_(torch.where(m, rate, self.rate))
        self.breaking.copy_(torch.where(m, 0, self.breaking))
        self.cooldown.copy_(torch.where(m, 0, self.cooldown))
        self.side.copy_(torch.where(m, 1.0, self.side))

    @torch.no_grad()
    def _act(self, own: torch.Tensor, foe: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        import combat as C
        import league_bots as LB
        self.ctr.add_(1)
        self.reset(k == 1)
        S = torch.stack((foe, own), 1)                      # 봇 = 좌석 1 (league_bots 의 seat=1)
        eng = C.look_batch(S)
        if self.name == "pursuit":
            d = LB.pursuit_deltas(S, eng)[:, 1]
        elif self.name == "lead":
            d = LB.lead_deltas(S, eng)[:, 1]
        elif self.name == "circler":
            self.carry.add_(self.rate / C.DECISION_HZ)
            fire = self.carry.abs() >= abs(LB.TURN)
            step = torch.sign(self.rate) * LB.TURN
            self.carry.copy_(torch.where(fire, self.carry - step, self.carry))
            turn = torch.where(fire, step, torch.zeros_like(step))
            turn = turn.to(torch.float32)
            z = torch.zeros_like(turn)
            d = torch.stack((turn, z, z), -1)
        else:                                               # evader -- `league_bots.BotBank._evader` 와 같은 3 상태
            r, aa = eng["r"][:, 1], eng["aa"][:, 1]
            threatened = (r < LB.EV_THREAT_R) & (aa > LB.EV_THREAT_AA)
            brk, cool = self.breaking > 0, self.cooldown > 0
            start = (~brk) & (~cool) & threatened
            if self.force is None:
                u = _hash_u(self.ctr, self.idx, self.salt + 2000)
                dur = (C.DECISION_HZ * (LB.EV_BREAK_LO_S + (LB.EV_BREAK_HI_S - LB.EV_BREAK_LO_S) * u)).to(torch.int32)
                newside = torch.where(_hash_u(self.ctr, self.idx, self.salt + 3000) < 0.5, 1.0, -1.0)
            else:
                dur, newside = self.force
            self.side.copy_(torch.where(start, newside, self.side))
            self.breaking.copy_(torch.where(brk, self.breaking - 1, torch.where(start, dur, self.breaking)))
            rec = int(C.DECISION_HZ * LB.EV_RECOVER_S)
            self.cooldown.copy_(torch.where(brk, self.cooldown,
                                            torch.where(start, rec, torch.where(cool, self.cooldown - 1, self.cooldown))))
            turning = brk | start
            turn = torch.where(turning, self.side * LB.TURN, torch.zeros_like(self.side))
            run = torch.where(LB.speed_kt(S)[:, 1] < LB.CORNER_KT, LB.DV, 0.0)
            dv = torch.where(turning, 0.0, run)
            d = torch.stack((turn, dv, torch.zeros_like(turn)), -1)
        self.out.copy_(d)
        return self.out



# =====================================================================================================================
# bt5 (12-02 새 대회 규칙 -- `my_bt5.RuleBT5`)
# =====================================================================================================================

def _interp2t(x0, x1, y0, y1, x: torch.Tensor) -> torch.Tensor:
    """`my_bt5._interp2` -- y0 · y1 는 수나 텐서."""
    seg = y0 + (y1 - y0) * ((x - x0) / (x1 - x0))
    return torch.where(x <= x0, y0 + 0.0 * x, torch.where(x >= x1, y1 + 0.0 * x, seg))


def _interp3t(x0, x1, x2, y0, y1, y2, x: torch.Tensor) -> torch.Tensor:
    """`my_bt5._interp3`."""
    a = y0 + (y1 - y0) * ((x - x0) / (x1 - x0))
    b = y1 + (y2 - y1) * ((x - x1) / (x2 - x1))
    out = torch.where(x <= x1, a, b)
    out = torch.where(x >= x2, torch.full_like(x, y2), out)
    return torch.where(x <= x0, torch.full_like(x, y0), out)


class BatchBT5(_Bot):
    """`my_bt5.RuleBT5` 의 배치판 -- 같은 수식 · 같은 상수 (`my_bt5` 에서 읽는다).  기하는 엔진 `combat.look_batch`
    (교수님 `look` 배치판 = 대회 환경이 봇에게 주는 `info` 와 같은 값)."""

    name = "bt5"

    def __init__(self, n: int, device="cuda") -> None:
        import my_bt5 as M
        import combat as C
        self.M, self.C = M, C
        self.n, self.device = int(n), torch.device(device)
        z = lambda dt=F64: torch.zeros(self.n, dtype=dt, device=self.device)    # noqa: E731
        self.step = z(torch.int64)
        self.flee_run, self.flee_gap, self.flee_ok_t = z(), z(), z()
        self.flee_rec = z(torch.bool)
        self.def_active = z(torch.bool)
        self.def_timer, self.def_side, self.merge_side, self.prev_lead = z(), z(), z(), z()
        self.mode = z(torch.int64)
        self.out = torch.zeros(self.n, 2, dtype=torch.float32, device=self.device)
        self._setup()

    def reset(self, mask: torch.Tensor | None = None) -> None:
        f = [self.step, self.flee_run, self.flee_gap, self.flee_ok_t, self.flee_rec, self.def_active,
             self.def_timer, self.def_side, self.merge_side, self.prev_lead]
        if mask is None:
            for t in f:
                t.zero_()
            self.mode.fill_(self.M.M_TURN)
            return
        for t in f:
            t.copy_(torch.where(mask, torch.zeros_like(t), t))
        self.mode.copy_(torch.where(mask, self.M.M_TURN, self.mode))

    @torch.no_grad()
    def _act(self, own: torch.Tensor, foe: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        M = self.M
        self.reset(k == 1)
        me, fo = own.to(F64), foe.to(F64)
        e = self.C.look_batch(torch.stack((me, fo), 1), M.WEZ_ATA_DEG)
        ata, ata_signed, lead_signed, aa = e["ata"][:, 0], e["ata_signed"][:, 0], e["lead_signed"][:, 0], e["aa"][:, 0]
        r, r_dot = e["r"][:, 0], e["r_dot"][:, 0]
        opp_in_wez = e["in_wez"][:, 1]
        own_speed, opp_speed = speed_kt(me), speed_kt(fo)
        own_alt = me[:, H] / M.FT
        dist_b = M.ARENA_R_M - torch.hypot(me[:, X], me[:, Y])
        bc = wrap(torch.atan2(-me[:, X], -me[:, Y]) - me[:, PSI])

        self.step.add_(1)
        first = self.step == 1
        dt = torch.where(first, 0.0, M.DT).to(F64)
        ata_deg, ata_s_deg, lead_deg, aa_deg = ata * DEG, ata_signed * DEG, lead_signed * DEG, aa * DEG

        # 0. 도주 시계 (교수님 `_flee_step` 과 같은 계수)
        flee_on = (r > M.FLEE_RANGE_M) & (r_dot > 0.0) & (ata > M.HALF_PI) & (aa > M.HALF_PI)
        pos = ~flee_on & (self.flee_run > 0.0)
        gap2 = self.flee_gap + dt
        expire = pos & (gap2 > M.FLEE_GRACE_S)
        run_on = self.flee_run + self.flee_gap + dt
        self.flee_run.copy_(torch.where(flee_on, run_on, torch.where(expire, 0.0, self.flee_run)))
        self.flee_gap.copy_(torch.where(flee_on, 0.0, torch.where(pos, torch.where(expire, 0.0, gap2), self.flee_gap)))
        self.flee_rec.copy_(self.flee_rec | (self.flee_run >= M.FLEE_TRIG_S))
        okc = self.flee_rec & ~flee_on & (ata_deg < M.FLEE_CLEAR_ATA_DEG)
        self.flee_ok_t.copy_(torch.where(okc, self.flee_ok_t + dt, 0.0))
        clr = self.flee_ok_t >= M.FLEE_CLEAR_S
        self.flee_rec.copy_(self.flee_rec & ~clr)
        self.flee_ok_t.copy_(torch.where(clr, 0.0, self.flee_ok_t))

        # 리드 각속도
        d_lead = torch.where(first, 0.0,
                             clip(wrap(lead_signed - self.prev_lead) * DEG * M.DECISION_HZ, -120.0, 120.0))
        self.prev_lead.copy_(lead_signed)

        # 1. 방어 상태 + 선회 방향 래치
        threat = ((r < M.DEF_ENTER_R) & (aa_deg > M.DEF_ENTER_AA) & (ata_deg > M.DEF_ENTER_ATA)) | (
            opp_in_wez & (aa_deg > M.DEF_WEZ_AA))
        keep = (r < M.DEF_EXIT_R) & (aa_deg > M.DEF_EXIT_AA) & (ata_deg > M.DEF_EXIT_ATA)
        dclear = (aa_deg < M.DEF_CLEAR_AA) | (ata_deg < M.DEF_CLEAR_ATA) | (r > M.DEF_CLEAR_R)
        enter = ~self.def_active & threat
        self.def_timer.copy_(torch.where(enter, M.DEF_MIN_S, torch.clamp(self.def_timer - dt, min=0.0)))
        self.def_active.copy_((enter | (self.def_active & (keep | (self.def_timer > 0.0)))) & ~dclear)
        near_180 = ata_s_deg.abs() > M.NEAR_180_DEG
        pick = torch.where(near_180 & (bc.abs() > 0.15), sgn(bc >= 0.0), sgn(ata_signed >= 0.0))
        upd = (self.def_side == 0.0) | (~self.def_active & ~enter & (ata_deg < M.REAR_LATCH_DEG))
        self.def_side.copy_(torch.where(upd, pick, self.def_side))

        # 4. 교차 쪽 래치
        mupd = (self.merge_side == 0.0) | (r > M.MERGE_UNLOCK_R)
        self.merge_side.copy_(torch.where(mupd, sgn(ata_signed >= 0.0), self.merge_side))

        D = M.D_HEADING_MAX
        cl = lambda v: clip(v, -D, D)                                       # noqa: E731
        side_now = sgn(ata_signed >= 0.0)
        # 가지별 (기수, 목표 속도)
        h_b = or_hold(cl(bc * DEG * M.TURN_GAIN), M.HOLD)
        h_f = torch.where(ata_deg > M.REAR_LATCH_DEG, self.def_side, side_now) * D
        h_d = self.def_side * D
        over = (r < M.DEF_OVERSHOOT_R) & (r_dot < M.DEF_OVERSHOOT_RDOT) & (aa_deg > M.DEF_OVERSHOOT_AA)
        v_d = torch.where(over, M.V_DEF_BRAKE_KT, M.V_DEF_KT).to(F64)
        h_s = or_hold(cl((lead_deg + M.TRACK_TAU * d_lead) * M.TRACK_GAIN), M.HOLD)
        vb = opp_speed + (r - M.SADDLE_R_TGT) * M.SADDLE_K_R
        vb = torch.where((r > M.SADDLE_PUSH_R) & (r_dot > M.SADDLE_PUSH_RDOT),
                         torch.maximum(vb, opp_speed + M.SADDLE_PUSH_DV), vb)
        hard = (lead_deg.abs() > M.SADDLE_TURN_LEAD) | (aa_deg > M.SADDLE_TURN_AA)
        v_hi = torch.where(hard, M.V_SADDLE_TURN_MAX, M.V_SADDLE_MAX).to(F64)
        close = (r < M.SADDLE_BRAKE_R) & (r_dot < M.SADDLE_BRAKE_RDOT)
        v_s = torch.where(close, M.V_MIN_SADDLE_KT,
                          torch.minimum(torch.clamp(vb, min=M.V_MIN_SADDLE_KT), v_hi))
        h_c = or_hold(cl(lead_deg * M.PURSUIT_GAIN), M.HOLD)
        turning = (aa_deg > M.CHASE_TURN_AA) | (lead_deg.abs() > M.CHASE_TURN_LEAD)
        v_near = clip(opp_speed + M.CHASE_CLOSE_DV, M.V_CORNER_KT, M.V_CHASE_KT)
        v_c = torch.where(turning, torch.where(r > M.CHASE_CORNER_R, M.V_CHASE_TURN_KT, M.V_CORNER_KT).to(F64),
                          _interp2t(M.SADDLE_R_MAX, M.CHASE_FAST_R, v_near, M.V_CHASE_KT, r))
        beta = _interp3t(M.MERGE_LEAD_R, M.MERGE_R_MID, M.MERGE_R_FAR, M.BETA_LEAD, M.BETA_MID, M.BETA_FAR, r)
        h_m = or_hold(cl((lead_deg - self.merge_side * beta) * M.MERGE_GAIN), M.HOLD)
        v_m = torch.where(r > M.MERGE_SPEED_R, M.V_APPROACH_KT, M.V_MERGE_KT).to(F64)
        h_t = torch.where(ata_deg > M.REAR_LATCH_DEG, self.def_side * D,
                          or_hold(cl(lead_deg * M.TURN_GAIN), M.HOLD))
        tight = (r < M.TIGHT_R) & (ata_deg > M.TIGHT_ATA) & (r_dot < M.TIGHT_RDOT)
        v_t = torch.where(tight, M.V_TIGHT_KT, M.V_CORNER_KT).to(F64)

        in_b = dist_b < M.BOUND_MARGIN_M
        in_f = self.flee_rec
        in_d = self.def_active
        in_s = (r <= M.SADDLE_R_MAX) & (aa_deg <= M.SADDLE_AA_MAX) & (ata_deg <= M.SADDLE_ATA_MAX)
        in_c = ((r > M.SADDLE_R_MAX) & (r <= M.CHASE_R_MAX) & (aa_deg <= M.CHASE_AA_MAX)
                & (ata_deg <= M.CHASE_ATA_MAX))
        in_m = (r > M.MERGE_LEAD_R) & (aa_deg > M.MERGE_AA_MIN)
        vc = torch.full_like(r, M.V_CORNER_KT)
        dh, vt, md = h_t, v_t, torch.full_like(self.mode, M.M_TURN)
        # 원본 if/elif 순서의 거꾸로 덮기 (마지막에 덮는 것이 가장 먼저 맞는 가지)
        for c, h_, v_, m_ in ((in_m, h_m, v_m, M.M_MERGE), (in_c, h_c, v_c, M.M_CHASE),
                              (in_s, h_s, v_s, M.M_SADDLE), (in_d, h_d, v_d, M.M_DEFEND),
                              (in_f, h_f, vc, M.M_FLEE), (in_b, h_b, vc, M.M_BOUNDARY)):
            dh, vt, md = torch.where(c, h_, dh), torch.where(c, v_, vt), torch.where(c, m_, md)
        self.mode.copy_(md)

        dv = or_hold(clip((vt - own_speed) * M.V_GAIN, -M.D_SPEED_MAX, M.D_SPEED_MAX), M.HOLD_V)
        lim = torch.full_like(r, D)
        lim = torch.where(own_alt < M.ALT_GUARD_LO,
                          torch.minimum(lim, _interp2t(M.ALT_GUARD_FLOOR, M.ALT_GUARD_LO, M.HOLD, D, own_alt)), lim)
        lim = torch.where(own_alt > M.ALT_GUARD_HI,
                          torch.minimum(lim, _interp2t(M.ALT_GUARD_HI, M.ALT_GUARD_CEIL, D, M.HOLD, own_alt)), lim)
        dh = or_hold(torch.maximum(torch.minimum(dh, lim), -lim), M.HOLD)
        self.out[:, 0].copy_(dh)
        self.out[:, 1].copy_(dv)
        return self.out


def make(name: str, n: int, device="cuda", warm: bool = True):
    """태그 -> 배치 봇.  cuda 면 `warm` 으로 컴파일까지 끝내 돌려준다 (처음 한 번 30 ~ 40 초, 같은 모양은 캐시)."""
    if name in PROF:
        return BatchProf(name, n, device)
    if name == "bt":
        b = BatchBT(n, device)
    elif name == "bt2":
        b = BatchBT2(n, device)
    elif name == "bt3":
        import my_bt3
        b = BatchBT2(n, device, mod=my_bt3, forced="auto")
        b.name = "bt3"
    elif name == "bt4":
        import my_bt4
        b = BatchBT2(n, device, mod=my_bt4, forced="hunt")
        b.name = "bt4"
    elif name == "bt5":
        b = BatchBT5(n, device)
    else:
        raise ValueError(f"스크립트 봇 {name!r} 없음 -- {NAMES}")
    if warm and b.device.type == "cuda" and COMPILE:
        b.warm()
    return b
