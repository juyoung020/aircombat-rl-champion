"""보상의 torch 배치판.  `student/my_reward.py` 의 `TERMS` 와 **수치가 같다**.

항은 넷이다 (정의·근거는 `my_reward.py` 머리말, 실측은 `docs/보상_방식.md`):

    damage_dealt      상대 HP 감소            damage_taken      -(내 HP 감소)
    potential_geom    gamma Phi_geom' - Phi_geom            (격추·피격·동시 스텝 Phi' = 0)
    potential_energy  gamma Phi_energy' - Phi_energy        (시간초과: `my_reward.TIMEOUT_TERMINAL`)

입력 계약 (`gpu/vec.py` 가 이렇게 부른다):

    S        (B, 2, 9)  서버 패킷 [x,y,h, phi,theta,psi, vx,vy,vz] -- 판의 **마지막 순간**
    health   (B, 2)     [내 체력, 상대 체력]  (갱신 **후**, 0 에서 잘림)
    track    (B, 2)     받기만 하고 안 쓴다 (호출 계약을 안 바꾸려고 남겨 둔다)
    outcome  (B,)       엔진 판정 코드.  KILL/DIED/MUTUAL 이면 흡수 상태라 Phi' = 0.
                        TIMEOUT 은 `my_reward.TIMEOUT_TERMINAL` 이면 똑같이 0, 아니면
                        잘림이라 Phi' 를 그대로 둔다 (`my_reward._ENDED`)

## 쓰는 법

    rw = BatchReward(B, device="cuda")
    rw.reset()                                   # 전부 새 판 -- 첫 스텝은 0
    total, terms = rw.step(S, health, track, outcome)     # (B,), {이름: (B,)}
    rw.prime(S, health, track, mask=done)        # 끝난 판만 prev 를 버린다

`prime` 은 이름만 남은 것이다 -- 과 같이 **판 첫 스텝은 0** 이라 리셋 상태를
prev 로 심지 않는다 (`reset(mask)` 와 같다).  `terms` 는 **가중치를 곱한** 값이고,
곱하기 전 값은 `step(..., raw=True)` 로 받는다 (그때 합계는 None).

## A1 / A2 와 거리

`combat.look_batch` 를 **그대로 부른다** -- 판정 코드를 옮겨 적지 않는다 (CLAUDE.md 3 절).
그 `ata[:, 0]` 이 내 ATA, `ata[:, 1]` 이 그가 나를 보는 ATA 이고, 둘 다 환경 무기 모형의
기수벡터 `(sin psi, cos psi, sin theta)` 로 잰 것이다.

## CUDA 그래프

지속 상태(`PREV` 넷, `has_prev`, `_total`, 가중치)는 **제자리로만** 갱신한다.  가중치는
(0 차원) 텐서라 `set_weights` / `refresh` 뒤에도 **다시 캡처할 필요가 없다** -- 그래프는
그 주소를 읽는다.  `obs_graph_test.py` 가 eager 와 비트 단위로 대조한다.
`step` 이 돌려주는 합계는 **주소 고정 내부 버퍼**다 -- 들고 있으려면 복사해라.
"""
from __future__ import annotations

import math
from types import SimpleNamespace
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

import my_reward as R  # noqa: E402  (상수·항 목록의 원본)
from gpu import combat as C  # noqa: E402

#: 판 결과 코드.  `outcome` 텐서를 만드는 **엔진(`combat.py`)에서 그대로 가져온다.**
#: 사본을 두지 않는다 (전에 사본이 엔진과 순서가 뒤집혀 있었다 -- `guards.py` [9]).
from gpu.combat import DIED, KILL, MUTUAL, OUTCOME_NAMES, TIMEOUT  # noqa: E402,F401
from gpu.combat import RUNNING as NONE  # noqa: E402

OUTCOMES = ("",) + OUTCOME_NAMES[1:]

#: 항 이름.  순서는 `my_reward.TERMS` 그대로다.
TERM_NAMES = tuple(R.TERMS)


def _load_plugin():
    """보상 플러그인 (`AIRCOMBAT_REWARD_PLUGIN` = .py 경로, 검증 상대 경쟁용).

    모듈은 `terms(ctx) -> (B,) 텐서` 를 준다 -- 가중치 곱하기 전 값이고, 항 이름은 `plugin`
    (가중치 파일에 `plugin: 1.0` 처럼 켠다).  `ctx` 는 S (B,2,9) · h (B,2) 체력 · outcome ·
    eng (`combat.look_batch`) · hp (직전 스텝 있음) · zero · prev_own_h · prev_opp_h · gamma ·
    state.  선택: `init(n, device, dtype) -> state`, `reset(state, keep)` (keep = 남는 판 1.0).
    CUDA 그래프 안에서 돈다 -- 텐서 연산만, `.item()` · 데이터에 따라 모양이 바뀌는 연산 ·
    상태 재대입 금지 (제자리 갱신만).
    """
    import os
    f = os.environ.get("AIRCOMBAT_REWARD_PLUGIN")
    if not f:
        return None
    import importlib.util
    spec = importlib.util.spec_from_file_location("reward_plugin", f)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    print(f"    보상 플러그인 -- {f}", flush=True)
    return mod


PLUGIN = _load_plugin()

DEG = 180.0 / math.pi


def assert_in_sync() -> None:
    """상수를 따로 들고 있지 않으므로 볼 것은 엔진 쪽 사본 셋뿐이다."""
    from my_observation import WEZ_R_MAX_M, WEZ_R_MIN_M
    assert (C.WEZ_R_MIN, C.WEZ_R_MAX) == (WEZ_R_MIN_M, WEZ_R_MAX_M), "WEZ drift"
    assert C.G == R.G0, "G drift"
    assert TERM_NAMES == tuple(R.TERMS)


def load_weights() -> dict[str, float]:
    """`my_reward.yaml` 을 원본과 **똑같은 경로·규칙으로** 읽는다."""
    return dict(R.RewardFunction().w)


def file_stamps(files) -> tuple:
    """파일들의 (경로, 크기, 수정 시각).  바뀌면 `refresh` 가 다시 읽는다."""
    out = []
    for f in files:
        try:
            st = Path(f).stat()
            out.append((str(f), st.st_size, st.st_mtime_ns))
        except OSError:
            out.append((str(f), None, None))
    return tuple(out)


def gamma() -> float:
    """`my_network.GAMMA` (지연 임포트 -- `my_reward._gamma` 와 같다)."""
    import my_network
    return float(my_network.GAMMA)


# ---------------------------------------------------------------- 포텐셜

def phi_geom(r, a1, a2):
    """`my_reward.phi_geom` 의 배치판.  r [m], a1/a2 [deg]."""
    d = (a2 - a1) / 90.0
    inner = ((r + (R.POT_R_OUT_M - 2.0 * R.POT_R_IN_M)) * R.AIM_W * d
             + (R.POT_R_OUT_M - R.POT_R_IN_M))
    mid = (R.POT_R_OUT_M - r) * (1.0 + R.AIM_W * d)
    out = R.POT_R_OUT_M - r
    return torch.where(r <= R.POT_R_IN_M, inner,
                       torch.where(r <= R.POT_R_OUT_M, mid, out))


def e_height(S):
    """(..., 9) -> 비에너지고도 [m].  `h + |v|^2 / 2g`."""
    v2 = (S[..., 6:9] * S[..., 6:9]).sum(-1)
    return S[..., 2] + v2 / (2.0 * R.G0)


def geometry(S, eng: dict | None = None) -> dict:
    """(B,2,9) -> 포텐셜이 읽는 기하 (좌석 0 시점).  `combat.look_batch` 를 그대로 쓴다.

    `eng` 는 **같은 S** 로 이미 낸 `look_batch` 결과 (엔진 스텝의 `info["eng"]`) -- 주면 다시 안
    잰다 (값이 같다: 같은 함수 · 같은 입력.  거리 · ATA 는 원뿔각 인자와 무관하다)."""
    g = C.look_batch(S) if eng is None else eng
    return dict(range=g["r"][:, 0], a1=g["ata"][:, 0] * DEG, a2=g["ata"][:, 1] * DEG)


def potentials(S, eng: dict | None = None) -> tuple:
    """(B,2,9) -> (Phi_geom (B,), Phi_energy (B,)).  `eng` 는 `geometry` 와 같다."""
    g = geometry(S, eng)
    eh = e_height(S)
    return phi_geom(g["range"], g["a1"], g["a2"]), eh[:, 0] - eh[:, 1]


# ---------------------------------------------------------------- 본체

class BatchReward:
    """B 개 판의 보상.  항 이름과 값이 원본 `my_reward.TERMS` 와 같다."""

    names = TERM_NAMES
    #: 직전 스텝 버퍼.  `data_ptr()` 이 불변이어야 한다 (`obs_graph_test.py` 가 본다).
    PREV = ("p_own_h", "p_opp_h", "p_geom", "p_energy", "t_step", "p_r", "p_psi", "run_t")
    STATE = PREV + ("has_prev", "_total")

    def __init__(self, n: int, device="cpu", dtype=torch.float32,
                 weights: dict | None = None, gamma_: float | None = None):
        self.n = int(n)
        self.device = torch.device(device)
        self.dtype = dtype
        #: PPO 할인율.  포텐셜 항이 쓰고, `vec.gamma` 도 여기서 읽는다.
        self.gamma = gamma() if gamma_ is None else float(gamma_)
        f = dict(device=self.device, dtype=dtype)
        z = lambda: torch.zeros(self.n, **f)            # noqa: E731
        self.p_own_h, self.p_opp_h = z(), z()
        self.p_geom, self.p_energy = z(), z()
        #: 판 시작 뒤 스텝 수 (`early_avoid` 항).  PREV 에 있어 판이 끝나면 0 으로.
        self.t_step = z()
        #: 도주 감점 (`flee`, 2026-11-26) -- 직전 거리 [m] · 직전 진행 방위 [rad] · 곧게 달아난 시간 [s].  PREV 라 판 끝에 0.
        self.p_r, self.p_psi, self.run_t = z(), z(), z()
        self.has_prev = torch.zeros(self.n, device=self.device, dtype=torch.bool)
        #: 이 스텝 학습자 속도 명령 [kt] (12-02) -- `GpuVec` 가 엔진 입력에서 `step` 전에 제자리로 쓴다.  플러그인이 `ctx.cmd` 로 읽는다
        self.cmd = z()
        self._total = z()                   # 주소 고정 출력 버퍼
        self._all = torch.ones(self.n, device=self.device, dtype=torch.bool)
        #: 항마다 0 차원 가중치 텐서.  값만 제자리로 바뀐다 (그래프가 주소를 읽는다).
        self._wt = {k: torch.zeros((), **f) for k in TERM_NAMES}
        self.w: dict[str, float] = {}
        self._mtimes = None
        self._pstate = (PLUGIN.init(self.n, self.device, dtype)
                        if PLUGIN is not None and hasattr(PLUGIN, "init") else None)
        #: 판 끝 표시 (`flee_win` · `small`, (n,) bool) -- 플러그인이 `judge_init` 을 주면 플러그인이 스텝마다 제자리로
        #: 쓴다 (그래프가 주소를 읽는다).  GPU 검증 (`val_gpu` · `val_cuda`) 의 채점이 읽는다.
        self.judge = (PLUGIN.judge_init(self.n, self.device)
                      if PLUGIN is not None and hasattr(PLUGIN, "judge_init") else None)
        self.set_weights(load_weights() if weights is None else weights)

    # -- 가중치 --------------------------------------------------------------

    def set_weights(self, w: dict) -> None:
        """가중치를 갈아 끼운다.  **제자리 대입**이라 그래프를 다시 뜰 필요가 없다.
        모르는 이름은 `ValueError` -- 오타가 조용히 0 으로 도는 것을 막는다."""
        bad = sorted(k for k in w if k not in TERM_NAMES)
        if bad:
            raise ValueError(f"모르는 보상 항 {bad} -- 쓸 수 있는 것은 {list(TERM_NAMES)}")
        self.w = {k: float(w.get(k, 0.0)) for k in TERM_NAMES}
        for k, t in self._wt.items():
            t.fill_(self.w[k])

    def refresh(self) -> list[str]:
        """`my_reward.yaml` 이 바뀌었으면 다시 읽는다 -- 롤아웃 경계(그래프 밖)에서 부른다.

        바뀐 항을 `"main.항 옛값->새값"` 으로 돌려준다.  파일이 깨졌거나 모르는 이름이
        있으면 `ValueError` -- 부르는 쪽(`train_gpu`)이 경고만 찍고 이전 가중치를 유지한다.
        """
        # 플러그인 항별 배수 (`refresh()` 가 있으면, 11-27 k66 목표 조정기 -- 항 끄고 켜기를 학습 중에)
        pch = list(PLUGIN.refresh() or []) if PLUGIN is not None and hasattr(PLUGIN, "refresh") else []
        return pch + self._refresh_yaml()

    def _refresh_yaml(self) -> list[str]:
        m = file_stamps(R.CONF_FILES)
        if m == self._mtimes:
            return []
        first = self._mtimes is None
        self._mtimes = m
        if first:
            return []
        w, unknown = R.read_weights()
        if unknown:
            raise ValueError(f"my_reward.yaml 에 모르는 항: {unknown}")
        before = dict(self.w)
        self.set_weights(w)
        return [f"main.{k} {before[k]:g}->{self.w[k]:g}" for k in TERM_NAMES
                if before[k] != self.w[k]]

    # -- 리셋 ---------------------------------------------------------------

    def reset(self, mask=None) -> None:
        """`mask` 인 판의 prev 를 버린다.  그 판의 다음 스텝은 모든 항이 0 이다.

        `.any()`·`nonzero()` 를 쓰지 않고, 상태를 **재대입하지 않는다** --
        둘 다 CUDA 그래프 캡처를 깨뜨린다.
        """
        m = self._all if mask is None else torch.as_tensor(
            mask, device=self.device, dtype=torch.bool).reshape(self.n)
        keep = (~m).to(self.dtype)
        for k in self.PREV:
            getattr(self, k).mul_(keep)
        self.has_prev.logical_and_(~m)
        if PLUGIN is not None and hasattr(PLUGIN, "reset"):
            PLUGIN.reset(self._pstate, keep)

    def prime(self, S=None, health=None, track=None, info=None, mask=None) -> None:
        """새 판 준비.  **판 첫 스텝은 0** 이라(과 같다) 리셋 상태를 심지 않고
        prev 만 버린다 -- `reset(mask)` 와 같다.  인자는 호출 계약 때문에 받는다."""
        self.reset(mask)

    # -- 한 스텝 ------------------------------------------------------------

    def raw_terms(self, S, health, outcome, eng=None, track=None):
        """가중치 곱하기 **전** 네 항과 이 스텝의 (Phi_geom, Phi_energy)."""
        S = torch.as_tensor(S, device=self.device, dtype=self.dtype).reshape(self.n, 2, 9)
        h = torch.as_tensor(health, device=self.device, dtype=self.dtype).reshape(self.n, 2)
        oc = torch.as_tensor(outcome, device=self.device).reshape(self.n)
        pg, pe = potentials(S, eng)
        ended = (oc == KILL) | (oc == DIED) | (oc == MUTUAL)
        if R.TIMEOUT_TERMINAL:
            ended = ended | (oc == TIMEOUT)
        zero = torch.zeros_like(pg)
        hp = self.has_prev
        one = torch.ones_like(pg)
        if eng is None:
            eng = C.look_batch(S)
        t = {
            # 승패 (`my_reward.win_loss`) -- 이기면 +1, 지면 -1, 동시 · 시간초과 0
            "win_loss": torch.where(oc == KILL, one, torch.where(oc == DIED, -one, zero)),
            # 결판 안 난 판 (동시 격추 · 체력 같은 시간초과) -1 (2026-11-20 착취자용)
            "draw": torch.where((oc == MUTUAL) | (oc == TIMEOUT), -one, zero),
            "damage_dealt": torch.where(hp, (self.p_opp_h - h[:, 1]).clamp(min=0.0), zero),
            "damage_taken": torch.where(hp, -(self.p_own_h - h[:, 0]).clamp(min=0.0), zero),
            "potential_geom": torch.where(
                hp, self.gamma * torch.where(ended, zero, pg) - self.p_geom, zero),
            "potential_energy": torch.where(
                hp, self.gamma * torch.where(ended, zero, pe) - self.p_energy, zero),
            # 스타일 항 (`my_reward` 의 같은 이름, 검증 상대 학습용)
            **self._style_terms(S, h, eng, hp, zero),
            "plugin": (zero if PLUGIN is None else PLUGIN.terms(SimpleNamespace(
                S=S, h=h, outcome=oc, eng=eng, hp=hp, zero=zero, prev_own_h=self.p_own_h,
                prev_opp_h=self.p_opp_h, gamma=self.gamma, state=self._pstate,
                judge=self.judge, cmd=self.cmd,
                # 사격 조준 유지 시간 [s] (B, 2) -- 이 스텝 갱신 전 값 (`GpuVec._track_before`), 없으면 None
                track=track))),
            # 고도 벌점 (`my_reward.alt_floor`).  S 의 고도는 m, 문턱은 ft.
            "alt_floor": torch.where(
                hp & (S[:, 0, 2] < R.ALT_PENALTY_FT * R.FT),
                -(1.0 + (R.ALT_PENALTY_FT - S[:, 0, 2] / R.FT) / 1000.0), zero),
        }
        return t, h, pg, pe

    def _style_terms(self, S, h, eng, hp, zero) -> dict:
        g = C.look_batch(S) if eng is None else eng
        rdot = g["r_dot"][:, 0]
        ahead = h[:, 0] > h[:, 1]
        v_kt = torch.sqrt((S[:, 0, 6:9] ** 2).sum(-1)) / 0.514444
        a1 = g["ata"][:, 0] / math.pi
        a2 = g["ata"][:, 1] / math.pi
        near = g["r"][:, 0] <= 4000.0
        # 도주 (`flee`): 본체 보상 판 10 의 r_run 과 같은 규칙.  상태는 제자리로만 고친다 (그래프 안전)
        r = g["r"][:, 0]
        psi = torch.atan2(S[:, 0, 6], S[:, 0, 7])
        seen = self.has_prev
        d_hd = torch.remainder(psi - self.p_psi + math.pi, 2.0 * math.pi).sub(math.pi).abs()
        running = seen & (g["ata"][:, 0] > math.radians(110.0)) & (r > 2000.0) & (r > self.p_r) & (d_hd < math.radians(6.0) * C.DT)
        run_t = torch.where(running, self.run_t + C.DT, (self.run_t - 2.0 * C.DT).clamp_min(0.0))
        flee = torch.where(hp & running, -((run_t - 8.0) / 4.0).clamp(0.0, 1.0), zero)
        self.run_t.copy_(run_t)
        self.p_r.copy_(r)
        self.p_psi.copy_(psi)
        # 고도 쌓기 (`zoom`, 2026-11-26): 상대 조준 원뿔 밖 (상대 ATA > 60 도) · 3 ~ 8 km 에서 20,000 ft 위에 있을수록 (+500 ft 에서 1)
        # 확 내려 슬라이드 (`slide`): 상대 원뿔 안 (상대 ATA < 60 도) · 6 km 안에서 하강률 / 50 ft/s x 선회율 / 10 도/초 (둘 다 0 ~ 1)
        alt_dev = S[:, 0, 2] / R.FT - 20000.0
        vz_ft = S[:, 0, 8] / R.FT
        tr_dps = d_hd / C.DT * (180.0 / math.pi) * seen.to(zero.dtype)
        out_cone = g["ata"][:, 1] > math.radians(60.0)
        zoom = torch.where(hp & out_cone & (r >= 3000.0) & (r <= 8000.0), (alt_dev / 500.0).clamp(0.0, 1.0), zero)
        slide = torch.where(hp & ~out_cone & (r <= 6000.0),
                            (-vz_ft / 50.0).clamp(0.0, 1.0) * (tr_dps / 10.0).clamp(0.0, 1.0), zero)
        return {
            "zoom": zoom,
            "slide": slide,
            "flee": flee,
            "run_ahead": torch.where(hp & ahead, rdot / 300.0, zero),
            "run_any": torch.where(hp, rdot / 300.0, zero),
            "safe": torch.where(hp & g["in_wez"][:, 1], -torch.ones_like(zero), zero),
            # 12-01 사용자: 혼자 사거리 +1 · 서로 사거리 -1 (`my_reward.wez_only` · `wez_both` 와 같은 식)
            # 12-02 새 대회 피해 (조준 x 후방): 나만 사거리 안이면 1 이 아니라 그 자리의 대회 초당 피해 (0 ~ 1) -- 원뿔 가장자리 · 옆 · 정면은 거의 0,
            # 꼬리 정중앙이 1.  옛 고정 0.33 피해에서는 사거리 안이 곧 같은 피해였다 (`my_reward.wez_only` 와 같은 식)
            "wez_only": torch.where(hp & g["in_wez"][:, 0] & ~g["in_wez"][:, 1],
                                    (1.0 - g["ata_lead"][:, 0] * (180.0 / math.pi) / C.WEZ_CONE_DEG).clamp_min(0.0)
                                    * (C.ASPECT_FLOOR + (1.0 - C.ASPECT_FLOOR) * torch.cos(g["aa"][:, 0]).clamp_min(0.0)), zero),
            "wez_both": torch.where(hp & g["in_wez"][:, 0] & g["in_wez"][:, 1], -torch.ones_like(zero), zero),
            # 12-01 사용자: 체력이 앞서면 (0.02 넘게) 정면전 피하기 -- 4 km 안 서로 45 도 안으로 마주 보면 -1 (`my_reward.lead_headon`)
            # 12-01 사용자: 6 시 잡히면 스텝마다 벌점 (`my_reward.six_taken`).
            # 12-02 사용자 "3 km 밖으로 계속 도망치면 패배다 -- 덜 아픈 쪽으로 회피해서 뒤를 잡게, 원뿔 바깥으로 빠져나오면 덜 아프니까":
            # 각도 문턱 대신 **상대가 지금 이 자리의 나를 쏘면 들어올 대회 초당 피해** = (1 - 상대 조준오차/30 도)+ x (0.15 + 0.85 max(0, cos aa)),
            # aa = 상대 쪽에서 본 내 진행 방향 (0 = 상대가 내 바로 뒤).  상대 원뿔 밖이면 0, 옆 · 정면은 0.15 까지, 꼬리 정중앙이 1.
            # 거리는 1.5 km (사거리) 안 1 -> 9 km 0.25 (그 밖도 0.25) -- 사거리 밖에서도 미리 빠지게.  3 km 밖에 머물며 달아나기는 거리 바닥으로 막는다
            "six_taken": torch.where(hp, -((1.0 - g["ata_lead"][:, 1] * (180.0 / math.pi) / C.WEZ_CONE_DEG).clamp_min(0.0)
                                           * (C.ASPECT_FLOOR + (1.0 - C.ASPECT_FLOOR) * torch.cos(g["aa"][:, 1]).clamp_min(0.0))
                                           * (1.0 - 0.75 * ((r - 1500.0) / 7500.0).clamp(0.0, 1.0))), zero),
            "lead_headon": torch.where(hp & (h[:, 0] - h[:, 1] > 0.02) & near & (g["ata"][:, 0] < math.pi / 4)
                                       & (g["ata"][:, 1] < math.pi / 4), -torch.ones_like(zero), zero),
            "speed": torch.where(hp, (v_kt - 450.0) / 200.0, zero),
            "headon": torch.where(hp & near, (1.0 - a1) * (1.0 - a2), zero),
            # 압박 (2026-11-20 착취자 성향): 3 km 안에서 상대를 겨누는 정도 (1 - 내 ATA/pi)^2
            "press": torch.where(hp & (g["r"][:, 0] <= 3000.0), (1.0 - a1) * (1.0 - a1), zero),
            # 반격 (2026-11-20 착취자 성향): 2 km 안, 상대 ATA > 90 도 이고 내 ATA < 30 도면 1
            "punish": torch.where(hp & (g["r"][:, 0] <= 2000.0) & (g["ata"][:, 1] > math.pi / 2)
                                  & (g["ata"][:, 0] < math.pi / 6), torch.ones_like(zero), zero),
            # 기회주의 (2026-11-21 착취자 성향): 6 km 안, 유리하면 붙고 불리하면 빠진다 -- -거리변화율/300 x (상대 ATA - 내 ATA)/pi
            "opportunist": torch.where(hp & (g["r"][:, 0] <= 6000.0), -(rdot / 300.0) * (a2 - a1), zero),
            # 처음엔 싸움 안 함 (2026-11-19 착취자 성향): 판 첫 R.EARLY_AVOID_S 초 동안 3 km 안이면 -1
            "early_avoid": torch.where(hp & (self.t_step < R.EARLY_AVOID_S / C.DT)
                                       & (g["r"][:, 0] <= R.EARLY_AVOID_M), -torch.ones_like(zero), zero),
        }

    def step(self, S=None, health=None, track=None, outcome=None, raw: bool = False,
             eng: dict | None = None):
        """(총 보상 (B,), 항별 (B,) 딕셔너리).  prev 를 이 스텝 값으로 넘긴다.

        `raw=True` 면 곱하기 전 항을 주고 합계는 계산하지 않는다 (None) --
        `league.BlendedReward` 가 환경마다 다른 가중치로 스스로 곱한다.
        """
        t, h, pg, pe = self.raw_terms(S, health, outcome, eng, track)
        total = None
        if not raw:
            t = {k: t[k] * self._wt[k] for k in TERM_NAMES}
            total = self._total
            total.zero_()
            for k in TERM_NAMES:
                total.add_(t[k])
        # prev 를 이 스텝으로.  **제자리 갱신만** (그래프 안전).  끝난 판은 다음 스텝 전에
        # `prime(mask=done)` 이 지운다.
        self.p_own_h.copy_(h[:, 0])
        self.p_opp_h.copy_(h[:, 1])
        self.p_geom.copy_(pg)
        self.p_energy.copy_(pe)
        self.t_step.add_(1.0)
        self.has_prev.fill_(True)
        return total, t
