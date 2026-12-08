"""관측 판 9 -- 판 8 (정책 입력 420 칸) 이 담은 정보를 100 칸 이하의 합성 칸으로 다시 짠 것.

설계 · 칸 표 · 검증 숫자는 `docs/관측_판9_설계.md`.  여기는 CPU 참조 구현이다.

    정책 입력   `DIM` 칸 (`NAMES`)                 -- `State()(obs)` 가 낸다
    가치망 전용 `PRIV_DIM` 칸 (`PRIV_NAMES`)        -- 학습 엔진만 채운다, CPU 는 0 (`with_priv`)

## 원칙

  * **좌표계는 하나** -- 내 기수 수평 좌표계 (x 내 수평 기수, y 오른쪽, z 아래).  같은 벡터를 좌표계 6 개로
    되풀이하지 않는다.  상대가 나를 보는 방위 두 칸만 상대 기수 수평 좌표계다 (꼬리를 잡혔는지 바로 읽힌다).
  * **기말 환경이 주는 39 채널을 그대로 쓴다** -- 각속도 p · q · r, 하중배수 nx · ny · nz, 체력, 조준 유지 시간,
    남은 시간은 차분 · 재구성 대신 채널의 실제 값이다.
  * **각도는 한 번만** -- 감기는 각 (뱅크, 상대 기수 방위) 만 sin · cos 쌍, 나머지는 좌표 성분이나 눈금 하나.
  * **고도 · 상승률 · G 는 선형 눈금** -- "몇 초 뒤 고도" 가 칸들의 선형 결합으로 나온다.
  * **명령 칸은 오토파일럿이 실제로 반응하는 눈금** -- 교수님 오토파일럿은 `뱅크 목표 = clip(20 x 기수 오차,
    +-최대 뱅크)` 라 기수 오차 약 4 도부터는 전부 최대 뱅크다.  기수 명령은 4 도 눈금 (뱅크 목표 비율), 속도 명령은
    5 kt 눈금 (스로틀이 끝에 붙는 오차) 으로 넣는다 -- 행동 격자가 9 칸이든 잘게 자른 격자 (`my_actions`) 든
    같은 칸으로 읽힌다.  상대 명령 추정도 세 값으로 자르지 않은 연속값이다.
  * **기억은 꼭 필요한 만큼** -- 2 초 평균 (상대 기동 · 조준 추세), 8 · 30 초 평균 (원 선회 · 교착), 시계 2 개.

## 계산은 판 8 `State` 를 안에 들고 재사용한다

검증이 끝난 식 (무기 모델 리드각, 조준 시계, 선회 원, 최근접, 등가속 예측, 상대 행동 추정, 긴 기억) 을 다시 쓰지
않는다 -- 안의 판 8 `State` 가 한 스텝 돌고, 판 9 는 그 결과 (389 칸의 이름 붙은 값, 기하 `g`, 누적) 와 39 채널에서
칸을 만든다.  계약은 판 8 과 같다: `State()(obs)` 한 스텝 한 번, `note_action(a)` 는 그 다음 · 행동을 넘기기 전에
한 번, 새 판은 위치 점프로 스스로 감지 (`new_episode`), `reset()`.

`note_action(a)` 는 판 8 과 같은 것을 받는다 -- 교수님 9 칸 번호, 또는 `[-1, 1]` 두 칸 배열 (continuous 모드,
x 30 도 · x 20 kt).  잘게 자른 격자의 칸 번호는 `my_actions.unit_table()[칸]` 으로 풀어 넘긴다.  도 · kt 값을 바로
알릴 때는 `note_deltas(기수 변화 [deg], 속도 변화 [kt])`.
"""
from __future__ import annotations

import math

import numpy as np

from aircombat_gym.wvr import obs as O

import my_observation_v2 as V2
import my_observation_v3 as V3
import my_observation_v8 as V8
from my_observation_v2 import WEZ_CONE_DEG, heading_frame

VERSION = 9
FT_M = 0.3048
KT_MS = 0.514444

# ---------------------------------------------------------------- 눈금
#
# 실측은 교수님 엔진 판 기록 (1,152 판 154 만 스텝, `tools_obs9/record.py`) 의 분위수다
# (`docs/관측_판9_설계.md` 4 절, `tools_obs9/stats.py`).

#: 고도 띠 [ft].  (고도 - 20,000) / 1,000 -- 아래 실격선 -1, 위 실격선 +1.  선형.
ALT_CENTER_FT = 20000.0
ALT_BAND_FT = 1000.0
#: 상승률 [m/s].  선형, / 100 (실측 0.1 ~ 99.9 % -89 ~ +70, 최저 -176 -- 그림자 다이브.  출력은 +-1.5 에서 자른다).
#: 고도 칸과 둘 다 선형이라 "t 초 뒤 고도 띠 위치 = alt + climb x (t x 100 / 304.8)" 가 선형 결합이다.
CLIMB_REF_MS = 100.0
#: 롤 각속도 p [rad/s] tanh (실측 최대 3.4), 피치 각속도 q [rad/s] 선형 (실측 최대 0.59).
P_REF = 1.5
Q_REF = 0.6
#: 선회율 (기수 방위 변화율) [rad/s].  tanh, 0.25 rad/s = 14.3 deg/s 가 0.76 (당기는 순간 q 가 튀어 0.5 를 넘는다).
TURN_REF = 0.25
#: 하중배수.  ny 선형 / 1.5 (실측 최대 1.44), nz 선형 / 8 (실측 -3.9 ~ 7.6).
NY_REF = 1.5
NZ_REF = 8.0
#: 낼 수 있는 선회율 [deg/s] (`my_observation_v3.turn_rate_deg_s`, 300 ~ 650 kt 에서 8.4 ~ 12.8).
TURN_MAX_REF_DPS = 13.0
#: 비에너지 변화율 Ps [m/s].  tanh.
PS_REF_MS = 150.0
#: 시선 각속도 [rad/s].  tanh.  1,000 m 에서 가로 상대속도 150 m/s 가 0.15.
LOS_RATE_REF = 0.15
#: 원뿔 여유 = (30 도 - 리드각) / 60 도.  원뿔 끝 0, 정조준 +0.5, 리드각 90 도 넘으면 -1.
CONE_REF_DEG = 60.0
#: 남은 시간 [s] / 120 (기말 배틀 제한 시간).
T_REF_S = 120.0
#: 오토파일럿 기수 고리의 비례 이득 (`aircombat_gym/core/control/autopilot.py` `k_psi`, 수동 동기 --
#: `tools_obs9/check.py` 가 같은지 본다).  뱅크 목표 = clip(K_PSI x 기수 오차, +-최대 뱅크).
K_PSI = 20.0
#: 기수 명령 눈금 [deg] -- 뱅크 목표가 끝에 붙는 변화량 (20 x 4 = 80 도).  1 도 0.25, 2.5 도 0.625, 3.5 도 0.875,
#: 4 도 이상 1.  속도 명령 눈금 [kt] -- 스로틀 (0.45 + 0.1 x 오차) 이 끝에 붙는 변화량.
ACT_HDG_REF_DEG = 4.0
ACT_SPD_REF_KT = 5.0
#: 상대 추력 - 항력 추정 [m/s^2] 의 눈금.  tanh.  판 3 추정기가 +-2 를 문턱으로 쓴다 (2 가 0.46).
OPP_THRUST_REF = 4.0

_I8 = {n: i for i, n in enumerate(V8.NAMES)}


def _clip(x: float, lo: float = -1.0, hi: float = 1.0) -> float:
    if not math.isfinite(x):
        return 0.0
    return lo if x < lo else (hi if x > hi else x)


# ---------------------------------------------------------------- 칸 이름
#
# 묶음 (이름, 칸들).  순서가 관측 인덱스다.

_AIRCRAFT = ("speed", "alt", "climb", "roll_sin", "roll_cos", "pitch", "alpha", "beta",
             "p", "q", "turn_rate", "ny", "nz", "ps", "turn_max")

GROUPS = (
    ("기하", (
        "range", "range_rate",
        "los_x", "los_y", "los_z",
        "los_rate_az", "los_rate_el",
        "opp_hdg_cos", "opp_hdg_sin",
        "me_from_opp_x", "me_from_opp_y",
        "lead_offset", "energy_diff",
    )),
    ("나", tuple(f"own_{n}" for n in _AIRCRAFT)),
    ("상대", tuple(f"opp_{n}" for n in _AIRCRAFT)),
    ("무기 · 판정", (
        "hp_own", "hp_opp",
        "track_own", "track_opp",
        "cone_own", "cone_opp",
        "since_wez_own", "since_wez_opp",
        "t_remaining",
    )),
    ("전술", (
        "t_point_own", "t_point_opp",
        "t_cpa", "d_cpa",
        "pred2_dist", "pred2_x", "pred2_y",
        "in_his_circle", "he_in_my_circle", "circle_bearing", "circle_ahead",
        "lift_align", "lift_side",
    )),
    ("내 명령", (
        "cmd_bank", "cmd_heading_err", "cmd_speed_err",
        "act1_hdg", "act1_spd", "act2_hdg", "act2_spd",
        "act_mean_hdg", "act_mean_spd",
    )),
    ("상대 명령 추정", (
        "opp_cmd_bank", "opp_cmd_thrust",
        "opp_cmd_bank_mean", "opp_cmd_thrust_mean",
    )),
    ("기억", (
        "mem2_opp_nz", "mem2_opp_turn",
        "mem2_ata_rate_own", "mem2_ata_rate_opp",
        "mem2_los_rate", "mem2_ps_own", "mem2_ps_opp",
        "lmem8_range", "lmem30_range", "lmem30_range_rate",
        "lmem8_ata_own", "lmem30_ata_own", "lmem8_ata_opp", "lmem30_ata_opp",
        "los_turn_net", "los_turn_abs",
    )),
)

NAMES = tuple(n for _g, ns in GROUPS for n in ns)
DIM = len(NAMES)
assert len(set(NAMES)) == DIM
assert DIM <= 100, DIM

#: 판 첫 스텝에 **정확히 0** 인 칸 (이력이 필요한 값) -- 직전 수, 상대 명령 추정, 시계, 기억.
FIRST_ZERO_IDX = tuple(NAMES.index(n) for n in NAMES
                       if n.startswith(("act", "opp_cmd_", "since_wez_", "mem2_", "lmem", "los_turn_")))

#: 가치망 전용 특권 칸 -- 정책 입력에 세지 않는다.  학습 엔진의 참값이고 CPU (채점 · 맞대결) 에서는 0 이다.
#: 버퍼 배치는 [정책 `DIM` | 특권 `PRIV_DIM`], 정책망은 앞 `DIM` 칸만 받는다.  눈금은 내 명령 칸과 같다
#: (기수 변화 / 4 도 · 속도 변화 / 5 kt 를 +-1 로 자름, 목표 오차는 `cmd_*` 와 같은 식).
PRIV_NAMES = (
    tuple(f"priv_opp_act{k}_{ch}" for k in range(1, 6) for ch in ("hdg", "spd"))
    + ("priv_opp_cmd_bank", "priv_opp_cmd_heading_err", "priv_opp_cmd_speed_err", "priv_opp_alt_cmd_err")
)
PRIV_DIM = len(PRIV_NAMES)


def with_priv(x: np.ndarray) -> np.ndarray:
    """정책 입력 `DIM` 칸 뒤에 특권 칸 (0) 을 붙인 학습 버퍼 한 줄."""
    return np.concatenate((np.asarray(x, dtype=np.float32), np.zeros(PRIV_DIM, dtype=np.float32)))


# ---------------------------------------------------------------- 본체

class _Core(V8.State):
    """판 8 `State` 그대로 -- 이번 스텝의 기하 `g` 와, 자르기 전의 상대 명령 추정을 남겨 둔다."""

    g: dict | None = None

    def reset(self) -> None:
        super().reset()
        #: 상대 명령 추정 (행 0 = t-2 스텝): [명령 뱅크 / 최대 뱅크, 추력 - 항력 m/s^2].  판 3 추정기가
        #: {-1, 0, +1} 로 자르기 전의 값이다 (`my_observation_v3.State._accumulate3` 의 `b` 와 `_prev_s`).
        self.opp_cmd = np.zeros((V3.OPP_HIST_LEN, 2))

    def _accumulate3(self, g: dict, first: bool) -> None:
        if not first:
            est = (0.0, 0.0)
            if self.steps >= 2:
                phi = math.degrees(float(g["prot"][0]))
                p = V3._wrap180(phi - self._prev_phi) / self.dt
                mb = V3.max_bank_deg(g["speed_opp"] / KT_MS, -float(g["pp"][2]) / FT_M)
                est = ((phi + V3.EST_T1_S * p + V3.EST_T2_S2 * (p - self._prev_p) / self.dt) / mb, self._prev_s)
            self.opp_cmd[1:] = self.opp_cmd[:-1].copy()
            self.opp_cmd[0] = est
        super()._accumulate3(g, first)

    def _vector(self, g: dict, v1: np.ndarray) -> np.ndarray:
        self.g = g
        return super()._vector(g, v1)


class State:
    """39 개 원시 채널 -> 정책 입력 `DIM` 칸 (float32, fp16 반올림, NaN · inf 없음)."""

    dim = DIM
    version = VERSION
    #: 내는 칸의 이름 (순서 = 출력 인덱스)
    names = NAMES

    def __init__(self, dt: float | None = None, t_max: float | None = None):
        self.core = _Core(dt=dt, t_max=t_max)
        self.dt = self.core.dt
        self.new_episode = False

    def reset(self) -> None:
        """새 교전.  누적을 전부 버린다."""
        self.core.reset()
        self.new_episode = False

    def note_action(self, action) -> None:
        """고른 행동을 알린다 (오토파일럿 목표 추적 + 행동 이력).  `__call__` 다음에 한 번."""
        self.core.note_action(action)

    def note_deltas(self, dh_deg: float, dv_kt: float) -> None:
        """고른 행동을 값으로 알린다 -- 기수 변화 [deg], 속도 변화 [kt] (교수님 continuous 해석과 같은 float32 곱)."""
        self.core.note_action(np.array([dh_deg / V2.HIST_HDG_REF_DEG, dv_kt / V2.HIST_SPD_REF_KT], dtype=np.float32))

    def __call__(self, obs) -> np.ndarray:
        x8 = self.core(obs)
        self.new_episode = self.core.new_episode
        v = self._features(O.unpack(obs), self.core.g, x8)
        o = np.array([v[n] for n in self.names], dtype=np.float64)
        o = np.nan_to_num(o, nan=0.0, posinf=1.0, neginf=-1.0)
        np.clip(o, -1.5, 1.5, out=o)
        return o.astype(np.float16).astype(np.float32)

    # -- 한 기체의 운동 (39 채널의 실제 각속도 · 하중배수) -------------------------

    @staticmethod
    def _kin(d: dict, tag: str, n: np.ndarray, v_ned: np.ndarray, x8) -> dict:
        phi, th = float(d[f"{tag}_phi"]), float(d[f"{tag}_theta"])
        p, q, r = float(d[f"{tag}_p"]), float(d[f"{tag}_q"]), float(d[f"{tag}_r"])
        nx, ny, nz = float(d[f"{tag}_nx"]), float(d[f"{tag}_ny"]), float(d[f"{tag}_nz"])
        spd = max(1.0, float(np.linalg.norm(v_ned)))
        cth = math.cos(th)
        # 기수 방위 변화율 (3-2-1 오일러): psi_dot = (q sin phi + r cos phi) / cos theta
        psidot = (q * math.sin(phi) + r * math.cos(phi)) / max(abs(cth), 0.05) * (1.0 if cth >= 0.0 else -1.0)
        # 비력 (nx, ny, -nz) [g] 의 속도 방향 성분 -> Ps = v (f . v_hat)
        vb = n @ v_ned
        fv = (nx * float(vb[0]) + ny * float(vb[1]) - nz * float(vb[2])) / spd
        return {
            f"{tag}_speed": float(x8[_I8[f"{tag}_speed"]]),
            f"{tag}_alt": (float(d[f"{tag}_h"]) / FT_M - ALT_CENTER_FT) / ALT_BAND_FT,
            f"{tag}_climb": float(d[f"{tag}_vz"]) / CLIMB_REF_MS,
            f"{tag}_roll_sin": math.sin(phi), f"{tag}_roll_cos": math.cos(phi),
            f"{tag}_pitch": math.sin(th),
            f"{tag}_alpha": float(x8[_I8[f"alpha_{tag}"]]), f"{tag}_beta": float(x8[_I8[f"beta_{tag}"]]),
            f"{tag}_p": math.tanh(p / P_REF), f"{tag}_q": q / Q_REF,
            f"{tag}_turn_rate": math.tanh(psidot / TURN_REF),
            f"{tag}_ny": ny / NY_REF, f"{tag}_nz": nz / NZ_REF,
            f"{tag}_ps": math.tanh(spd * fv / PS_REF_MS),
            f"{tag}_turn_max": V3.turn_rate_deg_s(spd / KT_MS, float(d[f"{tag}_h"]) / FT_M) / TURN_MAX_REF_DPS,
        }

    # -- 전 칸 ---------------------------------------------------------------

    def _features(self, d: dict, g: dict, x8: np.ndarray) -> dict:
        c = self.core
        x = lambda name: float(x8[_I8[name]])                      # noqa: E731  판 8 의 이름 붙은 값
        v: dict[str, float] = {}

        # --- 기하: 내 기수 수평 좌표계 ---
        u, r, dp, dv = g["u"], g["r"], g["dp"], g["dv"]
        los = heading_frame(float(g["orot"][2])) @ u
        om = np.cross(dp, dv) / max(r * r, 1e-6)                    # 시선 각속도 벡터 (NED) [rad/s]
        ch = max(math.hypot(float(u[0]), float(u[1])), 1e-3)
        el_rate = -(float(om[0]) * float(u[1]) - float(om[1]) * float(u[0])) / ch
        dpsi = float(g["prot"][2]) - float(g["orot"][2])
        me = heading_frame(float(g["prot"][2])) @ (-u)
        v.update({
            "range": x("range"), "range_rate": x("range_rate"),
            "los_x": float(los[0]), "los_y": float(los[1]), "los_z": float(los[2]),
            "los_rate_az": math.tanh(float(om[2]) / LOS_RATE_REF),
            "los_rate_el": math.tanh(el_rate / LOS_RATE_REF),
            "opp_hdg_cos": math.cos(dpsi), "opp_hdg_sin": math.sin(dpsi),
            "me_from_opp_x": float(me[0]), "me_from_opp_y": float(me[1]),
            "lead_offset": x("v1_lead_offset"), "energy_diff": x("energy_diff"),
        })

        # --- 나 · 상대 ---
        v.update(self._kin(d, "own", g["n_own"], g["ov"], x8))
        v.update(self._kin(d, "opp", g["n_opp"], g["pv"], x8))

        # --- 무기 · 판정 (39 채널의 실제 체력 · 조준 시간) ---
        v.update({
            "hp_own": float(d["own_health"]), "hp_opp": float(d["opp_health"]),
            "track_own": math.tanh(float(d["own_track_time"])),
            "track_opp": math.tanh(float(d["opp_track_time"])),
            "cone_own": _clip((WEZ_CONE_DEG - g["lead_own"]) / CONE_REF_DEG),
            "cone_opp": _clip((WEZ_CONE_DEG - g["lead_opp"]) / CONE_REF_DEG),
            "since_wez_own": x("since_wez_own"), "since_wez_opp": x("since_wez_opp"),
            "t_remaining": float(d["t_remaining"]) / T_REF_S,
        })

        # --- 전술 합성 (판 8 의 검증된 값) ---
        v.update({
            "t_point_own": x("t_point_own"), "t_point_opp": x("t_point_opp"),
            "t_cpa": x("t_cpa"), "d_cpa": x("d_cpa"),
            "pred2_dist": x("pred2_dist"), "pred2_x": x("pred2_hdg_x"), "pred2_y": x("pred2_hdg_y"),
            "in_his_circle": x("v1_in_his_circle"), "he_in_my_circle": x("v1_he_in_my_circle"),
            "circle_bearing": x("v1_circle_bearing"), "circle_ahead": x("v1_circle_ahead"),
            "lift_align": x("lift_align"), "lift_side": x("lift_side"),
        })

        # --- 내 명령: 오토파일럿 목표 오차와 직전 수들 (기수 4 도 · 속도 5 kt 눈금) ---
        yaw, v_kt = c._now
        cpsi, cv = c._cmd if c._cmd is not None else c._now
        e_hdg = (cpsi - yaw + 180.0) % 360.0 - 180.0
        mb = V3.max_bank_deg(v_kt, float(d["own_h"]) / FT_M)
        act = np.clip(c.hist / (ACT_HDG_REF_DEG, ACT_SPD_REF_KT), -1.0, 1.0)      # (10, 2), 행 0 = 직전 수
        v.update({
            "cmd_bank": _clip(K_PSI * e_hdg / mb),
            "cmd_heading_err": x("cmd_heading_err"), "cmd_speed_err": x("cmd_speed_err"),
            "act1_hdg": float(act[0, 0]), "act1_spd": float(act[0, 1]),
            "act2_hdg": float(act[1, 0]), "act2_spd": float(act[1, 1]),
            "act_mean_hdg": float(act[:, 0].mean()), "act_mean_spd": float(act[:, 1].mean()),
        })

        # --- 상대 명령 추정 (판 3 추정기의 자르기 전 값, 행 0 = t-2 스텝) ---
        ob = np.clip(c.opp_cmd[:, 0], -1.0, 1.0)
        ot = np.tanh(c.opp_cmd[:, 1] / OPP_THRUST_REF)
        v.update({
            "opp_cmd_bank": float(ob[0]), "opp_cmd_thrust": float(ot[0]),
            "opp_cmd_bank_mean": float(ob.mean()), "opp_cmd_thrust_mean": float(ot.mean()),
        })

        # --- 기억 ---
        v.update({
            "mem2_opp_nz": x("mem2_opp_nz"), "mem2_opp_turn": x("mem2_opp_turn"),
            "mem2_ata_rate_own": x("mem2_ata_rate_own"), "mem2_ata_rate_opp": x("mem2_ata_rate_opp"),
            "mem2_los_rate": x("mem2_los_rate_right"),
            "mem2_ps_own": x("mem2_ps_own"), "mem2_ps_opp": x("mem2_ps_opp"),
            "lmem8_range": x("lmem8_range"), "lmem30_range": x("lmem30_range"),
            "lmem30_range_rate": x("lmem30_range_rate"),
            "lmem8_ata_own": x("lmem8_ata_own"), "lmem30_ata_own": x("lmem30_ata_own"),
            "lmem8_ata_opp": x("lmem8_ata_opp"), "lmem30_ata_opp": x("lmem30_ata_opp"),
            "los_turn_net": x("los_turn_net"), "los_turn_abs": x("los_turn_abs"),
        })
        return v
