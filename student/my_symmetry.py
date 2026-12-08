"""좌우 대칭 (11-30 계획 T0-1) -- 관측 판 9 의 좌우 반전 대응표와 행동 격자 반전.

좌우 반전 = 동서 축을 뒤집은 세계.  원시 39 칸에서는 두 기체의 x · vx · ny · phi · psi · p · r 부호가 바뀌고,
교전 칸은 그대로다.  관측 판 9 의 94 칸은 그때 **그대로이거나 부호만 바뀐다** -- 교수님 CPU 환경 4 판
(5,003 스텝) 을 원본 · 반전 원본으로 같은 State 두 벌에 넣어 칸마다 쟀다 (차 0, `test/test_mirror_v9.py`).
그래서 반전 관측은 State 를 한 벌 더 돌리지 않고 부호 벡터 하나로 만든다.

행동 격자 (`my_actions`) 는 기수 단계가 0 을 가운데 둔 대칭이라 반전 = 기수 자리를 뒤집는 것
(칸 = 기수 자리 x 속도 단계 수 + 속도 자리).
"""
from __future__ import annotations

import numpy as np

#: 좌우 반전에서 부호가 바뀌는 판 9 칸 (나머지 67 칸은 그대로)
FLIP_NAMES_V9 = (
    "los_y", "los_rate_az", "opp_hdg_sin", "me_from_opp_y", "lead_offset",
    "own_roll_sin", "own_beta", "own_p", "own_turn_rate", "own_ny",
    "opp_roll_sin", "opp_beta", "opp_p", "opp_turn_rate", "opp_ny",
    "pred2_y", "circle_bearing", "lift_side",
    "cmd_bank", "cmd_heading_err", "act1_hdg", "act2_hdg", "act_mean_hdg",
    "opp_cmd_bank", "opp_cmd_bank_mean", "mem2_opp_turn", "los_turn_net",
)

#: 판 11 (11-30) 에서 더 바뀌는 칸 -- 경기장 중심 방향의 오른쪽 성분과 상대 뱅크 명령 시차 셋 (실측, 나머지 10 칸은 그대로)
FLIP_NAMES_V11 = FLIP_NAMES_V9 + ("ctr_y", "opp_cmd_bank_1s", "opp_cmd_bank_4s", "opp_cmd_bank_10s")

#: 판 13 (12-02) -- 출발 7 칸 중 "상대가 오른쪽 / 왼쪽" 만 바뀐다.  출발 원-핫 여섯은 그대로 둔다 (반전 세계에서 서 · 동 자리도 바뀌지만
#: 대칭 손실은 반전 관측에 반전 행동을 맞추는 것뿐이라, 대회에 없는 "서쪽 출발 · 상대 왼쪽" 판을 하나 더 보는 셈)
FLIP_NAMES_V13 = FLIP_NAMES_V11 + ("spawn_side",)

#: 원시 39 칸에서 부호가 바뀌는 자리 (기체당 x, vx, ny, phi, psi, p, r)
RAW_FLIP = tuple(b + i for b in (0, 15) for i in (0, 3, 7, 9, 11, 12, 14))

#: 특권 14 칸 중 부호가 바뀌는 것 -- 상대 직전 5 수의 기수 명령, 뱅크 목표 비율, 기수 목표 오차
PRIV_FLIP_IDX = (0, 2, 4, 6, 8, 10, 11)


def mirror_raw(obs) -> np.ndarray:
    """원시 39 칸 -> 좌우 반전 세계의 39 칸."""
    m = np.array(obs, dtype=np.float64).copy()
    m[list(RAW_FLIP)] *= -1.0
    return m


def obs_sign_v9(names, priv_dim: int = 0, flips=FLIP_NAMES_V9) -> np.ndarray:
    """판 9 (`flips` 를 주면 그 판) 칸 이름 목록 -> 반전 부호 벡터 (+1 그대로, -1 반대).  `priv_dim` 이면 특권 칸 부호를 뒤에 붙인다."""
    names = list(names)
    missing = [n for n in flips if n not in names]
    if missing:
        raise ValueError(f"판 9 칸 이름에 없다: {missing}")
    s = np.array([-1.0 if n in flips else 1.0 for n in names], dtype=np.float32)
    if priv_dim:
        p = np.ones(priv_dim, dtype=np.float32)
        p[list(PRIV_FLIP_IDX)] = -1.0
        s = np.concatenate((s, p))
    return s


def action_perm(n_heading: int, n_speed: int) -> np.ndarray:
    """칸 번호 -> 좌우 반전 칸 번호.  기수 단계가 0 을 가운데 둔 대칭 격자일 때."""
    idx = np.arange(n_heading * n_speed)
    h, v = np.divmod(idx, n_speed)
    return ((n_heading - 1 - h) * n_speed + v).astype(np.int64)


def obs_sign(version: int) -> np.ndarray:
    """관측 판 9 · 11 · 13 의 학습 입력 (관측 + 특권) 반전 부호 벡터."""
    if int(version) == 9:
        import my_observation_v9 as M
        return obs_sign_v9(M.NAMES, M.PRIV_DIM)
    if int(version) == 11:
        import my_observation_v11 as M
        return obs_sign_v9(M.NAMES, M.PRIV_DIM, FLIP_NAMES_V11)
    if int(version) == 13:
        import my_observation_v13 as M
        return obs_sign_v9(M.NAMES, M.PRIV_DIM, FLIP_NAMES_V13)
    raise ValueError(f"관측 판 {version} 의 좌우 반전표가 없다")
