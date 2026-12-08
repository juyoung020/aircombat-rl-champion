"""신경망 -- 관측 이력(프레임 스태킹) → MLP → 행동 / 가치.

2026-09-17 에 **LSTM 을 걷어냈다.**  145M 스텝을 돌린 RecurrentPPO 정책이 관측을
무시하는 상수 정책으로 무너졌고(교전 중 관측 600 개를 넣어도 행동 확률이 표준편차
0.02 안에서 고정), 그 실패 모드는 은닉 상태가 입력을 덮어쓸 수 있어야 생긴다.
이력을 **입력으로 직접** 주면 그 길이 없다 -- 관측이 달라지면 입력 벡터가 달라진다.

대회 와 같은 구조다.

    s_t (d 차원)  ->  Frame Stacking x4  ->  o_t (4d 차원)
                  ->  MLP 4d -> 256 -> 256, tanh  ->  행동
                  ->  같은 구조의 **별도** MLP     ->  가치

`sb3_contrib` 의존은 여기서 사라졌다.  옛 LSTM 체크포인트(`runs/*/last.zip`,
`bc_net.zip`, `results/*/policy_net.zip`)는 **못 읽는다** -- 폭도 다르고 층도 다르다.
`my_resume.restore` 와 아래 `build` 가 그것을 조용히 넘기지 않고 소리 내어 죽는다.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from stable_baselines3 import PPO
from stable_baselines3.common.logger import JSONOutputFormat, Logger
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.torch_layers import (BaseFeaturesExtractor,
                                                   MlpExtractor)
from stable_baselines3.common.vec_env import (DummyVecEnv, SubprocVecEnv,
                                              VecEnvWrapper, VecFrameStack)

import my_actions as ACT
import my_observation
import my_observation_v2
import my_observation_v3
import my_observation_v8  # noqa: E402  (판 8: 판 3 관측 + 고도 칸 직선)
import my_observation_v9  # noqa: E402  (판 9: 합성 관측 94 칸 + 가치망 특권 14, `docs/관측_판9_설계.md`)
import my_observation_v11  # noqa: E402  (판 11: 판 9 + 고도 · 경계 · 상대 명령 시차 14 칸, 11-30 계획 T4-2 · T4-3 · T5-2)
import my_observation_v13  # noqa: E402  (판 13: 판 11 + 대회 출발 7 칸, 12-02 사용자)
import my_resume
import my_runlog
import my_selfplay
from my_env_config import ACTION_MODE, N_RUNNERS, TRAIN_SPAWN, TRAIN_T_MAX, VEC
from my_runlog import RunLog

#: 실행 기록이 쌓이는 곳.  뷰어(`viewer/server.py`)가 여기를 읽는다.
RUNS_DIR = Path(__file__).resolve().parent / "runs"


#: 정책이 보는 프레임 수.  관측 한 벌이 d 차원이면 입력은 `d * FRAME_STACK` 이다.
#: 20 Hz 이므로 4 프레임은 **최근 0.2 초**다 -- 각속도·접근율 같은 1 차 미분이
#: 입력 안에서 그대로 읽힌다.  d 는 `my_observation.DIM` 에서 오고 여기에 숫자로
#: 박지 않는다 (관측이 늘어나면 입력 폭이 따라 늘어야 한다).
FRAME_STACK = 4

#: 구조의 MLP 를 세운다 (`MlpExtractor`) -- 정책과 가치가 층을 공유하지 않는다.
NET_ARCH = [256, 256]
ACTIVATION = nn.Tanh


class FrameStacker:
    """관측을 쌓는다 -- `VecFrameStack` 과 **같은 규약**.

    학습자는 `make_vec` 이 씌운 `VecFrameStack` 이 쌓아 주지만, 상대(`my_selfplay.
    Driver`)·채점(`policy.Policy`)·측정(`my_probe`)·BC(`my_bc`)는 벡터 환경을
    거치지 않는다.  그쪽이 다른 규약으로 쌓으면 **같은 가중치가 다른 입력을 받는다.**
    그래서 규약을 한 군데(여기)에만 둔다.

        - 새 관측은 **맨 뒤**, 오래된 것이 앞 (`[o_{t-3}, o_{t-2}, o_{t-1}, o_t]`)
        - 판이 시작할 때 버퍼는 **0**.  첫 세 스텝은 앞쪽이 0 으로 남는다
          (`StackedObservations.reset` 이 `stacked_obs[...] = 0` 이다)

    첫 관측을 되풀이해 채우는 방법도 있지만 쓰지 않는다 -- 학습자 쪽을 그렇게
    만들려면 `VecFrameStack` 을 고쳐 써야 하고, 규약이 갈라지는 순간 상대만 다른
    입력을 받는 버그가 조용히 생긴다.  0 패딩은 "아직 이력이 없다" 를 그 자체로
    나타내기도 한다 -- 판 시작 세 스텝은 어차피 기동이 시작되기 전이다.
    """

    def __init__(self, n_stack: int | None = None, dim: int | None = None, gap: int = 1) -> None:
        self.n = FRAME_STACK if n_stack is None else int(n_stack)
        #: 프레임 간격 (판 10: 3 -- [o_{t-9}, o_{t-6}, o_{t-3}, o_t]).  안에는 `(n-1)*gap+1` 프레임을 든다
        self.gap = int(gap)
        self.dim = None if dim is None else int(dim)
        self.buf: np.ndarray | None = None
        self.reset()

    def _keep(self) -> int:
        return (self.n - 1) * self.gap + 1

    def reset(self) -> None:
        """새 판.  버퍼를 0 으로 되돌린다."""
        self.buf = (None if self.dim is None
                    else np.zeros(self._keep() * self.dim, dtype=np.float32))

    def push(self, obs) -> np.ndarray:
        """관측 하나를 넣고 쌓인 벡터를 돌려준다."""
        o = np.asarray(obs, dtype=np.float32).reshape(-1)
        if self.buf is None or self.dim != o.size:
            self.dim = int(o.size)
            self.buf = np.zeros(self._keep() * self.dim, dtype=np.float32)
        self.buf = np.concatenate((self.buf[o.size:], o))
        if self.gap == 1:
            return self.buf
        f = self.buf.reshape(self._keep(), self.dim)
        return np.ascontiguousarray(f[::self.gap]).reshape(-1)

    __call__ = push


def policy_obs_dim(dim: int) -> int:
    """관측 d 차원일 때 정책이 실제로 받는 폭 (**v1**).  판별 폭은 `policy_width`."""
    return int(dim) * FRAME_STACK


# =============================================================================
# 관측 판 (v1 / v2 / v3)                                   2026-09-23, v3 2026-09-26
# =============================================================================
#
# **스위치는 하나다 -- `OBS_VERSION`.**  새 실행(`gpu/train_gpu.py`)이 그 판으로
# 시작하고, 판 번호가 `run.json` 과 체크포인트 zip(모델 속성 `obs_version`)에 적힌다.
# 그 뒤로는 **체크포인트가 판을 정한다** -- 이어받기·채점(`policy.Policy`)·맞대결
# (`my_h2h`)·상대(`my_selfplay.Driver`)·리그 스냅샷이 모두 `version_of` 로 읽는다.
# 그래서 이 값을 바꿔도 `runs/g0probe` 같은 v1 체크포인트는 그대로 v1 로 돈다.
#
#     판  관측                         프레임 스택   몸통 (pi, vf 각각)   가치망 특권 입력
#     1   `my_observation`    49      4             [256, 256]           없음
#     2   `my_observation_v2` 343     1             [1024, 1024]         18 (학습 때만)
#     3   `my_observation_v3` 389     1             [1024] x 4 + 잔차    18 (학습 때만)
#
# **v1 경로는 한 비트도 안 바뀐다** -- v1 은 여전히 기본 `ActorCriticPolicy` +
# `FlattenExtractor` 이고 위 상수(`FRAME_STACK`, `NET_ARCH`)를 그대로 쓴다.
# CPU 러너 경로(`train.py` -> `build`)는 v1 전용이다.
#
# v3 몸통 (2026-09-26, 사용자 결정): 폭 1024, 은닉 4 층, 층 사이 잔차 --
#     h1 = tanh(W1 x + b1),   h_{k+1} = h_k + tanh(W_{k+1} h_k + b_{k+1})   (k = 1..3)
# 나머지(정책·가치 분리, 정규화 버퍼, 가치망 특권 칸, aux 머리, 에폭 4)는 v2 와 같다.
# 판 번호 하나가 관측과 몸통을 같이 정한다 -- 체크포인트의 `obs_version` 이 3 이면 둘 다 v3.
#
# v4 (2026-11-17, 사용자 결정 "있는 그대로 넣어"): v2 관측 343 + 뒤 40 칸을 **정책망도 본다**.
#     [343, 361)  특권 18   상대 직전 5 수 원시 명령 15 + 상대 오토파일럿 목표 오차 3 (v2 와 같은 값)
#     [361, 383)  원시 22   나 · 상대 각각 서버 9 값 (x, y, h [km], phi, theta, psi [rad],
#                          vx, vy, vz [100 m/s]) + 연료 [1,000 lb] + 무게 [10,000 lb]
# 절대 위치 · 절대 방위 · 연료 · 무게를 그대로 넣는다 (v2 는 일부러 뺐다).  몸통은 v2 (MLP [1024, 1024]).
# 상대 좌석도 같은 40 칸을 상대 시점으로 본다 (`gpu/vec.GpuVec`).  v2 체크포인트는 `my_to_v4.py` 로
# 바꿔 이어받는다 -- 새 칸의 첫 층 가중치가 0 이라 바꾼 직후 행동이 v2 와 같다.
#
# v5 (2026-11-17, 사용자 결정 "39 채널 다 쓰게, 우리식대로 가공"): v2 관측 343 + 뒤 43 칸.
#     [343, 361)  특권 18   (v2 와 같다, 가치망만 -- 정책망은 가린다)
#     [361, 386)  39 채널 가공 25 (정책망도 본다, `gpu/vec.GpuVec._fill_v5` · `my_selfplay.ExtraV5` 같은 식):
#         나 p q r (3) · 나 nx ny nz (3) · 상대 p q r (3) · 상대 nx ny nz (3)   tanh(rad/s), tanh(g/3)
#         체력 나 · 상대 · 차 (3) · 조준 유지 나 · 상대 tanh(s) (2) · 사거리 안 나 · 상대 (2)
#         경기장 끝까지 나 · 상대 / 50 km (2) · 경기장 중심 방위 (내 기수 기준 sin, cos) (2)
#         남은 시간 / 180 s (1) · 무게 비율 (경과 시간으로 연료 재현, 최대 = 1) (1)
# 절대 위치 · 절대 방위는 넣지 않는다 (상대 좌표만).  교수님 배틀 관측 39 채널로 전부 만들어진다 -- 제출 경로에서 돈다.
#
# v6 (2026-11-17, 사용자 결정 "JSBSim 에서만 알 수 있는 것도, 중복도 다 넣어라 -- 모델이 걸러낸다"):
#     관측 v3 389 (v2 343 + 결판 18 · 고도 6 · 상대 행동 추정 20 · 판 시작 2) + 특권 18 (가치망만)
#     + 39 채널 가공 25 (v5 와 같다) + 오토파일럿 양력 예산 6 (교수님 `envelope.n_max(속도, 고도)`):
#         최대 G 나 · 상대 (/9) · G 여유 tanh(n_max - 0.35 - nz) 나 · 상대 · 최대 선회율 g sqrt(n^2-1)/v 나 · 상대 (x5)
#
# v7 (2026-11-17, 사용자 결정 "교수님 관측은 39 채널이다 -- 9 값으로 근사 재구성한 칸은 빼고 참값으로"):
#     판 6 과 같은 입력 배치에 참값 가공 8 칸을 더하고, 39 채널에 참값이 있는데 9 값으로 근사 재구성한 97 칸을
#     정책 · 가치망 **둘 다** 가린다 (`MASK7`, `docs/관측_판7.md`).  더하는 8 칸 (나 · 상대):
#         선회율 (q sin phi + r cos phi) / cos theta x5,  Ps = v (비력 . 속도 방향) / 100 tanh,
#         가속도 g (비력 . 속도 방향 - sin gamma) / 10 tanh,  수평 선회 곡률 x1500 tanh
#: 새 실행이 쓰는 판 (관측 + 신경망).  2 = MLP [1024, 1024] (본학습 `runs/v2obs`).
OBS_VERSION = 2

#: 연속 행동 (2026-11-20 사용자 "연속으로 바꾸고 새로 학습, PPO") -- 학습 실행이 `AIRCOMBAT_CONTINUOUS=1` 로 켠다.
#: 행동 = [-1, 1] 두 칸 (기수 x CONT_SCALE[0] deg, 속도 x CONT_SCALE[1] kt), 교수님 continuous 모드와 같은 뜻
#: (`wvr/envs/base.py` `decode`: clip(a, -1, 1) x 격자 끝값).  SB3 정책은 Box 행동 공간이면 대각 가우시안을 쓴다.
#: 평가 · 제출은 체크포인트의 행동 공간으로 안다 (`is_continuous`).
CONTINUOUS = __import__("os").environ.get("AIRCOMBAT_CONTINUOUS", "0") == "1"
CONT_SCALE = (30.0, 20.0)
#: 칸별 log_std 범위 (2026-11-21).  엔트로피 목표는 두 칸의 **합**이라 한 칸만 줄고 다른 칸이 커질 수 있다 --
#: c512 2,000 이터: 기수 -4.3 (s 0.013, +-0.4 도) / 속도 +1.55 (s 4.7, 늘 끝값) -> 기수 log_prob 이 조금의 수치 차에도
#: 크게 흔들려 KL 3.4 로 갱신이 무너졌다.  업데이트마다 이 범위로 자른다 (s 0.20 ~ 0.61).  평가 · 제출은 평균만 쓴다.
LOG_STD_MIN, LOG_STD_MAX = -2.3, -0.5         # s 0.10 ~ 0.61 (11-21: 하한 -1.6 은 붕괴 전 익힌 미세 조준보다 너무 흔들어 KL 0.03 · 클립 25 %)


def clamp_log_std(policy) -> None:
    """연속 정책의 log_std 를 칸별 범위로 (제자리)."""
    ls = getattr(policy, "log_std", None)
    if ls is not None:
        with torch.no_grad():
            ls.clamp_(LOG_STD_MIN, LOG_STD_MAX)


def is_continuous(model) -> bool:
    """체크포인트(또는 정책)가 연속 행동인가."""
    sp = getattr(model, "action_space", None)
    return sp is not None and sp.__class__.__name__ == "Box"


# --- 잘게 자른 행동 격자 (`my_actions`, 2026-11-24) -------------------------------------------------
#
# 학습은 카테고리 (Discrete(칸 수), PPO Categorical) 그대로, 칸의 뜻만 9 개에서 늘린다.  학습 실행은
# `AIRCOMBAT_ACTION_GRID=q27` 처럼 환경 변수로 켠다 (없으면 교수님 9 칸, 전과 같다).  격자는 정책 모듈의 버퍼
# `act_table` (칸 수, 2) 에 **[-1, 1] 값으로** 실린다 -- 체크포인트 · 리그 스냅샷 · 제출이 따로 챙기지 않아도
# 같은 격자를 쓴다.  버퍼가 없는 정책은 9 칸이다.  평가 · 제출은 체크포인트의 버퍼로 안다 (`act_unit`).

def act_unit(obj):
    """모델 · 정책의 행동 격자 -- (칸 수, 2) float32 [-1, 1] (기수 / 30 도, 속도 / 20 kt).  9 칸 정책이면 None."""
    for o in (obj, getattr(obj, "policy", None)):
        t = getattr(o, "act_table", None) if o is not None else None
        if t is not None:
            return t.detach().cpu().numpy().astype(np.float32)
    return None


def act_deltas(obj) -> np.ndarray:
    """모델 · 정책의 칸마다 (기수 변화 [deg], 속도 변화 [kt]) -- 교수님 환경이 받는 값."""
    u = act_unit(obj)
    return ACT.LEGACY_TABLE if u is None else u.astype(np.float64) * np.array(ACT.SCALE)


def is_quant(obj) -> bool:
    """잘게 자른 격자 정책인가 (제출 · 맞대결에서 교수님 continuous 모드로 내보낸다)."""
    return act_unit(obj) is not None
#: 아는 판
VERSIONS = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13)
#: 판 10 (11-29 사용자 "모든 칸을 4 배로 쌓아") = 판 9 관측 94 칸 x 4 프레임 + 특권 14 (다른 팀처럼 겹겹이)
FRAME_STACKS = {1: FRAME_STACK, 2: 1, 3: 1, 4: 1, 5: 1, 6: 1, 7: 1, 8: 1, 9: 1, 10: 4, 11: 1, 12: 1, 13: 1}
NET_ARCHS = {1: NET_ARCH, 2: [1024, 1024], 3: [1024, 1024, 1024, 1024], 4: [1024, 1024], 5: [1024, 1024],
             6: [1024, 1024], 7: [1024, 1024], 8: [1024, 1024], 9: [512, 512], 10: [512, 512], 11: [512, 512], 12: [512, 512, 512], 13: [512, 512]}
#: 몸통 층 사이 잔차 (`ResTanhMLP`).  v1 / v2 는 SB3 `MlpExtractor` 그대로.
RESIDUAL = {1: False, 2: False, 3: True, 4: False, 5: False, 6: False, 7: False, 8: False, 9: False, 10: False, 11: False, 12: True, 13: False}
#: v2 가치망만 보는 특권 입력 폭 (학습 때만 값이 있다 -- `gpu/vec.GpuVec._priv`):
#: 상대의 직전 5 수 원시 명령 (기수/30, 속도/20, 고도/1000) 15 + 상대 오토파일럿
#: 목표 오차 (기수, 속도, 고도) 3.  정책망은 이 칸을 못 본다 (`ObsNorm.keep`).
PRIV_DIM = 18
#: v4 원시 칸 (나 · 상대 x (서버 9 + 연료 + 무게))
RAW_DIM = 22
#: v5 39 채널 가공 칸 (`my_network` v5 머리말)
CH39_DIM = 25
#: v6 양력 예산 칸
ENV_DIM = 6
#: v7 참값 가공 칸 (나 · 상대 x 선회율 · Ps · 가속도 · 곡률)
DYN_DIM = 8
#: 판별 뒤 칸 중 정책도 보는 것 (특권 18 다음)
EXTRA_DIMS = {5: CH39_DIM, 6: CH39_DIM + ENV_DIM, 7: CH39_DIM + ENV_DIM + DYN_DIM, 8: CH39_DIM + ENV_DIM}
#: v7 이 가리는 관측 v3 칸 -- 39 채널에 참값이 있는데 9 값으로 근사 재구성한 것 (`docs/관측_판7.md`)
MASK7 = tuple(sorted(set(
    list(range(29, 37))                 # 체력 · 조준 · 사거리 · 남은 시간 재구성 -> 39 채널 참값
    + list(range(116, 152))             # 각속도 벡터 (회전 차분 근사) -> p q r
    + list(range(152, 182))             # 가속도 벡터 (속도 차분 근사) -> nx ny nz
    + [203, 204, 207]                   # v1 선회율 · 상대 가속 근사 -> 참값 선회율 · 가속도
    + [215, 216]                        # v1 하중 근사 -> nz
    + list(range(232, 238))             # G 미터 근사 -> nx ny nz
    + [238, 239, 240, 241]              # 선회 반경 · Ps 근사 -> 참값 곡률 · Ps
    + [327, 328]                        # 상대 nz (근사) 이동평균
    + [339, 340, 341, 342]              # Ps (근사) 이동평균
    + [363, 364])))                     # 양력 여유 (근사 G) -> 양력 예산 칸의 G 여유
#: 교수님 환경 급유 램프 (`docs/교수님_기말환경.md` 3 절): 연료 = min(FUEL_MAX, FUEL0 + FUEL_RATE x 경과 초)
FUEL0_LBS, FUEL_RATE_LBS, FUEL_MAX_LBS, EMPTY_LBS = 3000.0, 90.74, 12954.0, 17630.0
#: v5 남은 시간 · 경기장 눈금
T_REF_S, ARENA_R_M = 180.0, 50_000.0


def mass_ratio(t_s):
    """경과 시간 [s] -> 무게 비율 (최대 무게 = 1).  numpy · torch 둘 다 받는다."""
    fuel = (FUEL0_LBS + FUEL_RATE_LBS * t_s)
    fuel = fuel.clip(max=FUEL_MAX_LBS) if hasattr(fuel, "clip") else min(FUEL_MAX_LBS, fuel)
    return (EMPTY_LBS + fuel) / (EMPTY_LBS + FUEL_MAX_LBS)
#: 관측 정규화 (v2).  SB3 `VecNormalize` 와 같은 값이다.
NORM_CLIP = 10.0
NORM_EPS = 1e-8


def frame_stack(version: int) -> int:
    return FRAME_STACKS[int(version)]


def obs_module(version: int):
    """그 판의 관측 모듈 (`State`, `DIM`, `NAMES`)."""
    return {1: my_observation, 2: my_observation_v2, 3: my_observation_v3,
            4: my_observation_v2, 5: my_observation_v2, 6: my_observation_v3,
            7: my_observation_v3, 8: my_observation_v8, 9: my_observation_v9,
            10: my_observation_v9, 11: my_observation_v11, 12: my_observation_v11, 13: my_observation_v13}[int(version)]


def obs_dim(version: int) -> int:
    return int(obs_module(version).DIM)


def priv_dim(version: int) -> int:
    """관측 뒤에 붙는 칸 수.  v2 · v3 는 특권 18 (가치망만), v4 는 특권 18 + 원시 22 (정책망도)."""
    v = int(version)
    if v in (9, 10, 11, 12, 13):
        return int(my_observation_v9.PRIV_DIM)      # 판 9 -- 가치망 특권 14 칸 (정책 입력 94 칸 뒤)
    return (PRIV_DIM + RAW_DIM if v == 4 else PRIV_DIM + EXTRA_DIMS[v] if v in EXTRA_DIMS
            else PRIV_DIM if v >= 2 else 0)


def sees_extra(version: int) -> bool:
    """정책망이 뒤 칸(`priv_dim`)까지 보는 판인가 -- v4 (전부), v5 (특권 18 은 빼고).  상대 좌석도 그 폭을 받는다."""
    return int(version) in (4, 5, 6, 7, 8)


def normed(version: int) -> bool:
    """v2 계열 -- 정규화 버퍼 · 특권 가치망 · aux v2 · 융합 커널을 쓰는 판 (v2, v3)."""
    return int(version) >= 2


def policy_width(version: int) -> int:
    """정책(모델) 입력 폭 = 관측 x 프레임 + 특권."""
    return obs_dim(version) * frame_stack(version) + priv_dim(version)


def make_state(version: int, t_max: float | None = None, dt: float | None = None):
    """그 판의 관측 `State`."""
    return obs_module(version).State(dt=dt, t_max=t_max)


def make_stacker(version: int) -> "FrameStacker":
    return FrameStacker(n_stack=frame_stack(version), gap=frame_gap(version))


#: 프레임 간격 (11-29 사용자 "3 x 4 로 더 보게") -- 판 10 은 0 · 3 · 6 · 9 스텝 전 (20 Hz 로 0.45 초)
FRAME_GAPS = {10: 3}


def frame_gap(version: int) -> int:
    return int(FRAME_GAPS.get(int(version), 1))


def policy_input(x: np.ndarray, version: int) -> np.ndarray:
    """정책만 쓰는 경로(채점·상대·맞대결)의 입력 한 줄.  v1 은 그대로.

    v2 는 (1) 특권 칸을 0 으로 채우고 (`pad_priv`), (2) **fp16 으로 반올림**한다 --
    학습 때 정책이 본 값이 fp16 반올림 값이다 (`gpu/train_gpu._GpuBuffer.frame_dtype`).
    """
    if int(version) == 1:
        return x
    y = pad_priv(x, version)
    return y.astype(np.float16).astype(np.float32)


def pad_priv(x: np.ndarray, version: int) -> np.ndarray:
    """정책만 쓰는 경로(채점·상대·맞대결)에서 특권 칸을 0 으로 채운다.

    정책망은 그 칸을 **안 본다** (`ObsNorm.keep`) -- 0 이든 무엇이든 행동이 비트
    단위로 같다 (`gpu/train_gpu.py --selftest` 의 "특권 입력 차단" 이 잰다).  폭만
    맞춰 주는 것이다 (SB3 `predict` 가 관측 공간 폭을 검사한다).
    """
    k = priv_dim(version)
    if not k:
        return x
    return np.concatenate((np.asarray(x, dtype=np.float32), np.zeros(k, np.float32)))


def version_of(obj) -> int:
    """모델·정책의 관측 판.  속성 `obs_version` 이 먼저, 없으면 입력 폭으로.

    v1 체크포인트(`runs/g0probe/last.zip` 등)는 속성이 없고 폭이 49 x 4 = 196 이다.
    v2 · v3 는 모델 속성(`train_gpu.build` 가 심는다 -- zip 에 들어간다)과 정책 클래스
    속성(`V2Policy.obs_version`, `V3Policy.obs_version`)이 둘 다 있다.

    v3 는 **폭도 본다** -- 관측 v3 가 합쳐지기 전에 v2 관측(343)으로 만든 시험용 v3
    체크포인트를 관측 v3(389)로 돌리면 폭이 안 맞는다.  여기서 소리 내어 죽는다.
    """
    for o in (obj, getattr(obj, "policy", None)):
        v = getattr(o, "obs_version", None) if o is not None else None
        if v in VERSIONS:
            v = int(v)
            if v >= 3:
                w = int(obj.observation_space.shape[0])
                if w != policy_width(v):
                    raise ValueError(
                        f"관측 v{v} 체크포인트의 입력 폭 {w} 이 지금 관측 v{v} 폭 "
                        f"{policy_width(v)} 과 다르다 -- 관측 v3 가 합쳐지기 전(v2 관측 "
                        f"343)에 만든 체크포인트이거나 관측 v3 가 바뀌었다")
            return v
    width = int(obj.observation_space.shape[0])
    for v in (1, 2):
        if width == policy_width(v):
            return v
    raise ValueError(f"관측 판을 모르는 입력 폭 {width} "
                     f"(v1 {policy_width(1)}, v2 {policy_width(2)})")


class ObsNorm(BaseFeaturesExtractor):
    """관측 정규화 -- running mean/var 를 **정책 모듈 안의 버퍼**로 든다 (v2).

    버퍼라서 `state_dict` 에 실린다 -- 체크포인트·리그 스냅샷(`StackedActor`)·착취자
    복제·채점 봇이 **따로 챙기지 않아도** 같은 통계를 쓴다.  얼린 상대는 얼린 통계를
    쓰고, 학습자는 자기 롤아웃으로만 갱신한다 (`update_obs_norm`).

        mean, var, count   float64 누적 (Chan 병합)
        shift, scale       float32 -- 순전파가 읽는 값.  scale = 1 / sqrt(var + eps)
        keep               bool -- False 인 칸은 0 으로 낸다 (정책 쪽의 특권 칸)

    출력 = where(keep, clip((x - shift) * scale, +-10), 0).  폭은 입력과 같다 --
    SB3 `MlpExtractor` 가 pi / vf 에 **한 폭**만 받으므로 정책 쪽도 특권 칸을 잘라
    내지 않고 0 으로 가린다.  0 을 곱한 항은 정확히 0 이라 정책 출력은 특권 입력과
    **비트 단위로** 무관하다.

    갱신 전 초기값(mean 0, var 1)은 항등이다 -- 첫 롤아웃은 정규화 없이 모인다.
    """

    def __init__(self, observation_space, priv_dim: int = 0) -> None:
        w = int(observation_space.shape[0])
        super().__init__(observation_space, features_dim=w)
        self.priv = int(priv_dim)
        self.register_buffer("mean", torch.zeros(w, dtype=torch.float64))
        self.register_buffer("var", torch.ones(w, dtype=torch.float64))
        self.register_buffer("count", torch.full((), 1e-4, dtype=torch.float64))
        self.register_buffer("shift", torch.zeros(w))
        self.register_buffer("scale", torch.ones(w))
        self.register_buffer("keep", torch.ones(w, dtype=torch.bool))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        z = ((obs.float() - self.shift) * self.scale).clamp(-NORM_CLIP, NORM_CLIP)
        return torch.where(self.keep, z, torch.zeros_like(z))


class V2Body(MlpExtractor):
    """v2 몸통 -- `MlpExtractor` 와 같은 층·같은 이름, 순전파만 **한 지점**으로.

    롤아웃(`policy(obs)`, `predict_values`)과 업데이트(`train_gpu._Slot._step`)가
    모두 `forward_actor` / `forward_critic` -> `run_pi` / `run_vf` 를 탄다.  정밀도
    (bf16 autocast, `gpu/precision_v2.wrap_body`)는 **이 둘만** 갈아 끼운다
    (`bind_precision`) -- 두 경로가 같은 래퍼를 타야 PPO 첫 미니배치의 ratio 가
    1 이다.  logits·log_prob·손실·정규화(추출기)는 이 밖이라 fp32 로 남는다.
    갈아 끼우지 않으면 그대로 부른다 (fp32/TF32).  저장 zip 에는 안 들어간다.
    """

    def forward_actor(self, features: torch.Tensor) -> torch.Tensor:
        return self.run_pi(features)

    def forward_critic(self, features: torch.Tensor) -> torch.Tensor:
        return self.run_vf(features)

    def run_pi(self, x: torch.Tensor) -> torch.Tensor:
        return self.policy_net(x)

    def run_vf(self, x: torch.Tensor) -> torch.Tensor:
        return self.value_net(x)


def bind_precision(policy, P) -> None:
    """v2 정책의 몸통 둘을 `precision_v2.wrap_body` 로 감싼다 (학습 프로세스만).

    `P` 가 꺼져 있으면 `wrap_body` 가 받은 것을 그대로 돌려줘 아무 일도 안 한다.
    v1 정책(기본 `MlpExtractor`)에는 손대지 않는다.
    """
    mx = getattr(policy, "mlp_extractor", None)
    if not isinstance(mx, V2Body):
        return
    mx.run_pi = P.wrap_body(mx.policy_net.forward)
    mx.run_vf = P.wrap_body(mx.value_net.forward)


class FactorCategoricalDistribution:
    """기수 · 속도를 **따로** 고르는 분포 (12-01 사용자 "기수 · 속도 출력 분리, 각각 argmax", `my_actions.FACTOR`).

    머리 출력 `nh + nv` 칸 = [기수 logits | 속도 logits].  행동은 하나의 번호 `기수 x nv + 속도` (격자 칸 번호와 같은 규칙)
    라 버퍼 · 환경 · 리그 기록은 그대로다.  log_prob = 두 칸의 log 확률 합, 엔트로피 = 두 엔트로피 합,
    결정론 = 기수 argmax + 속도 확률 평균에 가장 가까운 칸 (12-01 사용자 "속도 argmax 쓰면 안 돼").
    SB3 `Distribution` 의 쓰는 칸만 (`proba_distribution` · `log_prob` · `entropy` · `sample` · `mode` · `get_actions`)."""

    def __init__(self, nh: int, nv: int) -> None:
        self.nh, self.nv = int(nh), int(nv)
        self.lh = self.lv = None

    def proba_distribution_net(self, latent_dim: int):
        return nn.Linear(latent_dim, self.nh + self.nv)

    def proba_distribution(self, action_logits):
        self.lh = F.log_softmax(action_logits[..., :self.nh].float(), -1)
        self.lv = F.log_softmax(action_logits[..., self.nh:].float(), -1)
        return self

    def log_prob(self, actions):
        a = actions.reshape(-1).long()
        return (self.lh.gather(-1, torch.div(a, self.nv, rounding_mode="floor")[:, None]).squeeze(-1)
                + self.lv.gather(-1, (a % self.nv)[:, None]).squeeze(-1))

    def entropy(self):
        return -(self.lh.exp() * self.lh).sum(-1) - (self.lv.exp() * self.lv).sum(-1)

    def sample(self):
        # 한 표본 multinomial 과 같은 길 -- argmax(p / Exp(1)) (CUDA 그래프 안에서 돈다)
        ph, pv = self.lh.exp(), self.lv.exp()
        ih = (ph / torch.empty_like(ph).exponential_(1)).argmax(-1)
        iv = (pv / torch.empty_like(pv).exponential_(1)).argmax(-1)
        return ih * self.nv + iv

    def mode(self):
        # 12-01 사용자 "속도 argmax 쓰면 안 돼": 결정론 = 기수 argmax + 속도는 확률 평균에 가장 가까운 칸 (`league.pick_act` 와 같은 규칙).
        # 속도를 가속 · 감속 섞기로 조절하는 정책에서 argmax 는 한쪽 끝만 골라 팀6 승 83 % (평균 칸 95 %)
        import my_actions as ACT
        iv = self.lv.argmax(-1)
        # 12-02 속도 3 칸 (감속 · 유지 · 가속) 이면 argmax -- 평균 칸 규칙은 감속 · 가속이 비슷하면 확률 0 인 "유지" 를 고른다
        if ACT.FACTOR and (self.nh, self.nv) == (ACT.NH, ACT.NV) and self.nv > 3:
            V = torch.tensor([float(ACT.TABLE[j][1]) for j in range(self.nv)], device=self.lv.device, dtype=torch.float32)
            ev = (self.lv.exp() * V).sum(-1)
            iv = (ev[..., None] - V).abs().argmin(-1)
        return self.lh.argmax(-1) * self.nv + iv

    def get_actions(self, deterministic: bool = False):
        return self.mode() if deterministic else self.sample()

    def actions_from_params(self, action_logits, deterministic: bool = False):
        self.proba_distribution(action_logits)
        return self.get_actions(deterministic=deterministic)

    def log_prob_from_params(self, action_logits):
        actions = self.actions_from_params(action_logits)
        return actions, self.log_prob(actions)

    @property
    def distribution(self):
        """격자 칸 전부의 결합 분포 (`probs` (B, nh x nv)) -- 분석 도구용 (학습 경로는 안 쓴다)."""
        joint = (self.lh[:, :, None] + self.lv[:, None, :]).reshape(self.lh.shape[0], -1)
        return torch.distributions.Categorical(logits=joint, validate_args=False)

    @distribution.setter
    def distribution(self, value) -> None:
        """학습 경로가 분포를 비울 때 (`= None`) -- 들고 있는 log 확률을 놓는다."""
        if value is None:
            self.lh = self.lv = None


def factor_lp_ent(logits, actions, nh: int, nv: int):
    """분리 머리 logits (M, nh + nv) 와 행동 번호 (M,) -> (log_prob (M,), 엔트로피 (M,)).  `train_gpu._Slot._step` 이 쓴다."""
    lh = F.log_softmax(logits[:, :nh].float(), -1)
    lv = F.log_softmax(logits[:, nh:nh + nv].float(), -1)
    a = actions.reshape(-1).long()
    lp = (lh.gather(-1, torch.div(a, nv, rounding_mode="floor")[:, None]).squeeze(-1)
          + lv.gather(-1, (a % nv)[:, None]).squeeze(-1))
    ent = -(lh.exp() * lh).sum(-1) - (lv.exp() * lv).sum(-1)
    return lp, ent


#: 출발별 머리 (12-02 사용자 "B 번 -- 몸통 하나 + 출발마다 머리") -- 판 13 관측의 출발 칸 (108 ~ 114: 나란히 서 · 나란히 동 ·
#: 쫓음 · 쫓김 · 정면 · 그 외 · 좌우) 을 4 갈래로: 0 나란히 (서 · 동 · 그 외), 1 추격 쫓음, 2 추격 쫓김, 3 정면.
#: 사용자 "나란히 둘로 나눌 필요 없고 바둑판 (그 외) 도 필요 없다" -- 출발 칸 7 개는 몸통 입력에서 가리고 머리 고르기에만 쓴다.
ROUTE_K = 4
ROUTE_COLS = (108, 109, 110, 111, 112, 113, 114)


def route_onehot(obs: torch.Tensor) -> torch.Tensor:
    """원래 관측 (정규화 전, (..., 판 13 폭)) -> (..., 4) 출발 갈래 원-핫 (float32)."""
    x = obs.float()
    b, a, h = x[..., 110], x[..., 111], x[..., 112]
    rest = (1.0 - (b + a + h)).clamp(0.0, 1.0)                 # 나란히 서 · 동 · 그 외 (정해진 판은 정확히 하나가 1)
    return torch.stack([rest, b, a, h], -1)


class RoutedObsNorm(ObsNorm):
    """`ObsNorm` 출력 뒤에 출발 갈래 원-핫 4 칸 (원래 관측에서) 을 붙인다 -- 몸통은 앞 `w` 칸, 머리는 뒤 4 칸으로 고른다."""

    def __init__(self, observation_space, priv_dim: int = 0) -> None:
        super().__init__(observation_space, priv_dim=priv_dim)
        self._features_dim = int(observation_space.shape[0]) + ROUTE_K

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.cat([super().forward(obs), route_onehot(obs)], -1)


class RoutedBody(V2Body):
    """출발별 머리용 몸통 -- 입력 뒤 4 칸 (갈래) 은 몸통에 안 넣고 잠재 벡터 뒤에 그대로 붙인다 (잠재 = 512 + 4)."""

    def __init__(self, feature_dim: int, net_arch, activation_fn, device="auto") -> None:
        super().__init__(feature_dim - ROUTE_K, net_arch=net_arch, activation_fn=activation_fn, device=device)
        self.latent_dim_pi += ROUTE_K
        self.latent_dim_vf += ROUTE_K

    def forward_actor(self, features: torch.Tensor) -> torch.Tensor:
        return torch.cat([self.run_pi(features[..., :-ROUTE_K]), features[..., -ROUTE_K:].to(features.dtype)], -1)

    def forward_critic(self, features: torch.Tensor) -> torch.Tensor:
        return torch.cat([self.run_vf(features[..., :-ROUTE_K]), features[..., -ROUTE_K:].to(features.dtype)], -1)


class RoutedLinear(nn.Module):
    """갈래마다 따로인 선형 머리 -- 가중치 (k x 출력, 잠재), 입력 = [잠재 | 갈래 원-핫 k] -> (…, 출력).  `weight` · `bias` 이름은
    `nn.Linear` 와 같게 둔다 (저장 · 옵티마이저 · 분석 도구).  갈래 원-핫이 정확히 하나만 1 이라 고른 머리의 출력과 같다."""

    def __init__(self, in_features: int, out_features: int, k: int = ROUTE_K) -> None:
        super().__init__()
        self.k, self.out_per, self.in_features = int(k), int(out_features), int(in_features)
        #: 머리 폭 판단 (`train_gpu` 의 묶음 커널 길) 이 읽는다 -- 갈래 머리는 묶음 커널을 안 탄다 (`routed`)
        self.out_features = int(out_features)
        self.routed = True
        self.weight = nn.Parameter(torch.empty(self.k * self.out_per, self.in_features))
        self.bias = nn.Parameter(torch.zeros(self.k * self.out_per))
        nn.init.orthogonal_(self.weight, gain=0.01)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h, r = z[..., :-self.k], z[..., -self.k:]
        y = F.linear(h, self.weight, self.bias).reshape(*h.shape[:-1], self.k, self.out_per)
        return (y * r.to(y.dtype)[..., None]).sum(-2)


def head_factor(sd_or_policy):
    """분리 머리면 (nh, nv), 아니면 None -- state_dict (`act_factor` 버퍼) 또는 정책."""
    if not isinstance(sd_or_policy, dict):
        # 정책은 파이썬 값으로 (`V2Policy._fact`) -- 버퍼 (cuda) 를 읽으면 CUDA 그래프 캡처 안에서 동기화로 깨진다
        return getattr(sd_or_policy, "_fact", None)
    t = sd_or_policy.get("act_factor")
    if t is None:
        return None
    return int(t[0]), int(t[1])


class V2Policy(ActorCriticPolicy):
    """v2 정책: 정규화 추출기 둘(pi / vf) + 정책 쪽 특권 칸 가림.

    SB3 가 비공유 추출기를 둘 세우고(`share_features_extractor=False`) 이 생성자가
    **정책 쪽** 추출기의 마지막 `priv_dim` 칸을 가린다.  가치망은 전부 본다.
    zip 에는 이 클래스가 모듈 경로(`my_network.V2Policy`)로 들어간다 -- 읽는 쪽은
    `my_network` 를 임포트할 수 있어야 한다 (`policy.py` 가 모듈 스코프에서 한다).
    """

    obs_version = 2

    def __init__(self, observation_space, action_space, lr_schedule,
                 priv_dim: int = 0, act_grid=None, act_factor=None, route_heads: int = 0, **kw) -> None:
        #: 출발별 머리 (판 13 만, `RoutedLinear`) -- 0 이면 머리 하나 (옛 동작)
        self._route = int(route_heads or 0)
        if self._route and self._route != ROUTE_K:
            raise ValueError(f"출발 갈래는 {ROUTE_K} 개 -- route_heads={self._route}")
        kw["features_extractor_class"] = RoutedObsNorm if self._route else ObsNorm
        kw["features_extractor_kwargs"] = dict(priv_dim=int(priv_dim))
        super().__init__(observation_space, action_space, lr_schedule, **kw)
        self.priv_dim = int(priv_dim)
        if self.priv_dim:
            self.pi_features_extractor.keep[-self.priv_dim:] = False
        if self._route:
            if int(observation_space.shape[0]) <= max(ROUTE_COLS):
                raise ValueError("출발별 머리는 판 13 관측 (출발 칸 108 ~ 114) 에만")
            # 출발 칸 7 개는 몸통이 안 본다 (머리 고르기에만) -- 가치망 쪽은 그대로 본다
            self.pi_features_extractor.keep[list(ROUTE_COLS)] = False
            n_act = int(action_space.n)
            self.action_net = RoutedLinear(self.mlp_extractor.latent_dim_pi - ROUTE_K, n_act).to(self.device)
            self.value_net = RoutedLinear(self.mlp_extractor.latent_dim_vf - ROUTE_K, 1).to(self.device)
            nn.init.orthogonal_(self.value_net.weight, gain=1.0)
            self.register_buffer("route_k", torch.tensor([ROUTE_K], dtype=torch.int64, device=self.device))
            self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)
        if act_grid is not None:
            # 잘게 자른 행동 격자 (`my_actions`) -- 칸마다 [-1, 1] 두 값.  버퍼라 체크포인트 · 스냅샷에 실린다.
            u = torch.as_tensor(ACT.unit_table(*act_grid), dtype=torch.float32)
            if int(action_space.n) != int(u.shape[0]):
                raise ValueError(f"행동 머리 {int(action_space.n)} 칸과 격자 {int(u.shape[0])} 칸이 다르다")
            self.register_buffer("act_table", u.to(self.device))
        if act_factor is not None:
            # 기수 · 속도 분리 머리 (`FactorCategoricalDistribution`) -- 결합 칸 수 nh x nv 는 행동 번호 범위, 머리는 nh + nv
            nh, nv = int(act_factor[0]), int(act_factor[1])
            if nh * nv != int(action_space.n):
                raise ValueError(f"분리 머리 {nh} x {nv} 가 행동 칸 {int(action_space.n)} 과 다르다")
            self.action_dist = FactorCategoricalDistribution(nh, nv)
            self.action_net = self.action_dist.proba_distribution_net(self.mlp_extractor.latent_dim_pi).to(self.device)
            nn.init.orthogonal_(self.action_net.weight, gain=0.01)
            nn.init.zeros_(self.action_net.bias)
            self.register_buffer("act_factor", torch.tensor([nh, nv], dtype=torch.int64, device=self.device))
            self._fact = (nh, nv)
            self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)

    def _build_mlp_extractor(self) -> None:
        body = RoutedBody if getattr(self, "_route", 0) else V2Body
        self.mlp_extractor = body(self.features_dim, net_arch=self.net_arch,
                                  activation_fn=self.activation_fn,
                                  device=self.device)

    def _get_action_dist_from_latent(self, latent_pi):
        if isinstance(self.action_dist, FactorCategoricalDistribution):
            return self.action_dist.proba_distribution(self.action_net(latent_pi))
        return super()._get_action_dist_from_latent(latent_pi)


class V4Policy(V2Policy):
    """v4 정책 -- v2 와 같은 몸통, 뒤 40 칸(특권 + 원시)을 **정책망도 본다** (가림 없음)."""

    obs_version = 4

    def __init__(self, observation_space, action_space, lr_schedule,
                 priv_dim: int = 0, **kw) -> None:
        super().__init__(observation_space, action_space, lr_schedule, priv_dim=priv_dim, **kw)
        self.pi_features_extractor.keep.fill_(True)


class V5Policy(V2Policy):
    """v5 정책 -- v2 몸통, 뒤 43 칸 중 39 채널 가공 25 칸은 정책망도 보고 특권 18 칸은 가린다."""

    obs_version = 5

    def __init__(self, observation_space, action_space, lr_schedule,
                 priv_dim: int = 0, **kw) -> None:
        super().__init__(observation_space, action_space, lr_schedule, priv_dim=priv_dim, **kw)
        k = self.pi_features_extractor.keep
        k.fill_(True)
        b = obs_dim(5)
        k[b:b + PRIV_DIM] = False


class V6Policy(V5Policy):
    """v6 정책 -- v2 몸통, 관측 v3 389 + 39 채널 가공 25 + 양력 예산 6 은 보고 특권 18 은 가린다."""

    obs_version = 6

    def __init__(self, observation_space, action_space, lr_schedule,
                 priv_dim: int = 0, **kw) -> None:
        V2Policy.__init__(self, observation_space, action_space, lr_schedule, priv_dim=priv_dim, **kw)
        k = self.pi_features_extractor.keep
        k.fill_(True)
        b = obs_dim(6)
        k[b:b + PRIV_DIM] = False


def apply_obs_drop(policy) -> int:
    """`AIRCOMBAT_OBS_DROP` (json, {"drop": [칸 번호...]}) 의 칸을 정책망에서 가린다 (11-24 효율 관측 실험).

    `keep` 버퍼를 바로 고치므로 체크포인트 · 제출(`my_submit` 의 keep)에 그대로 실린다.
    `set_parameters` 가 keep 을 되돌리므로 실은 뒤에 다시 부른다.  가치망은 그대로 다 본다."""
    import json as _json
    f = os.environ.get("AIRCOMBAT_OBS_DROP")
    if not f:
        return 0
    drop = _json.loads(Path(f).read_text(encoding="utf-8"))["drop"]
    k = policy.pi_features_extractor.keep
    k[torch.as_tensor(drop, dtype=torch.long, device=k.device)] = False
    return len(drop)


class V8Policy(V6Policy):
    """v8 정책 -- 판 6 과 같고 관측의 고도 칸 둘만 직선 0 ~ 1 (`my_observation_v8`, 2026-11-19 사용자 결정)."""

    obs_version = 8

    def __init__(self, *a, **kw) -> None:
        super().__init__(*a, **kw)
        apply_obs_drop(self)


class V9Policy(V2Policy):
    """v9 정책 -- 합성 관측 94 칸 (`my_observation_v9`) 을 보고, 뒤의 가치망 특권 14 칸은 가린다 (판 2 와 같은 배치)."""

    obs_version = 9


class V10Policy(V2Policy):
    """v10 정책 -- 판 9 관측 94 칸 x 4 프레임 [o_{t-3} | o_{t-2} | o_{t-1} | o_t] (판 시작 앞 프레임 0) + 가린 특권 14."""

    obs_version = 10


class V11Policy(V2Policy):
    """v11 정책 -- 판 11 관측 108 칸 (판 9 94 + 고도 · 경계 · 상대 명령 시차 14, `my_observation_v11`) + 가린 특권 14."""

    obs_version = 11


class V13Policy(V2Policy):
    """v13 정책 -- 판 13 관측 115 칸 (판 11 108 + 대회 출발 7, `my_observation_v13`) + 가린 특권 14.  몸통 · 머리는 판 11 그대로
    (출발 칸은 첫 층에 들어간다 -- 판 11 모델을 넓히면 그 열이 0 으로 시작, `tools_v11/to_v13.py`)."""

    obs_version = 13


def base_version(version: int) -> int:
    """관측을 만드는 판 (판 10 은 판 9 관측을 겹쳐 쌓은 것, 판 12 는 판 11 관측 + LayerNorm · SiLU 잔차 몸통)."""
    return 9 if int(version) == 10 else 11 if int(version) == 12 else int(version)


class V7Policy(V5Policy):
    """v7 정책 -- 판 6 입력 + 참값 가공 8, 근사 재구성 97 칸(`MASK7`)은 정책 · 가치망 둘 다 가리고 특권 18 은 정책만 가린다."""

    obs_version = 7

    def __init__(self, observation_space, action_space, lr_schedule,
                 priv_dim: int = 0, **kw) -> None:
        V2Policy.__init__(self, observation_space, action_space, lr_schedule, priv_dim=priv_dim, **kw)
        b = obs_dim(7)
        m = torch.tensor(MASK7, dtype=torch.long)
        k = self.pi_features_extractor.keep
        k.fill_(True)
        k[b:b + PRIV_DIM] = False
        k[m] = False
        kv = self.vf_features_extractor.keep
        kv.fill_(True)
        kv[m] = False


class ResTanhMLP(nn.Module):
    """v3 몸통 하나 -- 폭 `width`, 층 `depth`, 층 사이 잔차.

        h1      = tanh(W1 x + b1)
        h_{k+1} = h_k + tanh(W_{k+1} h_k + b_{k+1})        (k = 1 .. depth-1)

    `lins.{i}` 가 i 번째 층 (state_dict 키 `mlp_extractor.policy_net.lins.0.weight` 꼴 --
    `gpu/league.StackedActor` · `gpu/fused_policy` 가 이 이름으로 층을 찾는다).  h_k 의 절댓값은
    tanh k 개의 합이라 **k 이하**다 -- FP8 커널이 이 상한으로 고정 스케일을 잡는다
    (`gpu/fused_mlp.bound`).
    """

    def __init__(self, d_in: int, width: int, depth: int) -> None:
        super().__init__()
        self.lins = nn.ModuleList([nn.Linear(int(d_in), int(width))]
                                  + [nn.Linear(int(width), int(width))
                                     for _ in range(int(depth) - 1)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.tanh(self.lins[0](x))
        for lin in self.lins[1:]:
            h = h + torch.tanh(lin(h))
        return h


class V3Body(V2Body):
    """v3 몸통 둘 (pi, vf) -- `ResTanhMLP`.  순전파 한 지점(`run_pi`/`run_vf`)은 v2 와 같다."""

    def __init__(self, feature_dim: int, net_arch, activation_fn, device="auto") -> None:
        nn.Module.__init__(self)
        from stable_baselines3.common.utils import get_device
        if activation_fn is not nn.Tanh:
            raise ValueError(f"v3 몸통은 tanh 전용이다: {activation_fn}")
        widths = list(net_arch)
        if len(set(widths)) != 1:
            raise ValueError(f"v3 잔차 몸통은 폭이 같아야 한다: {widths}")
        dev = get_device(device)
        self.policy_net = ResTanhMLP(feature_dim, widths[0], len(widths)).to(dev)
        self.value_net = ResTanhMLP(feature_dim, widths[0], len(widths)).to(dev)
        self.latent_dim_pi = self.latent_dim_vf = widths[0]


class V3Policy(V2Policy):
    """v3 정책 -- v2 와 같고 몸통만 `V3Body` (1024 x 4 + 잔차).

    초기화는 SB3 기본 그대로다 (몸통 모든 층 직교 sqrt 2, 행동 머리 0.01, 가치 머리 1).
    **잔차 가지를 작게 시작하는 꼴(ReZero 류)은 재 보고 버렸다** -- 실제 롤아웃 상태 41 만 개에서
    v2 170B 정책을 증류(Adam 3e-4, 1,500 스텝, 씨앗 둘)하면 둘째 층부터 이득을
    sqrt2 / 1.0 / 0.5 / 0 으로 두었을 때 KL 0.240 / 0.244 / 0.264 / 0.281 (v2 몸통 0.253),
    가치 MSE 0.013 / 0.013 / 0.018 / 0.039 (v2 0.019).  작게 시작할수록 느리다
    (`docs/학습_루프_속도.md` 12 절).
    """

    obs_version = 3

    def _build_mlp_extractor(self) -> None:
        self.mlp_extractor = V3Body(self.features_dim, net_arch=self.net_arch,
                                    activation_fn=self.activation_fn,
                                    device=self.device)


class ResLNSiLUMLP(nn.Module):
    """판 12 몸통 하나 (11-30 계획 T5-3) -- 폭 `width`, 층 `depth`, 층마다 LayerNorm · SiLU, 층 사이 잔차.

        h1      = silu(LN_1(W1 x + b1))
        h_{k+1} = h_k + silu(LN_{k+1}(W_{k+1} h_k + b_{k+1}))      (k = 1 .. depth-1)

    키는 `ResTanhMLP` 와 같은 `lins.{i}` 에 `norms.{i}` (LayerNorm weight · bias) 가 더 있다 --
    `gpu/league.StackedActor` 가 `norms` 가 있으면 이 꼴로 돈다.  tanh 융합 커널 (`gpu/fused_policy`) 은 못 탄다
    (`--no-v2-fused` 로 학습).  긴 학습에서 tanh 포화 · 가소성 상실을 줄이려는 구조 (외부 검토안 C-3).
    """

    def __init__(self, d_in: int, width: int, depth: int) -> None:
        super().__init__()
        self.lins = nn.ModuleList([nn.Linear(int(d_in), int(width))]
                                  + [nn.Linear(int(width), int(width)) for _ in range(int(depth) - 1)])
        self.norms = nn.ModuleList([nn.LayerNorm(int(width)) for _ in range(int(depth))])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.norms[0](self.lins[0](x)))
        for lin, ln in zip(self.lins[1:], self.norms[1:]):
            h = h + F.silu(ln(lin(h)))
        return h


class V12Body(V2Body):
    """판 12 몸통 둘 (pi, vf) -- `ResLNSiLUMLP`."""

    def __init__(self, feature_dim: int, net_arch, activation_fn, device="auto") -> None:
        nn.Module.__init__(self)
        from stable_baselines3.common.utils import get_device
        widths = list(net_arch)
        if len(set(widths)) != 1:
            raise ValueError(f"판 12 잔차 몸통은 폭이 같아야 한다: {widths}")
        dev = get_device(device)
        self.policy_net = ResLNSiLUMLP(feature_dim, widths[0], len(widths)).to(dev)
        self.value_net = ResLNSiLUMLP(feature_dim, widths[0], len(widths)).to(dev)
        self.latent_dim_pi = self.latent_dim_vf = widths[0]


class V12Policy(V2Policy):
    """판 12 정책 (11-30 계획 T5-3) -- 판 11 관측 108 + 가린 특권 14, 몸통 LayerNorm · SiLU 잔차 512 x 3.
    옵티마이저는 AdamW (weight decay `WEIGHT_DECAY_V12`, `train_gpu.build`)."""

    obs_version = 12

    def _build_mlp_extractor(self) -> None:
        self.mlp_extractor = V12Body(self.features_dim, net_arch=self.net_arch,
                                     activation_fn=self.activation_fn, device=self.device)


#: 판 12 의 weight decay (AdamW, 외부 검토안 C-3)
WEIGHT_DECAY_V12 = float(os.environ.get("AIRCOMBAT_WEIGHT_DECAY", "1e-4"))


@torch.no_grad()
def update_obs_norm(policy, frames: torch.Tensor, sums=None) -> None:
    """정규화 통계를 롤아웃 `frames` (T, B, W) 로 한 번 갱신한다 (v2, 제자리).

    **PPO 업데이트가 끝난 뒤, 다음 collect 전에** 부른다 -- collect 와 update
    사이에 바꾸면 같은 관측에 대한 log-prob 가 달라져 ratio 가 어긋난다.
    합과 제곱합을 **스텝마다** float64 로 모은다 (한 번에 float64 로 올리면
    65,472 x 96 x 343 이 11 GB 다).  갱신은 전부 `copy_` -- CUDA 그래프가 이
    버퍼 주소를 박아 두고 읽는다.

    `sums` 를 주면 (열 합, 열 제곱합) fp64 를 그것으로 쓴다 -- GPU 학습은 커널 하나로 낸다
    (`gpu/fused_rollout.colstats`, 합산 순서만 달라 끝자리가 드물게 갈린다).  뒤 식은 같다.
    """
    if not isinstance(policy, V2Policy):
        return
    # 11-30 계획 T1-3: `AIRCOMBAT_NORM_FREEZE=1` 이면 통계를 그대로 둔다 (이어 학습 -- 제출본 78,000 은 누적 2.1e11 스텝이라
    # 이터 하나가 통계를 2e-5 만 옮기므로 사실상 이미 고정이다.  남은 작은 흔들림까지 없앤다)
    if os.environ.get("AIRCOMBAT_NORM_FREEZE", "0") == "1":
        return
    T, B, W = frames.shape
    if sums is not None:
        s1, s2 = sums
    else:
        s1 = torch.zeros(W, device=frames.device, dtype=torch.float64)
        s2 = torch.zeros_like(s1)
        for t in range(T):
            x = frames[t].float()
            s1.add_(x.sum(0, dtype=torch.float64))
            s2.add_((x * x).sum(0, dtype=torch.float64))
    n = float(T * B)
    b_mean = s1 / n
    b_var = (s2 / n - b_mean * b_mean).clamp(min=0.0)
    # 같은 통계 버퍼를 나눠 쓰는 추출기 (공유 몸통 -- `train_gpu._shared_body_setup`) 는 한 번만 갱신한다 (11-29: 둘이 같은 shift ·
    # scale 을 서로 다른 mean · var 로 롤아웃마다 덮어써 정책 입력 눈금이 흔들렸다)
    for fe in {id(f.mean): f for f in (policy.pi_features_extractor,
                                        policy.vf_features_extractor)}.values():
        tot = fe.count + n
        delta = b_mean - fe.mean
        m2 = fe.var * fe.count + b_var * n + delta * delta * (fe.count * n / tot)
        fe.mean.add_(delta * (n / tot))
        fe.var.copy_(m2 / tot)
        fe.count.copy_(tot)
        fe.shift.copy_(fe.mean)
        fe.scale.copy_(torch.rsqrt(fe.var + NORM_EPS))


def iters_of(model) -> int:
    """지금까지 돈 **이터(롤아웃) 수**.

    **간격을 스텝으로 세면 안 된다.**  한 이터가 러너 28 x 128 = 3,584 스텝이던 CPU 와
    달리 GPU 경로는 환경 65,472 x 96 = **6,285,312 스텝**이다 (1,754 배).  "3.6 만 스텝마다
    저장" 은 CPU 에서 10 이터였는데 GPU 에서는 **이터 하나의 1/175** 지점이 된다 -- 같은
    상수가 두 경로에서 전혀 다른 뜻이 되고, 체크포인트·스냅샷·리플레이가 미친 듯이 쌓인다.

    **이터도 두 경로에서 같은 크기는 아니다.**  경험은 1,754 배 차이고, 기울기 스텝도
    CPU 는 이터당 40 회(롤아웃 3,584 / 미니배치 896 = 4 조각 x 10 에폭), GPU 는 960 회
    (6,285,312 / 65,536 = 96 조각 x 10 에폭)라 **24 배** 차이다.

    그래도 이터로 세는 이유는, 간격이 재려는 것이 "정책이 얼마나 달라졌나" 이고 그것은
    **갱신 때만** 움직이기 때문이다.  스텝은 갱신당 스텝 수가 경로마다 달라 그 대리값이
    못 된다.  대신 **숫자는 경로별로 따로 정해야 한다** -- 실제로 따로 두었다:

        CPU  `my_resume.EVERY_IT` 10   `my_selfplay.SNAPSHOT_EVERY_IT` 20   아래 14
        GPU  `gpu/train_gpu.SAVE_EVERY_IT` 10 / `REPLAY_EVERY_IT` 10
             `gpu/league.SNAPSHOT_EVERY_IT` 25 -- 🔴 **이건 하한이지 간격이 아니다.**
             실효 간격은 `league.snapshot_every(판길이)` 가 정한다:
             `max(25, ceil(1.5 x 42)) = 63` 이터 (판 하나 = 42 이터).

    한쪽 숫자를 다른 쪽에 **옮겨 적지 마라.**  옮기면 24 배 어긋난다.

    🔴 **이 독스트링 자체가 두 번 낡았다.**  처음엔 "이터는 두 경로에서 뜻이 같다" 고
    적혀 있었고 (거짓), 고쳐 적은 585 배 / 32 배 / 100 은 그 뒤 `ENVS` 4,080 -> 65,472 ·
    `N_STEPS` 64 -> 96 으로 **다시 낡았다.**  여기 숫자는 상수에서 유도되는 것이라
    상수가 움직이면 같이 움직인다 -- 상수를 고칠 때 이 칸을 같이 고쳐라.
    """
    n = int(getattr(model, "n_steps", 0)) * int(getattr(model, "n_envs", 0) or 1)
    return int(getattr(model, "num_timesteps", 0)) // n if n else 0


#: BC 정책에서 멀어지는 값 -- 손실에 `BC_ANCHOR * KL(현재 || BC)` 를 더한다.  0 이면 끈다.
#:
#: 2026-09-16 17:00 에 넣었다.  145M 스텝을 돌린 정책이 **관측을 무시하는 상수 정책**으로
#: 무너져 있었다 -- 교전 중 관측 600 개를 넣어도 행동 확률이 표준편차 0.02 안에서 고정이고
#: (BC 는 0.88), 좌선회 -30 도를 확률 0.89 로만 냈다.  거기서는 `approx_kl` 이 0.0003 까지
#: 떨어져 업데이트도 사실상 멈춘다.  가치망이 완벽해 보이는 것(EV 0.99)도 증상이다 --
#: 정책이 상수면 결과가 스폰 조건만으로 정해지므로 어드밴티지가 0 으로 수렴한다.
#:
#: BC 는 관측에 반응하는 정책이므로, 거기서 KL 로 너무 멀어지지 않게 묶어 두면 그 붕괴를
#: 막는다 (RLHF 의 참조 정책 정규화와 같은 형태).  0.02 는 약한 끈이다 -- KL 2 nats 면
#: 손실에 0.04 를 더한다.  BC 를 넘어서는 것 자체는 막지 않는다.
#: **2026-09-17: 0 으로 껐다.**  이 항은 `0.02 x KL(현재 || BC)` 를 손실에 더해 정책을 BC 쪽으로
#: 끌어당긴다.  붕괴를 막으려고 넣었고 실제로 막았지만(33M 스텝 동안 관측 반응성 0.54~1.05),
#: **동시에 "ace 를 흉내낸 한 스타일" 로 묶는 항**이다.  리그·exploiter 로 다양성을 찾으려면
#: 이 끈을 풀어야 한다.  붕괴 방지는 aux head·엔트로피 제어·`my_probe` 가 맡는다.
#:
#: 코드는 남겨 둔다 -- 0 이 아니면 그대로 동작하고, `INIT_FROM` 이 None 이면 참조가 없어
#: 자동으로 꺼진다(그때 `train/bc_anchor` 는 0 을 찍는다).
BC_ANCHOR = 0.0

#: 앵커를 **끝까지 들고 가지는 않는다.**  붕괴를 막는 끈이지만, 그대로 두면 BC 를
#: 넘어서는 것 자체를 붙잡는다.  일정은 둘로 나눈다.
#:
#: 🔴 **지금은 `BC_ANCHOR = 0` · `INIT_FROM = None` 이라 이 일정이 아예 안 돈다**
#: (`_anchor_weight` 이 첫 줄에서 0 을 돌려주고 `_anchor` 가 None 을 돌려준다).
#: 아래는 앵커를 0.02 로 되살렸을 때 무슨 일이 일어나는가의 설명이다.
#:
#:     ~ BC_ANCHOR_HOLD   가중치 그대로 (되살릴 때 쓰던 값 0.02)
#:     ~ BC_ANCHOR_END    거기서 0 까지 **선형** 감쇠
#:     그 뒤              0 -- 손실에는 안 들어간다.  다만 **재기는 계속 잰다** (아래)
#:
#: 20M 까지 유지: 앵커가 실제로 듣는다는 증거는 2026-09-16 17:00 이후 33M 스텝 동안
#: `my_probe` 반응성이 0.54~1.05 로 버틴 것 하나뿐이다.  그 측정 구간에 견줄 만한
#: 길이(20M)는 확실히 안에 두고 간다.
#:
#: 60M 에 0: 앵커 없이 무너진 실행의 반응성이 무너진 지점이 100M 근처였다.  60M 이면
#: 스냅샷 기회가 `SNAPSHOT_EVERY_IT` 기준 800 번을 넘고, 그쯤에는 정책을 정직하게 붙드는
#: 일이 BC 가 아니라 **상대풀**이어야 한다.  BC 는 ace 를 흉내낸 것일 뿐 상한이 아니다.
#:
#: 지수가 아니라 선형인 이유: 지수는 꼬리가 영원히 0 이 아니라 "이 스텝부터 앵커가
#: 없다" 를 말할 수 없다.  곡선을 읽을 때 경계가 있어야 원인을 가른다.
BC_ANCHOR_HOLD = 20_000_000
BC_ANCHOR_END = 60_000_000


# --- 탐험 하한: 엔트로피 목표 제어 -------------------------------------------
#
# BC 로 워밍스타트한 직후 정책 엔트로피가 **0.02 nats** 다 (최대 ln9 = 2.197 의 1 %).
# 거의 매번 같은 행동만 내므로 PPO 가 대안을 시도해 비교할 기회가 없고, RL 이 BC 를
# 재확인만 하다 끝난다.  고정 `ent_coef` 로는 못 잡는다는 것이 실측으로 드러났다 --
# 0.01 로 100M 스텝을 돌리자 1.84 nats(균등의 84 %)까지 풀려 상수 정책으로 붕괴했고,
# 0.003 으로 내리자 45 분 만에 0.48 로 회복했다가 계속 돌리니 0.07 까지 내려갔다.
# **같은 계수가 구간마다 반대로 작용한다.**  그래서 계수가 아니라 **엔트로피 자체**를
# 목표로 잡고, 계수는 그 목표에 붙도록 매 업데이트마다 조절한다 (SAC 의 자동 엔트로피
# 옮기면 이것이다.
#
#     ent_coef <- clip(ent_coef * exp(ENT_GAIN * (ENT_TARGET - H)), MIN, MAX)

#: 목표 엔트로피 [nats].  행동은 **이산 9 개**(heading 3 x speed 3)라 최대가 `ln 9` = 2.197 이다.
#:
#: **아래 두 문단은 0.70 을 고른 근거다 -- 지금 값은 1.40 이고 🔴 문단이 이것을 덮는다.**
#: 실측 구간으로 고른다 -- 1.84 는 붕괴, 0.07/0.02 는 탐험 없음,
#: 0.48~0.9 는 실제로 좋아지던 구간이다.  그 한가운데인 0.70 을 잡았다.
#:
#: 뜻을 숫자로: 최빈행동에 p, 나머지 8 개에 균등하면 H = 0.70 은 **p ~ 0.86** 이다
#: (p=0.85 -> 0.73, p=0.90 -> 0.53).  20 Hz 에서 약 0.35 초에 한 번 다른 수를 눌러 보는
#: 꼴이라, 격추에 필요한 4 초 추적 창 안에서도 선호 행동이 여전히 지배적이다.
#: `my_probe` 문서가 "탐색이 아니라 균등으로 풀리는 것" 이라고 적어 둔 1.1 보다 확실히 아래다
#: -- **지금 값 1.40 은 그 1.1 을 넘는다.**  `my_probe` 머리말의 1.1 은 목표가 0.70 이던
#: 때의 경보선이라, 1.40 을 쓰는 동안은 그 줄로 붕괴를 판정하면 안 된다 (아래 🔴).
#:
#: 🔴 **0.70 -> 1.40 (2026-09-17 23:00).  교전을 못 찾아서 올린다.**
#: 리그 셀프플레이를 맨바닥에서 10 억 스텝(250 이터) 돌린 결과가 이랬다:
#:
#:     최소 거리 중앙 609.7 m   (스폰 간격이 609.6 m -- **한 번도 안 가까워졌다**)
#:     WEZ 체류 중앙 0.00 초,   165 판에 격추 2 판,   판 길이 중앙 4,000 스텝(시간초과)
#:     EV 0.96~0.99,  approx_kl 0.002~0.005   <- 9/16 붕괴와 같은 무늬
#:
#: 스폰이 서로의 3/9 라인이라 시작 ATA 가 90 도다.  맨바닥 정책 둘이 200 초 안에
#: 우연히 조준각에 드는 일이 거의 없으니 **보상이 한 번도 안 켜지고**, 그 사이
#: 엔트로피만 0.3 까지 떨어져 "서로 멀어지는" 정책으로 굳었다.  배울 것이 없으니
#: 가치망이 완벽해지고(EV 0.99) 어드밴티지가 0 으로 간다.
#:
#: 1.40 = `ln 9`(2.197) 의 64 %.  같은 계산(최빈행동 p, 나머지 8 개 균등)으로 **p ~ 0.64** 다
#: -- 비최빈 행동이 평균 2.8 스텝(20 Hz 에서 0.14 초)에 한 번 나오므로 두 수 사이를 계속 재 본다.
#: **탐색을 늘리는 것만으로 될지는 모른다** -- 문제의 뿌리는 보상이 켜지는 사건
#: 자체가 드문 것이라, 커리큘럼(넓은 WEZ -> 좁히기)이나 ace 를 상대에 섞는 쪽이
#: 더 곧은 처방일 수 있다.  둘을 같이 바꾸면 무엇이 들었는지 모르게 되므로
#: **이것부터 혼자 돌려 본다.**
ENT_TARGET = 1.40
if ACT.QUANT:
    #: 잘게 자른 격자 -- 9 칸 1.40 과 **가장 자주 고르는 칸의 확률이 같은** 값 (`my_actions.ent_target`, 27 칸 1.83).
    #: `AIRCOMBAT_ENT_TARGET` 로 덮어쓴다.
    ENT_TARGET = float(os.environ.get("AIRCOMBAT_ENT_TARGET") or ACT.ent_target(1.40, ACT.N))
if CONTINUOUS:
    #: 연속 (대각 가우시안 2 칸) -- 엔트로피 = sum 0.5 log(2 pi e s^2).  0.0 이면 칸마다 s = 0.24 (기수 +-7 도 흔들림).
    ENT_TARGET = 0.0

#: 제어 이득.  log(계수)를 오차에 비례해 미는 적분기다.
#:
#: **아래 문단은 0.1 을 고른 CPU 시절 근거다 -- 아래 🔴 가 그것을 뒤집는다.**
#: 업데이트 하나가 롤아웃 하나(러너 28 x 128 = 3,584 스텝)이므로, 0.1 이면 오차 0.68
#: (BC 출발)에서 업데이트당 계수가 exp(0.1 x 0.68) = 1.07 배다.  MIN 에서 MAX 까지는
#: `ln(MAX/MIN) / (0.1 x 0.68)` 업데이트 -- MAX 가 0.01 이던 때 34 업데이트(12 만 스텝),
#: 지금 MAX 0.05 로는 58 업데이트(21 만 스텝)다.  목표 근처
#: (오차 0.1)에서는 업데이트당 1 % 라 잡음에 흔들리지 않는다.  더 키우면 계수가
#: 사실상 MIN/MAX 를 오가는 계전기가 되고, 더 줄이면 BC 의 0.02 에서 빠져나오는 데만
#: 수십만 스텝을 쓴다.
#:
#: 🔴 **0.1 -> 1.0 (2026-09-17 23:20).  간격 상수와 같은 종류의 버그였다.**
#: 위 주석의 근거("업데이트 하나가 러너 28 x 128 = 3,584 스텝")가 CPU 시절 것이다.
#: GPU 경로는 업데이트 하나가 **6,285,312 스텝**(환경 65,472 x `train_gpu.N_STEPS` 96)이라,
#: 같은 게인이 경험 기준으로 **1,754 배 느리게** 반응한다.  실측:
#:
#:     H=1.29, 목표 1.40 (오차 0.11) -> 업데이트당 계수 x1.011 (1.1 %)
#:     바닥(0.001) -> 천장(0.05) 까지 **356 업데이트 = 22 억 스텝 = 76 분**
#:
#: 그동안 계수가 바닥에 붙어 있으니 **목표를 올려도 아무 일이 안 일어난다.**
#: 실제로 `ENT_TARGET` 을 1.40 으로 올린 실행에서 50 이터까지 계수가 0.0010 이었다.
#:
#: 1.0 이면 오차 0.11 에서 업데이트당 11.6 %, 바닥->천장 36 업데이트(8 분)다.
#:
#: 위 두 줄의 분(分)은 **이터당 12.9 초**로 환산한 것이다 -- 2026-09-18 `runs/g0probe`
#: 에서 180 초 동안 14 이터를 잰 값이고, 조건은 환경 65,472 · `N_STEPS` 96 · 착취자 3 이다.
#: (같은 자리에 적혀 있던 47 분 / 5 분은 `N_STEPS` 가 64 여서 이터가 8.0 초이던 때의 값이다.)
#: 오차 0.7(맨바닥 출발)에서는 업데이트당 2 배라 6 업데이트면 닿는다.
#: 계전기가 되는 것은 **한 업데이트에 천장까지 튈 때**인데, 그러려면 오차 0.7 에서
#: 게인이 5.6 은 돼야 한다.  1.0 은 그 1/5 이다.
ENT_GAIN = 1.0

#: 계수 범위.  둘 다 **근거가 있는 값**으로 막는다.
#:   MAX       -- 0.01 이던 때의 근거: 고정으로 두었을 때 100M 스텝에 걸쳐 붕괴를 불렀던
#:               값이라 그보다 세게 밀 이유가 없었다 (피드백이 있으니 붕괴 전에 스스로
#:               내려온다).  지금은 0.05 이고 그 근거는 아래 🔴 다.
#:   MIN 0.001 -- 0 이 아니다.  "최소 log-std" 의 이산판 -- 엔트로피 항이 완전히
#:               사라지는 순간은 없어야 한다.  손실 기여가 `MIN x ENT_TARGET`
#:               = 0.001 x 1.40 = 0.0014 라 정책을 왜곡할 크기가 아니고,
#:               아래 앵커식의 `BC_ANCHOR / ent_coef` 가 20 을 넘지 않게 막아 주는 몫도
#:               한다 -- **그 몫은 `BC_ANCHOR` 가 켜져 있을 때(0.02) 얘기고, 지금은
#:               `BC_ANCHOR = 0` 이라 안 걸린다.**
#:
#: 🔴 **MAX 0.01 -> 0.05 (2026-09-17 23:00).**  목표를 1.40 으로 올렸으니 천장도
#: 올려야 한다 -- 안 그러면 제어기가 MAX 에 붙은 채 목표에 못 닿는다.  위 실행에서
#: 반대 방향이 실제로 그랬다: 엔트로피가 목표(0.70)보다 높은 내내 계수가 MIN(0.001)에
#: 붙어 있었다.  **천장에 붙은 제어기는 제어기가 아니다.**
#: "0.01 이 붕괴를 불렀다" 는 근거는 **고정 계수**였을 때 얘기다.  피드백이 있으면
#: 엔트로피가 목표를 넘는 순간 스스로 내려온다.
ENT_COEF_MIN = 1e-4   # 11-26 사용자: 1e-3 에서 낮춤 -- 목표 1.0 보다 엔트로피가 높은데 하한에 붙어 못 내렸다 (1 위 바닥값과 같음)
ENT_COEF_MAX = 0.05


class _PPO(PPO):
    """PPO + BC 앵커 + 엔트로피 목표 제어."""

    _ref = None
    _ref_failed = False

    def _anchor_weight(self) -> float:
        """지금 스텝에서 앵커가 손실에 들어가는 세기.  `BC_ANCHOR_*` 일정."""
        if not BC_ANCHOR:
            return 0.0
        t = int(getattr(self, "num_timesteps", 0))
        if t <= BC_ANCHOR_HOLD:
            return float(BC_ANCHOR)
        span = max(1, BC_ANCHOR_END - BC_ANCHOR_HOLD)
        return float(BC_ANCHOR) * max(0.0, 1.0 - (t - BC_ANCHOR_HOLD) / span)

    def _tune_ent_coef(self, h: float) -> None:
        """측정된 엔트로피 `h` 가 목표에 붙도록 `ent_coef` 를 곱셈으로 민다."""
        c = self.ent_coef * math.exp(ENT_GAIN * (ENT_TARGET - h))
        self.ent_coef = float(min(ENT_COEF_MAX, max(ENT_COEF_MIN, c)))

    def _anchor(self):
        """BC 참조 정책.  한 번만 읽어 얼려 둔다.

        못 읽으면 **소리를 낸다.**  앵커가 조용히 꺼진 채로 도는 것이 제일 나쁘다 --
        붕괴를 막으려고 넣은 항인데 없어진 줄 모르고 며칠을 돌린다.
        """
        if not BC_ANCHOR or not INIT_FROM or self._ref_failed:
            return None
        if self._ref is None:
            path = Path(__file__).resolve().parent / INIT_FROM
            try:
                ref = PPO.load(str(path), device=self.device).policy
            except Exception as e:                      # noqa: BLE001 -- 무엇이든 알려야 한다
                self._ref_failed = True
                print(f"\n  !! BC 앵커가 꺼졌다 -- {INIT_FROM} 을 못 읽었다 ({e.__class__.__name__}: {e})."
                      f"\n     `python my_bc.py` 로 지금 구조의 BC 를 다시 만들어라."
                      f"  (BC_ANCHOR={BC_ANCHOR})\n", flush=True)
                return None
            ref.set_training_mode(False)
            for q in ref.parameters():
                q.requires_grad_(False)
            self._ref = ref
        return self._ref

    def train(self):
        """PPO 업데이트에 BC 앵커를 얹고, 끝나면 `ent_coef` 를 목표로 민다.

        SB3 의 `train()` 을 복사하지 않으려고 `evaluate_actions` 가 돌려주는 엔트로피에서
        `w / ent_coef * KL` 를 빼 둔다.  손실이 `ent_coef * (-entropy)` 이므로 결과는
        정확히 `+ w * KL` 이다 (`w` = 감쇠된 앵커).  **그래서 SB3 가 찍는
        `train/entropy_loss` 는 앵커가 켜져 있는 동안 진짜 엔트로피가 아니다** --
        읽을 것은 아래 `train/entropy_true` 다.

        측정과 손실을 갈라 둔 것이 요점이다.

            `w > 0`   KL 을 재고 손실에도 넣는다
            `w == 0`  KL 을 **재기만** 한다 (앞 전파 한 번, 역전파 없음)

        감쇠가 끝났다고 참조 정책을 버리면, 붕괴를 잡을 유일한 신호가 정확히 앵커가
        사라지는 순간 같이 사라진다.  2026-09-16 의 상수 정책은 엔트로피가 0.55 로
        **정상 범위 안**이었고 `kl_to_bc` 만 튀었을 종류의 고장이다.
        """
        ref = self._anchor()
        w = self._anchor_weight()
        pol = self.policy
        eval_orig, dist_orig = pol.evaluate_actions, pol._get_action_dist_from_latent
        seen: list = []
        ents: list[float] = []
        kls: list[float] = []

        def remember(latent_pi):
            d = dist_orig(latent_pi)
            seen.append(d)
            return d

        def watched(obs, actions):
            seen.clear()
            values, log_prob, entropy = eval_orig(obs, actions)
            # **앵커가 섞이지 않은** 진짜 엔트로피.  제어기는 이 값만 본다.
            ents.append(float(entropy.mean().detach()))
            if ref is None or not seen:
                return values, log_prob, entropy
            logp = torch.log_softmax(seen[-1].distribution.logits, dim=-1)
            with torch.no_grad():
                logq = torch.log_softmax(
                    ref.get_distribution(obs).distribution.logits, dim=-1)
            kl = (logp.exp() * (logp - logq)).sum(-1)
            kls.append(float(kl.mean().detach()))
            if not w:
                return values, log_prob, entropy
            return values, log_prob, entropy - (w / max(self.ent_coef, 1e-8)) * kl

        if ref is not None:
            ref.to(self.device)
            pol.evaluate_actions, pol._get_action_dist_from_latent = watched, remember
        else:
            pol.evaluate_actions = watched
        used = float(self.ent_coef)              # 이번 업데이트에 **실제로 쓴** 계수
        try:
            out = super().train()
        finally:
            pol.evaluate_actions, pol._get_action_dist_from_latent = eval_orig, dist_orig

        self._ent_true = float(np.mean(ents)) if ents else 0.0
        self._kl_bc = float(np.mean(kls)) if kls else 0.0
        # 같은 줄의 `ent_coef` 와 `entropy_true` 가 원인·결과 짝이 되게 **쓴 값**을 찍는다.
        self.logger.record("train/ent_coef", used)
        self.logger.record("train/entropy_true", self._ent_true)
        self.logger.record("train/kl_to_bc", self._kl_bc)
        # **참조를 못 읽었으면 0 을 찍는다.**  일정상의 세기(`w`)를 그대로 찍으면,
        # 손실에는 안 들어가는데 곡선만 보고 "앵커가 켜져 있다" 고 믿게 된다 --
        # 앵커는 정책이 관측을 무시하는 상수로 무너지는 것을 막으려고 넣은 항이라
        # 조용히 꺼진 채로 며칠을 돌리는 것이 제일 나쁘다 (2026-09-16 에 그 붕괴를 겪었다).
        self.logger.record("train/bc_anchor", w if ref is not None else 0.0)
        if ents:
            self._tune_ent_coef(self._ent_true)
        return out


#: 학습을 여기서 출발시킨다 (`my_bc.py` 가 만든 가중치).  None 이면 무작위 초기화.
#:
#: **2026-09-17: None 으로 껐다.**  BC 는 `ace` 시연의 행동 복제라, 거기서 출발하면 정책이
#: **ace 한 사람의 풀이**에서 시작한다.  우리는 리그와 exploiter 로 **여러 스타일**을 찾게
#: 하려는 것이고, 그 둘은 정면으로 충돌한다.  아래 `BC_ANCHOR` 는 그 편향을 손실에 명시적으로
#: 박아 넣기까지 했다.
#:
#: 껐을 때 잃는 두 가지는 대체재가 생겼다:
#:   붕괴 방지   -> 보조 예측 head(aux) + 엔트로피 목표 제어 + MLP(덮어쓸 은닉 상태가 없다)
#:                  + `my_probe.py` 감시
#:   초기 신호   -> **상대 사다리**.  무작위 정책은 ace 에게 0 % 라 신호가 없으므로,
#:                  circler -> pursuit/lead -> evader -> ace 를 PFSP 가중치로 태운다
#:                  (`gpu/league.py`).  GPU 배치라 다섯을 한꺼번에 붙여도 좌석당 표본이 충분하다.
#:
#: 되살리려면 `my_bc.py` 를 지금 구조(관측 49 x 4 프레임)로 다시 돌리고 이 값을 되돌리면 된다.
INIT_FROM = None


# 킬 시퀀스가 한 그라디언트 창에 들어가야 한다.  `ace`(손으로 쓴 리드추격)로
# 재보면 첫 조준에서 격추까지 중앙 79스텝, p90 83스텝 -- 조준이 한 번도
# 끊기지 않는 최선의 경우다.  학습 중인 정책은 이보다 길 수밖에 없으므로
# 여유는 위로 둔다.  64(3.2s)는 그 바닥값보다도 짧았다.
N_STEPS = 128


# 0.999 -> 0.99 (2026-09-16 17:00).  0.999 는 유효 지평이 50 s 라 한 판(200 s)이 거의
# 통째로 한 값에 섞인다.  그 상태로 정책이 상수로 무너지자 결과가 스폰 조건만으로 정해져
# 어드밴티지가 0 이 됐다 (EV 0.99, approx_kl 0.0003).  0.99 는 지평 5 s -- 격추에 필요한
# 연속 조준 4 s 보다 살짝 길다.  "지금 물고 있으면 곧 피해로 바뀐다" 는 국소 신호는 살고,
# 200 초 뒤 승패로 모든 스텝을 설명하려는 압력은 빠진다.  hit/hurt/tail 이 촘촘하므로
# 종단 보상이 멀어져도 학습 신호 자체는 남는다.
#
# 0.99 -> 0.999 로 되돌린다 (2026-09-17).  위 결정은 **상수 정책 붕괴의 대증요법**이었고,
# 그 붕괴는 이제 구조로 막는다 -- LSTM 을 걷어내 은닉 상태가 입력을 덮어쓰는 길이 없어졌고,
# `ENT_TARGET` 제어기가 탐험 붕괴를, BC 앵커가 관측 반응성을 붙든다.
#
# 반면 0.99 의 대가가 측정으로 드러났다.  한 판이 200 s = 4,000 스텝이므로
#
#     0.99^4000  = 1e-18     판 시작 시점에 **승패가 아예 안 보인다**
#     0.99^1560  = 1e-7      격추 중앙 시각(78 s)의 +1 조차 안 보인다
#     0.999^1560 = 0.21      0.999 면 보인다
#
# 0.99 로 두면 학습을 끌고 가는 것이 조밀항뿐이고 승패는 마지막 몇 초에만 들어온다.
# 덤으로 포텐셜 쉐이핑의 비할인 표류 `-(1-gamma)*Phi` 도 10 분의 1 로 줄어 판 기록이 깨끗해진다.
# `my_reward._gamma()` 가 이 값을 읽으므로 포텐셜의 gamma 도 같이 따라온다.
#
# 🔴 **0.999 -> 0.9995 (2026-09-18).  "지금 당장 말고 미래 보상을 보라."**
# 0.999 로도 판 시작에서 종말 보상이 `0.999^4000 = 0.018` 밖에 안 보인다 -- 첫 100 초를
# 끌고 가는 것이 사실상 조밀항뿐이라는 뜻이다.  0.9995 면 **0.135 로 7 배** 보인다
# (할인 지평 50 s -> 100 s, 한 판이 200 s).
#
# 대가는 가치 추정 분산이다.  전에는 그것이 걱정거리였지만 지금은 미니배치가 65,536 -- CPU
# 시절(896)의 73 배라 **분산을 살 여유가 있다.**  `explained_variance` 가 무너지면
# 이 값이 첫 용의자다.
GAMMA = 0.9995
# 0.95 -> 0.98 (2026-09-16).  +30deg 명령의 효과가 2.4~3.5 s 뒤에 나오는데 0.95 는
# 어드밴티지가 약 1 s(20 스텝)만 실제 보상을 본다 -- 2.4 s 뒤 보상 비중 8.5 %.
# 0.98 은 약 2.4 s(48 스텝), 같은 보상 비중 37 %.
#
# 🔴 **0.98 -> 0.99 (2026-09-18).  같은 이유다.**
# `gamma x lambda` 가 어드밴티지의 **신용 창**을 정한다 (1/(1-gl) 스텝):
#
#     0.999  x 0.98  ->  48 스텝 =  2.4 초     <- 전
#     0.9995 x 0.99  ->  95 스텝 =  4.8 초     <- 지금
#
# **2.4 초는 한 판(200 초)에 비해 너무 짧다.**  격추를 만드는 기동은 그보다 훨씬 앞에서
# 시작한다.  창 밖의 신용은 전부 가치망을 거쳐서만 오는데, 가치망이 길게 틀리면 그 오차가
# 그대로 실린다.  창을 넓히면 실제 보상을 더 많이 보고(편향 감소) 분산이 는다.
#
# ⚠️ **`n_steps` 가 이 창을 덮어야 한다.**  GAE 는 롤아웃 끝에서 `V(s_T)` 로 부트스트랩하므로
# `n_steps` 가 창보다 짧으면 **lambda 를 올려도 잘려서 효과가 없다.**  95 스텝이므로
# `gpu/train_gpu.N_STEPS` 를 96 으로 같이 올렸다.  한쪽만 바꾸면 조용히 안 듣는다.
GAE_LAMBDA = float(os.environ.get("AIRCOMBAT_GAE_LAMBDA", "0.99"))   # 11-29 s66: 0.998 (판당 400 스텝 = 20 초 창, 사용자)


# 롤아웃 하나(N_STEPS x 러너)를 에폭마다 4 조각으로 나눈다.  러너 4 일 때의 128 과
# 같은 비율이다.  128 로 고정한 채 러너를 24 로 늘리면 조각이 24 개가 되어 업데이트가
# 6 배로 늘고, 러너를 늘린 이득이 거기서 다 사라진다 (16 러너에서 1,454 -> 1,691 steps/s).
BATCH_SIZE = N_STEPS * N_RUNNERS // 4
N_EPOCHS = 10
#: 판별 에폭.  v2 는 2 (2026-11-17): 같은 62 분 학습에서 에폭 2 가 에폭 4 를 결판 113 : 57 로
#: 이겼다 -- 이터 1.6 배 (`docs/학습_루프_속도.md` 14 절).  v3 는 재지 않아 4 그대로.
#: 이어받기도 이 표를 따른다 (`train_gpu.train`, 체크포인트에 든 값보다 우선).
N_EPOCHS_BY_VERSION = {1: N_EPOCHS, 2: 2, 3: 4, 4: 2, 5: 2, 6: 2, 7: 2, 8: 2, 9: 2, 10: 2, 11: 2, 12: 2, 13: 2}
LEARNING_RATE = 3e-4
CLIP_RANGE = 0.2
#: 엔트로피 계수의 **시작값**.  여기서부터는 `_PPO._tune_ent_coef` 가 `ENT_TARGET` 을
#: 보고 매 업데이트마다 고친다 (`ENT_COEF_MIN` ~ `ENT_COEF_MAX` 사이).  0.003 은 고정으로
#: 쓰던 마지막 값이라 제어기가 물려받을 출발점으로 그대로 둔다.
#:
#: 남겨 두는 실측: 0.01 고정으로 100M 스텝을 돌리는 동안 엔트로피가 1.2 -> 1.84 nats
#: (ln9 의 84 %, 거의 균등분포) 까지 밀려 올라갔고 같은 구간에서 ep_rew_mean 이 +0.4 -> -0.5,
#: 풀 Elo 가 1,200 -> 800 대로 내려앉았다.  격추는 **80 스텝(4 초) 연속**으로 사격 구간을 물고
#: 있어야 나오는데 행동이 거의 균등하면 그 연속성이 끊긴다 (실측 WEZ 체류 1.1~2.3 s, 최장 추적
#: 0.8~1.7 s).  반대로 0.003 을 오래 두면 0.07 까지 내려가 탐험이 사라졌다.  **같은 계수가
#: 구간마다 반대로 작용**했다는 것이 목표 제어로 간 이유다.
ENT_COEF = 0.003
VF_COEF = 0.5
MAX_GRAD_NORM = 0.5


# 러너 4 x 128 = 512 스텝으로 200,000 이면 이터 약 390.  같은 이터(= 같은 업데이트
# 횟수)를 러너 28 x 128 = 3,584 스텝 롤아웃으로 돌리면 약 1,400,000 이다.
TOTAL_STEPS = 1_400_000

# 학습 프로세스의 torch 스레드.  기본(물리 코어 16)이면 작은 조각에 스레드를 나눠 주는
# 비용이 더 커서, 러너 24 에서 16 -> 1,019 / 8 -> 1,502 / 4 -> 1,853 / 2 -> 1,375 steps/s
# 였다.  러너는 `make_vec` 에서 따로 1 로 둔다.
MAIN_THREADS = 4


def make_vec(make_env, seed: int, run_dir=None, offset: int = 0):
    """러너 `N_RUNNERS`개를 벡터화하고 프레임을 쌓는다.  러너마다 다른 시드를 준다.

    `run_dir` 이 있으면 러너마다 기록을 하나씩 붙인다.  `RunLog` 를 클로저 **안에서**
    만드는 것이 요점이다: `VEC="subproc"` 이면 이 람다가 워커 프로세스에서 불리고,
    spawn 은 모듈 전역을 물려주지 않는다 (`wvr/envs/base.py:123-128`).

    ## 래퍼 순서 -- 스태킹은 `_PoolBridge` **바깥**이다

        SubprocVecEnv  ->  _PoolBridge  ->  VecFrameStack  ->  학습기

    `_PoolBridge` 는 러너가 보낸 판 결과를 받아 상대풀·체크포인트·진행줄을 돌리는
    자리라 `SubprocVecEnv` 에 **바로** 붙어 있어야 자기 계약(러너 한 벌의 원시 관측과
    `info`)이 그대로다.  스태킹은 학습기 입력만 바꾸는 변환이므로 SB3 관례대로
    **맨 바깥**, 즉 학습기 바로 밑에 둔다.  이렇게 두면

    - 풀·체크포인트 경로는 관측 폭이 바뀐 것을 아예 모른다 (건드릴 것이 없다)
    - `_PoolBridge.step_wait` 이 멈춤 요청에 올리는 `SystemExit` 이 `VecFrameStack`
      을 그대로 통과한다 (`VecFrameStack.step_wait` 은 감싸지 않고 바로 부른다)
    - `VecFrameStack` 이 판이 끝날 때 `info["terminal_observation"]` 을 보고 스택을
      0 으로 되돌리는데, 그 `info` 는 `SubprocVecEnv` 가 넣고 `_PoolBridge` 가 손대지
      않고 흘려보낸 것이다

    반대로 `SubprocVecEnv -> VecFrameStack -> _PoolBridge` 로 두면 `_PoolBridge` 가
    쌓인 관측을 보게 되고(쓰지는 않지만 계약이 흐려진다), 풀·체크포인트 판정이
    관측 변환 래퍼 위에 얹히는 셈이 된다.  얻는 것이 없다.
    """
    def one(i: int):
        # 워커마다 torch 가 코어 수만큼 스레드를 잡으면 4 x 12 = 48 개가 12 코어를
        # 두고 싸운다.  셀프플레이라 워커도 상대 정책 forward 를 돌리므로 이게
        # 실제로 물린다 -- 한 판씩 도는 워커에는 스레드 하나면 된다.
        torch.set_num_threads(1)
        my_selfplay.POOL.use_dir(run_dir)      # 워커는 풀을 파일로 따라간다
        env = make_env(seed + i)
        env.resume_at(offset)          # 이어받았으면 판의 x 좌표가 이어져야 한다
        if run_dir is not None:
            env.attach_log(RunLog(run_dir, i))
        return Monitor(env)

    fns = [(lambda i=i: one(i)) for i in range(N_RUNNERS)]
    vec = SubprocVecEnv(fns) if VEC == "subproc" else DummyVecEnv(fns)
    return VecFrameStack(_PoolBridge(vec), FRAME_STACK)


class _PoolBridge(VecEnvWrapper):
    """러너가 보낸 판 결과를 상대풀에 넣고, 스냅샷·은퇴를 판정한다.

    **학습 프로세스에서만 도는 자리**다.  `VecEnv` 의 메서드는 러너가 별도
    프로세스여도 여기서 불린다 -- 풀과 체크포인트, 콘솔 진행 줄을 여기서 돌린다.
    """

    #: 콘솔에 진행 줄을 찍는 간격 [**이터**].  val 을 뺀 뒤 학습 창에 남는 유일한 줄이다.
    #: 14 는 옛 5 만 스텝과 같은 간격이다 (러너 28 x `N_STEPS` 128 = 3,584 스텝 x 14 = 50,176).
    #: **이 클래스는 CPU 러너 경로(`train.py` -> `make_vec`) 에서만 돈다** -- GPU 경로
    #: (`gpu/train_gpu.py`)는 `_PoolBridge` 를 안 쓰고 자기 진행 줄을 따로 찍는다.
    REPORT_EVERY_IT = 14
    #: 진행 줄의 승률을 잴 최근 판 수
    REPORT_WINDOW = 200

    def __init__(self, venv):
        super().__init__(venv)
        from collections import deque
        self._outcomes = deque(maxlen=self.REPORT_WINDOW)
        self._t0 = None
        self._next_report = None

    def reset(self):
        return self.venv.reset()

    def _report(self) -> None:
        """`val N/30` 대신 찍는 한 줄: 스텝, 경과, 최근 판의 승·무·패, Elo."""
        model = my_selfplay.POOL._model
        steps = int(getattr(model, "num_timesteps", 0)) if model is not None else 0
        it = iters_of(model) if model is not None else 0
        if self._t0 is None:
            import time
            self._t0, self._s0 = time.time(), steps
            self._next_report = (it // self.REPORT_EVERY_IT + 1) * self.REPORT_EVERY_IT
            return
        if it < self._next_report:
            return
        import time
        self._next_report = (it // self.REPORT_EVERY_IT + 1) * self.REPORT_EVERY_IT
        n = len(self._outcomes)
        c = {k: sum(1 for o in self._outcomes if o == k)
             for k in ("kill", "died", "mutual", "timeout")}
        mins = (time.time() - self._t0) / 60
        fps = (steps - self._s0) / max(1e-9, time.time() - self._t0)
        rate = (f"승 {c['kill'] / n:.0%}  패 {c['died'] / n:.0%}  "
                f"동시 {c['mutual'] / n:.0%}  시간초과 {c['timeout'] / n:.0%}"
                if n else "판 없음")
        print(f"  {steps:>10,} steps  {mins:4.0f}m  {fps:5.0f}/s   최근 {n}판  {rate}   "
              f"Elo {my_selfplay.POOL._elo:.0f}", flush=True)
        self._keep_best(model, steps, c, n)

    #: `best.zip` 을 갱신할 최소 판 수와 최소 개선폭.  200 판짜리 창은 표준오차가
    #: 약 3 %p 라, 그보다 작은 차이로 갈아치우면 잡음을 고르게 된다.
    BEST_MIN_N = 150
    BEST_MARGIN = 0.02

    def _keep_best(self, model, steps: int, c: dict, n: int) -> None:
        """이 실행에서 가장 잘 싸운 가중치를 따로 남긴다.

        마지막 가중치만 두면 **정점을 지나친 뒤 흘러내린 것을 되돌릴 수 없다.**
        2026-09-16 의 BC 재시작이 5M 스텝에서 ace 상대 31 % 를 찍고 22M 에서 23 % 로
        내려왔는데, 그때 남아 있던 것은 23 % 쪽뿐이었다.
        """
        run_dir = my_resume._dir
        if model is None or n < self.BEST_MIN_N or run_dir is None:
            return
        if not hasattr(self, "_best"):
            # 프로세스가 죽어 `--retry` 로 되살아났을 때 기록을 0 부터 다시 세면, 좋은
            # `best.zip` 을 나쁜 것이 덮는다.  **스폰이나 상대를 바꿨으면 `best.json` 을
            # 지워라** -- 잣대가 달라졌으므로 옛 승률과 비교하는 것이 틀린다.
            note = run_dir / "best.json"
            try:
                self._best = float(json.loads(note.read_text(encoding="utf-8"))["win"])
            except (OSError, ValueError, KeyError):
                self._best = 0.0
        win = c["kill"] / n
        if win < getattr(self, "_best", 0.0) + self.BEST_MARGIN:
            return
        self._best = win
        try:
            model.save(str(run_dir / "best.zip"))
            (run_dir / "best.json").write_text(
                json.dumps({"steps": steps, "win": win, "n": n}), encoding="utf-8")
            print(f"    best 갱신 -- 승률 {win:.0%} ({n}판), {steps:,} 스텝", flush=True)
        except OSError:
            pass                                   # 다음 보고에서 다시 쓴다

    def step_wait(self):
        obs, rew, done, infos = self.venv.step_wait()
        for i in infos:
            if i.get("outcome"):
                self._outcomes.append(i["outcome"])
            got = i.get("selfplay")
            if got:
                my_selfplay.POOL.report(got[0], got[1])
        self._report()
        if any(i.get("selfplay") for i in infos):
            my_selfplay.POOL.publish()     # 전적만 바뀌었으면 작은 파일만
        my_selfplay.POOL.reload()      # my_pool.yaml 을 고치면 학습을 끄지 않고 풀이 바뀐다
        my_selfplay.POOL.tick()
        my_resume.tick()
        # 멈추라는 신호가 있으면 **여기서** 끝낸다.  강제 종료로는 저장할 틈이
        # 없어 체크포인트가 늘 뒤처졌고, 그 뒤처진 만큼을 `trim` 이 잘라내야 했다.
        if my_resume.should_stop():
            my_resume.save()
            print("\n    멈춤 요청 -- 체크포인트를 남기고 끝낸다", flush=True)
            raise SystemExit(0)
        return obs, rew, done, infos


def policy_kwargs(version: int = 1, cont: bool | None = None, grid=None) -> dict:
    """정책 구조.  `build` 와 `blank_policy` 가 **같은 것**을 써야 한다 --
    워커가 스냅샷 가중치를 실을 빈 망을 여기서 세운다.

    특징 추출기는 기본(`FlattenExtractor`, 파라미터 없음)이라 쌓인 관측이 곧장
    MLP 로 들어간다.  `share_features_extractor=False` 는 파라미터를 나누지 않는
    지금도 pi / vf 를 명시적으로 갈라 둔다 -- 상대 구동(`my_selfplay.Driver`)이
    `pi_features_extractor` 를 이름으로 부른다.

    `cont` · `grid` 는 프로세스 설정과 다른 출력층 (착취자마다 다른 머리, `gpu/exp_heads.py`) -- None 이면 프로세스 것.
    """
    cont = CONTINUOUS if cont is None else bool(cont)
    if int(version) >= 2:
        # 몸통 폭과 특권 칸 수.  클래스는 `policy_class(version)` 가 준다 (v3 는 잔차 몸통).
        kw = dict(net_arch=list(NET_ARCHS[int(version)]), activation_fn=ACTIVATION,
                  share_features_extractor=False, priv_dim=priv_dim(version))
        if cont:
            kw["log_std_init"] = -0.5        # 처음 표준편차 0.61 (1 이면 행동 절반이 +-1 에서 잘린다)
        elif grid is not None:
            kw["act_grid"] = (tuple(grid[0]), tuple(grid[1]))
        elif ACT.QUANT:                           # 연속 실행은 격자를 상대 행동 풀기 (관측 이력) 에만 쓴다 -- 정책 머리는 2 칸
            kw["act_grid"] = (tuple(ACT.NOMINAL_H), tuple(ACT.NOMINAL_V))
            if ACT.FACTOR:                        # 기수 · 속도 분리 머리 (12-01)
                kw["act_factor"] = (ACT.NH, ACT.NV)
        if int(os.environ.get("AIRCOMBAT_ROUTE_HEADS", "0") or 0) and int(version) == 13 and not cont:
            # 출발별 머리 (12-02 사용자 "B 번") -- 새 모델 · `--bc` 로 싣는 모델이 같은 구조여야 한다
            kw["route_heads"] = int(os.environ["AIRCOMBAT_ROUTE_HEADS"])
        return kw
    return dict(net_arch=list(NET_ARCH), activation_fn=ACTIVATION,
                share_features_extractor=False)


def policy_class(version: int = 1):
    """v1 은 SB3 기본 (`"MlpPolicy"` = `ActorCriticPolicy`), v2 `V2Policy`, v3 `V3Policy`, v4 `V4Policy`."""
    return {2: V2Policy, 3: V3Policy, 4: V4Policy, 5: V5Policy, 6: V6Policy, 7: V7Policy,
            8: V8Policy, 9: V9Policy, 10: V10Policy, 11: V11Policy, 12: V12Policy, 13: V13Policy}.get(int(version),
                                                                              ActorCriticPolicy)


def blank_policy(obs_space, act_space, device: str = "cpu", version: int = 1):
    """가중치가 실리지 않은 정책 하나.

    `VEC="subproc"` 일 때 워커가 셀프플레이 스냅샷을 되살리는 데 쓴다.  워커에는
    학습기가 없어 복제해 올 정책이 없다 -- 구조를 직접 세우고 `state_dict` 만 얹는다.

    `obs_space` 는 **쌓인 폭**(`policy_obs_dim`)이어야 한다.
    """
    p = policy_class(version)(obs_space, act_space, lambda _: LEARNING_RATE,
                              **policy_kwargs(version))
    return p.to(device)


def build(make_env, seed: int, device: str, log: bool = True, init: bool = True):
    """학습기를 만든다.  `make_env`는 환경이 아니라 팩토리다.

    `log` 가 참이면 실행 폴더를 하나 열고 뷰어가 읽을 기록을 남긴다.  `my_bc.py`
    처럼 학습 루프를 돌리지 않는 쪽은 꺼서 빈 폴더가 쌓이지 않게 한다.
    """
    torch.set_num_threads(MAIN_THREADS)
    common = dict(
        seed=seed, device=device,
        n_steps=N_STEPS,
        batch_size=BATCH_SIZE,
        n_epochs=N_EPOCHS,
        gamma=GAMMA,
        gae_lambda=GAE_LAMBDA,
        learning_rate=LEARNING_RATE,
        clip_range=CLIP_RANGE,
        ent_coef=ENT_COEF,
        vf_coef=VF_COEF,
        max_grad_norm=MAX_GRAD_NORM,
        # 한 롤아웃을 10 에폭 x 4 조각 = 40 번 밟는다.  너무 멀리 간 업데이트는 거기서
        # 끊는다 (2026-09-16 17:00).  붕괴한 실행의 approx_kl 은 늘 이 값 아래였으므로
        # 학습을 느리게 하지는 않고, 한 번에 모드로 쏠리는 것만 막는다.
        target_kl=0.03,
        verbose=0,
    )

    # 재개면 새 폴더를 열지 않고 그 실행에 이어 쓴다 -- 곡선이 갈라지면 뷰어에서
    # 실행 두 개로 보이고, 이어 붙인 것인지 아닌지 알 수 없다.
    resume = my_resume.wanted(RUNS_DIR) if log else None
    run_dir = resume or (my_runlog.new_run(RUNS_DIR, seed) if log else None)
    if resume is not None:
        (RUNS_DIR / "latest.txt").write_text(resume.name, encoding="utf-8")
    at = my_resume.steps_in(resume)
    if resume is not None:
        # 러너가 기록 파일을 열기 **전에** 자른다 -- 체크포인트 이후의 줄은
        # 이어받지 않은 가중치가 만든 것이고, 남기면 곡선이 되돌아간다.
        cut = my_resume.trim(resume, at)
        if cut:
            print(f"    체크포인트 이후 기록 정리 {cut}", flush=True)
        # `trim` 이 생기기 전에 재개한 실행은 곡선이 이미 접혀 있다.  펴 준다.
        fixed = my_resume.repair(resume)
        if fixed:
            print(f"    접힌 곡선 복구 {fixed}", flush=True)
    env = make_vec(make_env, seed, run_dir, offset=at)

    model = _PPO("MlpPolicy", env, **common, policy_kwargs=policy_kwargs())

    if resume is not None:
        steps = my_resume.restore(model, resume)
        print(f"    {resume.name} 에서 재개 -- {steps:,} 타임스텝, "
              f"상대풀 {len(my_selfplay.POOL.slots)}", flush=True)
    start = (Path(__file__).resolve().parent / INIT_FROM
             if (init and INIT_FROM and resume is None) else None)
    if start is not None and start.is_file():
        # BC 로 만든 가중치에서 출발한다.  구조가 다르면 여기서 바로 터지는 편이
        # 낫다 -- 조용히 무작위로 출발하면 곡선만 보고는 알 수 없다.
        try:
            model.set_parameters(str(start))
        except Exception as e:                      # noqa: BLE001
            raise SystemExit(
                f"\n{start.name} 을 지금 구조에 실을 수 없다 ({e.__class__.__name__}: {e}).\n"
                f"  2026-09-17 에 LSTM 을 걷어내고 프레임 스태킹 x{FRAME_STACK} + "
                f"MLP{NET_ARCH} 로 바꿨다.  옛 가중치는 층도 폭도 다르다.\n"
                f"  고치는 법:  python my_bc.py --episodes 60 --epochs 20\n"
                f"  BC 없이 무작위에서 출발하려면 my_network.INIT_FROM = None.\n") from e
        print(f"    {start.name} 에서 출발", flush=True)

    if run_dir is not None:
        # `set_logger` 는 `_custom_logger` 를 세워 `train.py` 의 반복 `learn()` 에도
        # 살아남는다 (`base_class.py:429-431`).  `progress.json` 은 이름만 .json 이고
        # 내용은 JSONL 이며 `dump()` 마다 flush 된다 (`logger.py:289-315`).
        model.set_logger(_logger(run_dir))
        my_runlog.write_json(run_dir / "run.json", _run_meta(seed, device, model),
                             indent=2)

    my_resume.attach(model, run_dir)

    # 셀프플레이 풀에 학습기를 물린다.  풀은 여기서부터 자기 스냅샷을 찍는다 --
    # 첫 판에 지금(BC) 정책이 0번 슬롯이 된다.
    my_selfplay.POOL.attach(model, run_dir)
    # **학습이 시작되기 전에** 0 번 슬롯을 찍고 파일로 내보낸다.  `learn()` 의 첫
    # `reset` 이 워커에서 상대를 고르는데, 그때 풀이 비어 있으면 첫 판들이
    # Circler 와 붙는다.  여기서 찍으면 그 창이 닫힌다.
    my_selfplay.POOL.tick()
    return model


class _AppendJSON(JSONOutputFormat):
    """`progress.json` 을 이어 쓴다.

    SB3 기본 `JSONOutputFormat` 은 `open(filename, "w")` 라, 재개할 때 같은
    폴더를 다시 열면 지금까지의 곡선을 통째로 지운다.
    """

    def __init__(self, filename: str) -> None:
        self.file = open(filename, "a")


def _logger(run_dir: Path) -> Logger:
    return Logger(folder=str(run_dir),
                  output_formats=[_AppendJSON(str(run_dir / "progress.json"))])


def _run_meta(seed: int, device: str, model) -> dict:
    """뷰어 머리말에 띄울 실행 설정."""
    from my_observation import (MUZZLE_MS, TRACK_LOCK_S, WEZ_CONE_DEG,
                                WEZ_R_MAX_M, WEZ_R_MIN_M)
    import os
    import time
    stacked = int(model.observation_space.shape[0])
    dim = stacked // FRAME_STACK
    return dict(
        seed=seed, device=device, action_mode=ACTION_MODE,
        init_from=INIT_FROM,
        # 실행끼리 구분되게 환경 설정도 적는다.  스폰과 제한시간이 다르면
        # 같은 축에 얹어 비교하면 안 되는 곡선이다.
        t_max=TRAIN_T_MAX, spawn=TRAIN_SPAWN.layout,
        separation_m=TRAIN_SPAWN.separation_m,
        # 뷰어의 "학습 중" 판정.  파일 수정 시각만 보면 val 30판(약 5분) 동안
        # 기록이 멈춰 죽은 것처럼 보이고, 반대로 끝난 실행이 한동안 살아 보인다.
        pid=os.getpid(),
        # 학습 경과는 여기서부터 잰다.  SB3 의 time/time_elapsed 는 learn() 을
        # 다시 부를 때마다 0 으로 돌아가서 쓸 수 없다.
        started=round(time.time(), 3),
        # 뷰어가 WEZ 콘을 그릴 때 하드코딩 대신 이걸 읽는다.  참고 뷰어가 자기
        # 상수(2도 / 152~914 m)로 그려서 우리 판정과 어긋나던 것을 막는다.
        wez=dict(cone_deg=WEZ_CONE_DEG, r_min=WEZ_R_MIN_M, r_max=WEZ_R_MAX_M,
                 track_lock=TRACK_LOCK_S, muzzle_ms=MUZZLE_MS),
        obs_dim=dim, frame_stack=FRAME_STACK, policy_obs_dim=stacked,
        policy=describe(model, dim), params=n_params(model),
        n_runners=N_RUNNERS, vec=VEC,
        total_steps=TOTAL_STEPS, n_steps=N_STEPS, batch_size=BATCH_SIZE,
        n_epochs=N_EPOCHS, gamma=GAMMA, gae_lambda=GAE_LAMBDA,
        learning_rate=LEARNING_RATE, clip_range=CLIP_RANGE,
        ent_coef=ENT_COEF, vf_coef=VF_COEF, max_grad_norm=MAX_GRAD_NORM,
        net_arch=list(NET_ARCH), activation=ACTIVATION.__name__,
        # 엔트로피는 고정 계수가 아니라 목표 제어다 -- 곡선을 볼 때 `train/ent_coef`
        # 가 움직이는 것이 정상이라는 것을 여기서 알 수 있어야 한다.
        ent_target=ENT_TARGET, ent_gain=ENT_GAIN,
        ent_coef_range=[ENT_COEF_MIN, ENT_COEF_MAX],
        bc_anchor=BC_ANCHOR, bc_anchor_hold=BC_ANCHOR_HOLD,
        bc_anchor_end=BC_ANCHOR_END,
    )


def load(weights, device: str = "cpu"):
    """디스크에서 가중치를 읽어 모델로."""
    return PPO.load(weights, device=device)


def n_params(model) -> int:
    return sum(p.numel() for p in model.policy.parameters())


def describe(model, in_dim: int) -> str:
    """알고리즘과 형상 한 줄.  `in_dim` 은 **쌓기 전** 관측 차원이다."""
    space = model.action_space
    out = space.n if hasattr(space, "n") else space.shape[0]
    v = version_of(model)
    if v >= 2:
        arch = NET_ARCHS[v]
        body = (f"MLP{list(arch)}" if not RESIDUAL[v]
                else f"MLP[{arch[0]}]x{len(arch)}+잔차")
        return (f"PPO v{v} {in_dim}x{frame_stack(v)}+{priv_dim(v)}(vf 특권)"
                f"={policy_width(v)} -> 정규화 -> {body}"
                f"({ACTIVATION.__name__})->{out}  x2(pi,vf)  {n_params(model):,} params")
    return (f"PPO {in_dim}x{FRAME_STACK}={policy_obs_dim(in_dim)}"
            f"->MLP{list(NET_ARCH)}({ACTIVATION.__name__})->{out}"
            f"  x2(pi,vf)  {n_params(model):,} params")
