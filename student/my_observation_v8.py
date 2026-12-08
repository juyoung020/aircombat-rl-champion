"""관측 판 8 = 판 3 관측(389 칸)과 같고 고도 칸 두 개(나 · 상대)만 다르다 (2026-11-19, 사용자 결정).

판 3 · 6 · 7: tanh((고도 - 19,000 ft) / 1,000 ft) -- 아래 실격선 근처가 가장 가파르다.
판 8:         clamp((고도 - 19,000 ft) / 2,000 ft, 0, 1) -- 고도 띠(20,000 +- 1,000 ft) 를 0 ~ 1 직선으로.
몸통 · 가공 칸 · 특권은 판 6 과 같다 (`my_network.V8Policy`).
"""
from my_observation_v3 import *  # noqa: F401,F403
from my_observation_v3 import DIM, NAMES  # noqa: F401
import my_observation_v3 as _V3

VERSION = 3          # 계산 경로는 판 3 그대로 (`gpu/fused_obs` 가 version 3 커널을 쓴다)


class State(_V3.State):
    alt_linear = True
