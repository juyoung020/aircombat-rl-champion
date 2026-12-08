"""배치 관측 판 8 (`my_observation_v8` 의 배치판) -- 판 3 과 같고 고도 칸만 직선 0 ~ 1."""
from gpu.obs_v3 import *  # noqa: F401,F403
from gpu.obs_v3 import DIM, NAMES  # noqa: F401
from gpu import obs_v3 as _G3

VERSION = 3


class BatchState(_G3.BatchState):
    alt_linear = True
