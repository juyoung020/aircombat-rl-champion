"""정책 -- 계약 진입점."""
from __future__ import annotations


import numpy as np

import my_network
import my_selfplay                                          # noqa: F401 -- 판 5 의 뒤 칸 (지연 임포트 금지)
import my_observation                                       # noqa: F401 -- 관측 v1
import my_observation_v2                                    # noqa: F401 -- 관측 v2
import my_observation_v3                                    # noqa: F401 -- 관측 v3
from my_env_config import ACTION_MODE


class Policy:


    ACTION_MODE = ACTION_MODE


    TOTAL_STEPS = my_network.TOTAL_STEPS

    @staticmethod
    def make_learner(make_env, seed: int, device: str):
        """학습기를 만든다.  `make_env`는 환경이 아니라 팩토리다."""
        return my_network.build(make_env, seed, device)

    def __init__(self, weights=None, device: str = "cpu", model=None,
                 t_max: float | None = None):
        """살아있는 `model`을 감싸거나, `weights`를 디스크에서 읽는다.

        **관측 판은 체크포인트가 정한다** (`my_network.version_of`) -- v1 이면 49 채널
        x 4 프레임, v2 면 343 채널 x 1 프레임, v3 면 389 채널 x 1 프레임, v2 이상은 뒤에
        가치망 특권 18 칸(여기서는 0 -- 정책망은 그 칸을 안 본다).  관측 모듈 셋 다 모듈
        스코프에서 임포트한다 (지연 임포트 금지).
        """
        self.model = model if model is not None else my_network.load(weights, device)
        self.version = my_network.version_of(self.model)
        #: 잘게 자른 행동 격자 정책 (`my_actions`) -- 칸마다 [-1, 1] 두 값.  9 칸 정책이면 None
        self.unit = my_network.act_unit(self.model)
        #: 판 5 -- 뒤 43 칸을 관측 39 채널로 만든다 (`my_selfplay.ExtraV5`)
        self.extra = None
        if self.version in (5, 6, 7, 8):
            self.extra = my_selfplay.ExtraV5(self.version)
        elif my_network.sees_extra(self.version):
            # 판 4 는 정책이 연료 · 무게 · 상대 명령 (뒤 40 칸) 을 본다.  채점기 관측(서버 9 값)만으로는
            # 못 만든다 -- 그 값을 받아 올 길을 붙이기 전에는 0 으로 채워 조용히 무너지지 않게 멈춘다.
            raise NotImplementedError("관측 판 4 제출 경로: 뒤 40 칸(연료·무게·상대 명령)의 출처가 없다 "
                                      "(학습 · 맞대결은 gpu/vec.py · my_selfplay.ExtraV4 가 만든다)")
        self.state = my_network.make_state(self.version, t_max=t_max)
        # 정책이 받는 것은 관측 한 벌이 아니라 **최근 `frame_stack` 벌**이다 (v1 4, v2 1).
        # 학습자 쪽과 같은 규약을 쓰려고 여기서도 `my_network.FrameStacker` 를 쓴다.
        self.stack = my_network.make_stacker(self.version)
        self.reset()

    def reset(self) -> None:
        """관측 누적과 프레임 스택을 버린다."""
        self.state.reset()
        self.stack.reset()
        if getattr(self, "extra", None) is not None:
            self.extra.reset()

    def act(self, obs):
        """원시 채널 -> 행동 하나.  평가·배치는 결정론으로 둔다."""
        x = self.state(obs)
        if self.state.new_episode:
            self.stack.reset()
        if self.extra is not None:
            x = np.concatenate((self.stack.push(x), self.extra(obs, self.state.new_episode))
                               ).astype(np.float16).astype(np.float32)
        else:
            x = my_network.policy_input(self.stack.push(x), self.version)
        a, _ = self.model.predict(x, deterministic=True)
        if my_network.is_continuous(self.model):
            a = np.asarray(a, dtype=np.float32).reshape(-1)        # 연속 -- [-1, 1] 두 칸 (SB3 가 잘라 준다)
            self.state.note_action(a)
            return a
        if self.unit is not None:
            # 잘게 자른 격자 -- 고른 칸의 [-1, 1] 두 값 (교수님 continuous 모드: x30 deg, x20 kt)
            u = self.unit[int(a)].copy()
            self.state.note_action(u)
            return u
        self.state.note_action(a)
        return int(a) if ACTION_MODE == "discrete" else a

    def __str__(self) -> str:
        return my_network.describe(self.model, self.state.dim)
