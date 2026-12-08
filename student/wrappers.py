"""환경 조립 -- 계약 진입점."""
from __future__ import annotations

import gymnasium as gym
import numpy as np

from aircombat_gym.wvr import obs as O

from my_env_config import (TRAIN_SPAWN, ACTION_MODE, N_RUNNERS, TRAIN_T_MAX, Spawn,
                           make_task)
from my_observation import State, action_deltas
import my_reward
from my_reward import RewardFunction
from my_runlog import FRAME_COLS, REPLAY_MAX_STEPS

#: 궤적 프레임에 담을 39채널 인덱스와 반올림 자리.  이름은 `my_runlog.FRAME_COLS` 가 정한다.
_FRAME = [O.index(n) for n in FRAME_COLS[1:13]]
_ROUND = (1, 1, 1, 4, 4, 4) * 2          # 위치는 0.1 m, 각도는 라디안 4자리


class Shaped(gym.Wrapper):
    """`State`와 `RewardFunction`을 입은 환경."""

    def __init__(self, env, state, reward_fn):
        super().__init__(env)
        self.state = state
        self.fn = reward_fn
        self._prev = None
        self.log = None
        # VecEnv 는 스텝마다 러너를 정확히 한 번씩 돌린다.  그래서 이 러너가 센
        # 스텝에 러너 수를 곱하면 학습기의 누적 스텝과 같다 -- 판 기록을 학습
        # 곡선과 같은 x 축에 얹으려고 쓴다.
        self._worker_steps = 0
        self._action = None
        self._selfplay = getattr(env.unwrapped, "selfplay", False)
        self._start()

        self.observation_space = gym.spaces.Box(
            -np.inf, np.inf, shape=(state.dim,), dtype=np.float32)

    def resume_at(self, steps: int) -> "Shaped":
        """이어받은 실행의 누적 타임스텝을 알려 준다.

        `step` 은 "이 판이 끝난 순간의 학습기 누적 타임스텝"이라, 뷰어가 판을
        곡선 위에 얹는 x 좌표다.  새 프로세스에서는 이 카운터가 0 부터 시작하므로,
        재개하면 이어 돈 판들이 곡선 맨 앞에 찍힌다 (재생 목록의 "이터 28" 이 그것).
        """
        self._worker_steps = max(0, int(steps) // N_RUNNERS)
        return self

    def attach_log(self, log) -> "Shaped":
        """판 기록을 붙인다.  `my_network.make_vec` 가 러너마다 하나씩 준다."""
        self.log = log
        self.fn.log_dir = getattr(log, "dir", None)   # 보상이 바뀌면 여기에 적힌다
        return self

    def _start(self) -> None:
        """판 하나치 누적을 연다."""
        self._steps = 0
        self._reward = 0.0
        self._first_wez = None
        self._longest = 0.0
        self._min_range = float("inf")
        self._frames: list[list[float]] = []

    def _act(self, action):
        """`Discrete` 환경은 python int를, `Box` 환경은 배열을 원한다."""
        return action if ACTION_MODE == "continuous" else int(action)

    def reset(self, **kw):
        # 보상 가중치는 판이 시작할 때만 다시 읽는다.  스텝마다 읽으면 한 판
        # 안에서 규칙이 바뀌어 그 판의 리턴이 무엇의 합인지 알 수 없게 된다.
        self.fn.reload()
        obs, info = self.env.reset(**kw)
        # `my_reward` 머리말).  잠금 1 초 때문에 첫 스텝에는 피해가 날 수 없다.
        self._prev = None
        self.state.reset()
        self._start()
        return self.state(obs), info

    def step(self, action):
        self._action = int(action) if ACTION_MODE != "continuous" else None
        self.state.note_action(action)
        obs, _, terminated, truncated, info = self.env.step(self._act(action))
        if truncated and not terminated and my_reward.TIMEOUT_TERMINAL \
                and info.get("outcome") == "timeout":
            # 시간초과 = 판의 진짜 끝 (`my_reward.TIMEOUT_TERMINAL`).  SB3 가
            # `TimeLimit.truncated` 로 V(s_T) 를 부트스트랩하지 않게 한다.
            terminated, truncated = True, False
        reward = float(self.fn(info, self._prev, info.get("won")))
        self._prev = dict(info)
        done = terminated or truncated
        if self.log is not None:
            self._record(obs, info, reward, done)
        if done and self._selfplay:
            # 판 결과를 상대풀에 돌려준다.  러너가 별도 프로세스일 수 있으므로
            # 직접 넣지 않고 info 에 실어 보낸다 -- 받는 쪽은 `my_network._PoolBridge`.
            foe = getattr(self.env.unwrapped, "_foe", None)
            # 승 1.0 / 무 0.5 / 패 0.0.  Elo 는 무승부를 반 점으로 세야 한다 --
            # 무승부를 패로 세면 서로 비기기만 해도 레이팅이 계속 내려간다.
            out = info.get("outcome")
            score = (1.0 if info.get("won") else
                     0.5 if out in ("timeout", "mutual") else 0.0)
            info["selfplay"] = (getattr(foe, "name", "?"), score)
        return self.state(obs), reward, terminated, truncated, info

    def _actions(self) -> list:
        """이 스텝에 양쪽이 누른 것.  재생 화면이 읽는다.

        상대 쪽은 `my_selfplay.Driver` 만 남긴다 -- 스크립트 봇은 인덱스를
        거치지 않고 델타를 바로 내므로 `last` 가 없다.  그때는 null 이다.
        """
        a = self._action
        own = [a, *action_deltas(a)] if a is not None else [None, None, None]
        foe = getattr(self.env.unwrapped, "_foe", None)
        got = getattr(foe, "last", None)
        return own + (list(got) if got else [None, None, None]) + self._controls()

    def _controls(self) -> list:
        """양쪽 기체가 이 스텝에 실제로 먹은 조종입력 8 개.

        정책은 기수·속도 **목표의 델타**만 낸다.  롤/피치/요/스로틀은 오토파일럿이
        그 목표를 좇아 만든 것이고 (`core/aircraft.py:88-96`), 마지막 값이
        `Aircraft.last` 에 남아 있다.
        """
        env = self.env.unwrapped
        out = []
        for seat in (getattr(env, "seat", None), getattr(env, "foe_seat", None)):
            ac = getattr(getattr(env, "_combat", None), "ac", {}).get(seat)
            o = getattr(ac, "last", None)
            out += ([round(o.aileron, 3), round(o.elevator, 3),
                     round(o.rudder, 3), round(o.throttle, 3)]
                    if o is not None else [None] * 4)
        return out

    def close(self):
        """환경을 닫을 때 기록 파일도 닫는다.

        안 닫으면 핸들이 남아 윈도우에서 실행 폴더를 지울 수 없고, 러너를 여러 번
        만드는 스크립트에서는 핸들이 쌓인다.
        """
        if self.log is not None:
            self.log.close()
            self.log = None
        return self.env.close()

    def _record(self, obs, info, reward: float, done: bool) -> None:
        """판 단위 누적.  끝나면 한 줄과 궤적을 기록한다.

        `first_wez` 와 `longest_track` 은 환경이 주지 않는다 -- `tools/grade.py:47-50`
        이 채점 루프에서 직접 쌓는 것과 같은 방식으로 여기서 만든다.
        """
        self._steps += 1
        self._worker_steps += 1
        self._reward += reward
        if info["in_wez"] and self._first_wez is None:
            self._first_wez = round(float(info["t"]), 2)
        self._longest = max(self._longest, float(info["track_time"]))
        self._min_range = min(self._min_range, float(info["range"]))
        if len(self._frames) < REPLAY_MAX_STEPS:
            self._frames.append(
                [round(float(info["t"]), 2)]
                + [round(float(obs[i]), n) for i, n in zip(_FRAME, _ROUND)]
                + [round(float(info["own_health"]), 4),
                   round(float(info["opp_health"]), 4),
                   int(bool(info["in_wez"])), int(bool(info["opp_in_wez"])),
                   round(float(info["track_time"]), 2)]
                + self._actions())
        if not done:
            return

        # gymnasium 1.2.2 의 `Wrapper` 에는 속성 포워딩이 없다.  `unwrapped` 를 거친다.
        foe = getattr(self.env.unwrapped, "_foe", None)
        rate = getattr(foe, "rate", None)
        name = getattr(foe, "name", "?")
        self.log.episode(dict(
            step=self._worker_steps * N_RUNNERS,
            steps=self._steps,
            t=round(float(info["t"]), 2),
            outcome=info.get("outcome"),
            won=bool(info.get("won")),
            opponent=name,
            # 시작 조건을 맞바꾼 판인가 (`my_env_config.Task.swap_seats`) -- 동쪽·남향·325 kt 출발.
            # 판이 끝난 스텝에 적으므로 러너의 자동 리셋 전 값이다.
            swapped=bool(getattr(self.env.unwrapped, "swapped", False)),
            opp_rate=None if rate is None else round(float(rate), 2),
            # 선회율이 판마다 연속값이라 그대로 키로 쓰면 상대가 판 수만큼 늘어난다.
            opp_key=name if rate is None else f"{name}@{round(abs(float(rate)))}",
            own_health=round(float(info["own_health"]), 4),
            opp_health=round(float(info["opp_health"]), 4),
            wez_time=round(float(info.get("wez_time", 0.0)), 2),
            first_wez=self._first_wez,
            longest_track=round(self._longest, 2),
            min_range=round(self._min_range, 1),
            reward=round(self._reward, 3),
        ), self._frames)
        self._start()


def make_env(seed: int | None = None, shaped: bool = True,
             spawn: Spawn | None = None) -> gym.Env:
    """태스크 환경을 만든다.

    학습(`shaped=True`)은 좌우 2000 ft 배치에서 셀프플레이 풀을 상대한다.
    `shaped=False` 는 원본 배치(임의 방위 + Circler) 그대로의 환경이다.  `train.py` 의
    val 이 쓰던 것인데 val 을 뺐으므로(2026-09-16) 지금 학습 경로에서는 안 쓴다.
    """
    if shaped:
        env = make_task(spawn=spawn or TRAIN_SPAWN, seed=seed, selfplay=True,
                        t_max=TRAIN_T_MAX)
        return Shaped(env, State(t_max=env.t_max), RewardFunction())
    return make_task(spawn=spawn, seed=seed)
