"""셀프플레이 상대풀 -- 지난 나 자신 + 고정 상대(스크립트 봇), 못 이긴 쪽을 더 자주 만난다.

구성은 `my_pool.yaml` 이 정하고 **학습 중에 바꿀 수 있다** (`Pool.reload`).  파일이
없을 때의 기본이 아래 `SLOTS`(6) 와 `FIXED_DEFAULT`(["ace"]) 다 -- 숫자를 여기 적어
두지 않는 이유는 파일이 이기기 때문이다 (지금 `my_pool.yaml` 은 `slots: 0`, 즉 ace 전용).

커리큘럼(스폰 난이도 단계) 대신 쓴다.  난이도를 우리가 손으로 매기는 대신
**지난 나 자신**을 상대로 세우고, 성적이 나쁜 슬롯을 더 자주 뽑는다.

풀이 도는 규칙은 하나다: **승률 80% 를 넘긴 상대는 내보내고 그 자리에 지금
정책을 넣는다.**  못 이기고 있으면 풀은 그대로다 -- 난이도가 시계가 아니라
실력을 따라간다.

## 프로세스가 갈라져 있다

`VEC = "subproc"` 이면 러너(`my_env_config.N_RUNNERS`, 지금 28 개)가 **각각 별도
프로세스**다.  그래서 역할을 나눈다.

    학습 프로세스   스냅샷을 찍고, 전적을 모으고, 은퇴를 판정하고, 파일로 낸다
    러너 프로세스   그 파일을 읽어 상대를 고르고, 판 결과를 info 로 돌려보낸다

**결정은 학습 프로세스에서만 한다.**  워커마다 판정하면 워커 수만큼 다른 풀이
생기고 은퇴도 따로 일어나, 무엇과 붙어 온 것인지 알 수 없게 된다.

    pool.pt      슬롯 가중치 + 전적.  슬롯 **집합이 바뀔 때만** 쓴다 (수 MB)
    pool_w.json  태그 -> 뽑을 가중치.  전적이 바뀔 때마다 쓴다 (수백 바이트)

워커는 `pool_w.json` 은 판마다 읽고 `pool.pt` 는 mtime 이 달라졌을 때만 읽는다.
판 결과는 `wrappers.Shaped` 가 `info["selfplay"]` 에 실어 보내고, 학습
프로세스의 `_PoolBridge`(`my_network`) 가 받아 `report()` 한다.

`VEC = "dummy"` 면 학습기와 러너가 한 프로세스라 파일을 거치지 않는다 --
`is_learner()` 가 그 갈림길이다.
"""
from __future__ import annotations

import copy
import math
import json
import os
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

from aircombat_gym.wvr.baselines import BY_NAME, Bot, Circler

from my_observation import State, action_deltas

SLOTS = 6                   # 셀프플레이 슬롯 수 (지난 나 자신)

#: 풀에 늘 있는 **고정 상대**(스크립트 봇).  졸업·은퇴·스냅샷 대상이 아니고, 뽑히는 비중만
#: 다른 슬롯과 똑같이 Elo 로 정해진다 (2026-09-16).  `ace` 는 환경이 주는 가장 강한 스크립트
#: 상대라 셀프플레이가 자기들끼리 도는 동안에도 기준점이 된다 (`wvr/baselines.py`).
#: 이름이 `self@...` 가 아니어서 판 기록·뷰어에서 바로 갈린다.
#:
#: **학습 중에 바꿀 수 있다** -- `my_pool.yaml` 을 고치면 다음 롤아웃에 반영된다
#: (`Pool.reload`).  쓸 수 있는 이름은 `wvr/baselines.BY_NAME`: circler / pursuit / lead /
#: ace / evader.
FIXED_DEFAULT = ["ace"]
CONF_FILES = (Path(__file__).resolve().parent / "my_pool.yaml",
              Path(__file__).resolve().parent / "my_pool.json")
#: 스냅샷 최소 간격 [**이터**].  스텝이 아니다 -- `my_network.iters_of` 주석 참고.
SNAPSHOT_EVERY_IT = 20
WINDOW = 40                 # 승률을 재는 최근 판 수
FLOOR = 0.05                # 다 이긴 상대도 이만큼 가중치는 남긴다
RETIRE_AT = 0.80            # 이 승률을 넘긴 상대는 내보낸다
RETIRE_MIN_N = 10           # 다만 이만큼은 붙어 보고 나서 -- 3판 3승은 승률이 아니다

# Elo.  누구를 더 만날지는 승률이 아니라 여기서 나온다.
ELO_START = 1000.0
ELO_K = 24.0                # 한 판이 레이팅을 움직이는 폭
PFSP_P = 2.0                # 가중치 = FLOOR + (1 - 이길 확률)^P.  클수록 어려운 쪽에 쏠린다

SLOTS_F = "pool.pt"
WEIGHTS_F = "pool_w.json"


class _Slot:
    """얼린 정책 하나와 그 상대로 낸 최근 성적."""

    def __init__(self, tag: str, policy, elo: float = ELO_START) -> None:
        self.tag = tag
        self.policy = policy
        self.elo = float(elo)
        self.recent: deque[int] = deque(maxlen=WINDOW)

    @property
    def rate(self) -> float | None:
        return sum(self.recent) / len(self.recent) if self.recent else None

    @property
    def beaten(self) -> bool:
        """`RETIRE_MIN_N`(10) 판 이상 붙어 봤고 승률이 `RETIRE_AT`(0.80) 이상인가.

        판 수 조건이 따로 있는 이유: 3 판 3 승은 승률이 아니다.  넘겼으면 그 상대에게서
        배울 것이 없으므로 `Pool.tick` 이 슬롯을 비운다.
        """
        return len(self.recent) >= RETIRE_MIN_N and self.rate >= RETIRE_AT


def expected(a: float, b: float) -> float:
    """Elo `a` 가 `b` 를 상대로 딸 기대 점수.  표준 로지스틱(400 스케일)."""
    return 1.0 / (1.0 + 10.0 ** ((b - a) / 400.0))


class ExtraV4:
    """관측 판 4 의 뒤 40 칸을 CPU 환경(JSBSim)에서 만든다 -- `gpu/vec.GpuVec._priv_fill` 과 같은 칸 · 눈금.

        [ 0, 15)  상대 직전 5 수 원시 명령 (기수 도/30, 속도 kt/20, 고도 ft/1000), 최근 것이 앞
        [15, 18)  상대 오토파일럿 목표 오차 tanh(기수 도/30, 속도 kt/20, 고도 ft/1000)
        [18, 36)  나 · 상대 서버 9 값 (x, y, h [km], phi, theta, psi [rad], vx, vy, vz [100 m/s])
        [36, 40)  연료 [1,000 lb] 나 · 상대, 무게 = 빈 무게 + 연료 [10,000 lb] 나 · 상대

    상대가 실제로 낸 명령은 `Aircraft.step` 을 이 프로세스 안에서 감싸 기록한다 (원본 파일은 그대로).
    """

    SCALE = np.array((30.0, 20.0, 1000.0))
    RAW = np.array((1e-3, 1e-3, 1e-3, 1.0, 1.0, 1.0, 1e-2, 1e-2, 1e-2))
    EMPTY_LBS = 17630.0              # `gpu/f16_core.MassModel.EMPTY_LBS` (GPU 학습과 같은 무게 식)

    def __init__(self, env, side: str) -> None:
        self.env = env
        self.me = side
        self.op = "blue" if side == "red" else "red"
        self.hist = np.zeros((5, 3))
        self._seen = None

    def _ac(self, side):
        c = getattr(self.env, "_combat", None) or getattr(self.env.unwrapped, "_combat")
        ac = c.ac[side]
        if not getattr(ac, "_v4_wrapped", False):
            orig = ac.step

            def step(dh=0.0, dv=0.0, da=0.0, _o=orig, _a=ac):
                _a._v4_last = (float(dh), float(dv), float(da))
                _a._v4_n = getattr(_a, "_v4_n", 0) + 1
                return _o(dh, dv, da)
            ac.step = step
            ac._v4_wrapped = True
            ac._v4_last, ac._v4_n = (0.0, 0.0, 0.0), 0
        return ac

    def reset(self) -> None:
        self.hist[:] = 0.0
        self._seen = None

    def __call__(self, obs, new_episode: bool) -> np.ndarray:
        from aircombat_gym.wvr import obs as O
        me, op = self._ac(self.me), self._ac(self.op)
        if new_episode or self._seen is None:
            self.hist[:] = 0.0
            self._seen = op._v4_n
        elif op._v4_n != self._seen:
            self.hist[1:] = self.hist[:-1].copy()
            self.hist[0] = op._v4_last
            self._seen = op._v4_n
        d = O.unpack(obs)
        s = op.state
        e_psi = (math.degrees(op.psi_cmd - s.psi) + 180.0) % 360.0 - 180.0
        err = np.tanh(np.array((e_psi, op.v_cmd_kt - s.v / 0.514444,
                                op.alt_cmd_ft - s.h / 0.3048)) / self.SCALE)
        keys = ("x", "y", "h", "phi", "theta", "psi", "vx", "vy", "vz")
        raw = [np.array([d[f"{w}_{k}"] for k in keys]) * self.RAW for w in ("own", "opp")]
        fuel = np.array([float(a.backend._fdm["propulsion/total-fuel-lbs"]) for a in (me, op)])
        return np.concatenate([(self.hist / self.SCALE).ravel(), err, raw[0], raw[1],
                               fuel * 1e-3, (fuel + self.EMPTY_LBS) * 1e-4]).astype(np.float32)


class ExtraV5:
    """관측 판 5 의 뒤 43 칸 -- 교수님 배틀 관측 39 채널만으로 만든다 (제출 경로 `policy.Policy` 도 이것을 쓴다).

        [ 0, 18)  특권 (가치망 전용, 정책망은 가린다) -- 여기서는 0
        [18, 43)  39 채널 가공 25 칸 (`my_network` v5 머리말, `gpu/vec.GpuVec._fill_v5` 와 같은 식)

    무게 비율의 경과 시간은 판 시작부터 센 결정 수 x 0.05 s (`new_episode` 에서 0).
    """

    def __init__(self, version: int = 5) -> None:
        self.steps = 0
        self.version = int(version)

    def reset(self) -> None:
        self.steps = 0

    def __call__(self, obs, new_episode: bool) -> np.ndarray:
        import my_network as N
        from aircombat_gym.core.envelope import n_max
        from aircombat_gym.wvr import obs as O
        if new_episode:
            self.steps = 0
        d = O.unpack(obs)
        t = self.steps * 0.05
        self.steps += 1
        out = np.zeros(N.PRIV_DIM + N.EXTRA_DIMS[self.version], dtype=np.float64)

        def put(i, vals):
            out[i:i + len(vals)] = vals

        for w, i in (("own", 18), ("opp", 24)):
            put(i, np.tanh([d[f"{w}_p"], d[f"{w}_q"], d[f"{w}_r"]]))
            put(i + 3, np.tanh(np.array([d[f"{w}_nx"], d[f"{w}_ny"], d[f"{w}_nz"]]) / 3.0))
        put(30, [d["own_health"], d["opp_health"], d["own_health"] - d["opp_health"]])
        put(33, np.tanh([d["own_track_time"], d["opp_track_time"]]))
        put(35, [d["own_in_wez"], d["opp_in_wez"]])
        put(37, [d["own_dist_to_boundary"] / N.ARENA_R_M, d["opp_dist_to_boundary"] / N.ARENA_R_M])
        ang = math.atan2(-d["own_x"], -d["own_y"]) - d["own_psi"]
        put(39, [math.sin(ang), math.cos(ang)])
        put(41, [d["t_remaining"] / N.T_REF_S, N.mass_ratio(t)])
        if self.version in (6, 7, 8):
            # 오토파일럿 양력 예산 (`gpu/vec.GpuVec._fill_env` 와 같은 식)
            nm, nz, om = [], [], []
            for w in ("own", "opp"):
                v = max(1.0, math.sqrt(d[f"{w}_vx"] ** 2 + d[f"{w}_vy"] ** 2 + d[f"{w}_vz"] ** 2))
                m = n_max(v / 0.514444, d[f"{w}_h"] / 0.3048)
                nm.append(m)
                nz.append(d[f"{w}_nz"])
                om.append(9.80665 * math.sqrt(max(0.0, m * m - 1.0)) / v)
            put(43, [nm[0] / 9.0, nm[1] / 9.0, math.tanh(nm[0] - 0.35 - nz[0]),
                     math.tanh(nm[1] - 0.35 - nz[1]), om[0] * 5.0, om[1] * 5.0])
        if self.version == 7:
            # 참값 가공 8 칸 (`gpu/vec.GpuVec._fill_dyn` 과 같은 식) -- 선회율 · Ps · 가속도 · 곡률, 나 · 상대
            vals = []
            for w in ("own", "opp"):
                phi, th, psi = d[f"{w}_phi"], d[f"{w}_theta"], d[f"{w}_psi"]
                vx, vy, vz = d[f"{w}_vx"], d[f"{w}_vy"], d[f"{w}_vz"]
                v = max(1.0, math.sqrt(vx * vx + vy * vy + vz * vz))
                vh = max(1.0, math.hypot(vx, vy))
                vn, ve, vd = vy, vx, -vz
                cph, sph, cth, sth = math.cos(phi), math.sin(phi), math.cos(th), math.sin(th)
                cps, sps = math.cos(psi), math.sin(psi)
                u = cth * cps * vn + cth * sps * ve - sth * vd
                w_ = (sph * sth * cps - cph * sps) * vn + (sph * sth * sps + cph * cps) * ve + sph * cth * vd
                w2 = (cph * sth * cps + sph * sps) * vn + (cph * sth * sps - sph * cps) * ve + cph * cth * vd
                # 관측 nz 는 수평비행 +1 (= -비력 z) -- 몸체 비력 = (nx, ny, -nz)
                fv = (d[f"{w}_nx"] * u + d[f"{w}_ny"] * w_ - d[f"{w}_nz"] * w2) / v
                psidot = (d[f"{w}_q"] * sph + d[f"{w}_r"] * cph) / max(abs(cth), 0.05) * (1.0 if cth >= -1e-9 else -1.0)
                vals.append((psidot * 5.0, math.tanh(v * fv * 0.01),
                             math.tanh(9.80665 * (fv - vz / v) * 0.1), math.tanh(psidot / vh * 1500.0)))
            put(49, [x for k in range(4) for x in (vals[0][k], vals[1][k])])
        return out.astype(np.float32)


class Driver(Bot):
    """슬롯 하나를 한 판 동안 몬다.

    `State` 와 **프레임 스택**이 판마다 새것이어야 해서 판마다 하나씩 만든다.
    받는 `obs` 는 환경이 **상대 좌석 기준**으로 인코딩해 준 39채널이라
    (`envs/base.py:469`), 우리 `State` 를 그대로 태우면 된다.

    쌓는 규약은 `my_network.FrameStacker` 하나에서 온다 -- 학습자는 `VecFrameStack`
    이 쌓아 주고 상대는 여기서 쌓는데, 둘이 다르면 **같은 가중치가 다른 입력을 받는다.**
    """

    def __init__(self, slot: _Slot, env, deterministic: bool = False) -> None:
        import my_network
        self.slot = slot
        self.name = slot.tag
        self.decode = env.decode
        # 관측 판은 **그 정책이** 정한다 (v1 49 x 4, v2 325 + 특권 0 칸) -- 같은 판의
        # 관측을 넣지 않으면 폭부터 안 맞는다.  정책이 없는 슬롯(봇)은 v1 그대로.
        self.version = (my_network.version_of(slot.policy)
                        if slot.policy is not None else 1)
        self.state = (State(t_max=env.t_max) if self.version == 1
                      else my_network.make_state(self.version, t_max=env.t_max))
        self.stack = (my_network.FrameStacker() if self.version == 1
                      else my_network.make_stacker(self.version))
        self._pad = my_network.priv_dim(self.version)
        self._N = my_network
        #: 판 4 -- 뒤 40 칸을 실제 값으로 (정책망이 본다)
        self.extra = (ExtraV5(self.version) if self.version in (5, 6, 7, 8)
                      else ExtraV4(env, slot.tag) if my_network.sees_extra(self.version) else None)
        self.deterministic = bool(deterministic)
        #: 연속 행동 정책 (Box) -- 평균 (+ 학습 중엔 표준편차 잡음), [-1, 1] 두 칸
        self.cont = slot.policy is not None and my_network.is_continuous(slot.policy)
        #: 잘게 자른 행동 격자 정책 (`my_actions`) -- 칸마다 [-1, 1] 두 값 (칸 수, 2).  9 칸 정책이면 None
        self.unit = my_network.act_unit(slot.policy) if slot.policy is not None else None
        #: 하이브리드 -- `override(obs, a) -> a'` 가 있으면 정책 행동을 덮어쓸 수 있다 (`my_h2h` 의 `hyb:`)
        self.override = None
        self.encode = env.encode_action
        self.dev = (next(slot.policy.parameters()).device
                    if slot.policy is not None else torch.device("cpu"))
        self.last = None

    def reset(self) -> None:
        self.state.reset()
        self.stack.reset()
        if self.extra is not None:
            self.extra.reset()
        self.last = None            # 재생 화면에 띄울 "상대가 누른 것"

    def act(self, info=None, obs=None):
        """상대 한 수.  SB3 `predict` 대신 정책 모듈을 직접 돌린다.

        러너가 매 스텝 부르는 자리라 `predict` 의 입력 변환·분포 객체 비용이 크다 --
        러너 한 스텝 0.89 ms 중 0.32 ms 가 여기였다.  같은 모듈을 같은 순서로 부르므로
        로짓이 같다(3,000 스텝 최대 차이 0, argmax 3,000/3,000 일치).  0.32 -> 0.14 ms.
        샘플링은 `Categorical.sample` 과 같은 torch 전역 난수로 `multinomial` 이다.
        학습 중에는 확률적으로 고른다 -- 결정론이면 상대가 한 수만 둔다.  평가
        (`my_h2h.py --deterministic`)에서만 `deterministic=True` 로 argmax 를 쓴다.
        """
        p = self.slot.policy
        if self.state.new_episode:
            self.stack.reset()      # 판이 바뀌었으면 이력을 버린다 (0 으로)
        x = self.stack.push(self.state(obs))
        if self.extra is not None:
            # 학습과 같은 fp16 반올림 (`my_network.policy_input`).  새 판 감지는 이번 관측 기준
            x = np.concatenate((x, self.extra(obs, self.state.new_episode))
                               ).astype(np.float16).astype(np.float32)
        elif self._pad:
            x = self._N.policy_input(x, self.version)
        with torch.inference_mode():
            t = torch.from_numpy(x).unsqueeze(0).to(self.dev)
            logits = p.action_net(p.mlp_extractor.forward_actor(p.pi_features_extractor(t)))
            if self.cont:
                u = logits[0] if self.deterministic else logits[0] + p.log_std.exp() * torch.randn_like(logits[0])
                u = u.clamp(-1.0, 1.0).cpu().numpy().astype(np.float32)
            else:
                a = (int(logits.argmax(-1)) if self.deterministic
                     else int(torch.multinomial(torch.softmax(logits, -1), 1)))
        if self.cont:
            self.state.note_action(u)
            dh, dv = action_deltas(u)
            self.last = (u, dh, dv)
            return (dh, dv, 0.0)
        if self.unit is not None:
            # 잘게 자른 격자 -- 고른 칸의 [-1, 1] 두 값을 교수님 continuous 해석 그대로 푼다 (x30 deg, x20 kt)
            u = self.unit[int(a)].copy()
            self.state.note_action(u)
            dh, dv = action_deltas(u)
            self.last = (u, dh, dv)
            return (dh, dv, 0.0)
        if self.override is not None:
            a = int(self.override(obs, a))
        self.state.note_action(a)
        dh, dv = action_deltas(a)
        self.last = (int(a), dh, dv)
        # 🔴 env.decode 가 아니라 격자 델타 그대로 (2026-11-20) -- 연속 모드 환경 (빨강이 연속 정책) 의 `decode` 는
        # 정수를 [-1, 1] 로 읽어 늘 (+30, +20) 이 됐다 (이산 상대가 판마다 오른쪽 최대 선회만 해 가짜 승리).
        return (dh, dv, 0.0)


def _swap(path: Path, write, required: bool = True) -> None:
    """같은 폴더의 임시 파일에 쓰고 갈아끼운다.

    워커가 반쯤 쓰인 파일을 읽으면 그 판이 통째로 날아간다.  `os.replace` 는
    같은 볼륨 안에서 원자적이다.

    **윈도우에서는 누가 읽고 있으면 갈아끼우기가 거부된다** (`PermissionError`,
    WinError 5).  러너가 판마다 `pool_w.json` 을 열기 때문에, 러너를 4 -> 24 로 늘린
    2026-09-16 실행이 27.8 만 스텝에서 이것으로 죽었다.  잠깐씩 기다려 다시 한다.
    `required=False` 면 끝내 못 바꿔도 넘어간다 -- 다음 판 끝에 또 쓴다.
    """
    tmp = path.with_name(path.name + ".tmp")
    write(tmp)
    for i in range(40):                      # 최대 약 2 초
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.05)
    if required:
        os.replace(tmp, path)                # 마지막 한 번.  실패하면 그대로 올린다
    else:
        tmp.unlink(missing_ok=True)


def _read_conf() -> dict | None:
    """`my_pool.yaml`(없으면 `.json`) 을 읽는다.  없거나 깨졌으면 None."""
    for f in CONF_FILES:
        if not f.is_file():
            continue
        try:
            text = f.read_text(encoding="utf-8")
            if f.suffix == ".yaml":
                import yaml
                return yaml.safe_load(text) or {}
            return json.loads(text)
        except (OSError, ValueError, ImportError):
            return None          # 쓰는 중이거나 깨졌다 -- 지금 설정을 유지한다
    return None


class Pool:
    def __init__(self) -> None:
        self.slots: list[_Slot] = []
        self._model = None
        self._dir: Path | None = None
        self._next_at = 0
        self._n = 0
        self._elo = ELO_START    # 지금 학습 중인 정책의 레이팅
        self._used: set[str] = set()   # 지금까지 쓴 슬롯 이름 (겹치지 않게)
        self._v = 0              # 슬롯 집합의 판.  바뀌면 워커가 가중치를 다시 읽는다
        self._seen = None        # 워커가 마지막으로 읽은 pool.pt 의 mtime
        self.fixed: list[_Slot] = [_Slot(tag, None) for tag in FIXED_DEFAULT]
        self.slot_max = SLOTS    # `my_pool.yaml` 이 덮어쓸 수 있다
        self._conf_mtime = None

    @property
    def all_slots(self) -> list:
        """뽑기·전적·비중이 도는 단위.  셀프플레이 슬롯 + 고정 상대."""
        return [*self.slots, *self.fixed]

    def _bot(self, slot: "_Slot", env):
        """슬롯 하나를 이 판의 상대로.  고정 상대는 스크립트 봇, 나머지는 얼린 정책."""
        if slot.policy is None:
            bot = BY_NAME[slot.tag]()
            bot.name = slot.tag
            return bot
        return Driver(slot, env)

    def reload(self) -> bool:
        """`my_pool.yaml` 이 바뀌었으면 고정 상대·슬롯 수를 갈아끼운다.  바뀌었으면 True.

        **학습을 끄지 않고 풀을 고치려고 있다.**  학습 프로세스만 읽고(러너는 `pool.pt` 로
        따라온다), 롤아웃마다 `stat` 한 번이라 부담이 없다.  들고 있던 상대의 레이팅·전적은
        이름이 같으면 그대로 이어 간다.

            fixed: [ace, evader]   # 스크립트 고정 상대 (`wvr/baselines.BY_NAME`)
            slots: 6               # 셀프플레이 슬롯 수

        파일이 없으면 기본값(`FIXED_DEFAULT`, `SLOTS`)이다.  이름을 잘못 적으면 그 줄만 버린다 --
        학습을 멈출 이유가 아니다.
        """
        if not self.is_learner():
            return False
        f = next((x for x in CONF_FILES if x.is_file()), None)
        try:
            m = f.stat().st_mtime if f else None
        except OSError:
            return False
        if m == self._conf_mtime:
            return False
        self._conf_mtime = m
        conf = _read_conf() if f else {}
        if conf is None:
            return False
        want = [str(x) for x in (conf.get("fixed", FIXED_DEFAULT) or []) if str(x) in BY_NAME]
        raw = conf.get("slots", SLOTS)
        slots = SLOTS if raw is None else int(raw)   # 0 은 유효한 값이다 -- 고정 상대하고만 붙는다
        keep = {s.tag: s for s in self.fixed}
        new_fixed = [keep.get(tag) or _Slot(tag, None, self._elo) for tag in want]
        changed = ([s.tag for s in self.fixed] != want) or (slots != self.slot_max)
        self.fixed = new_fixed
        self.slot_max = max(0, slots)
        if len(self.slots) > self.slot_max:          # 줄였으면 오래된 것부터 뺀다
            self.slots = self.slots[len(self.slots) - self.slot_max:]
        if changed:
            self._v += 1
            self.publish(full=True)
            print(f"    상대풀 갱신 -- 고정 {want or '없음'}, 셀프플레이 슬롯 {self.slot_max}",
                  flush=True)
        return changed

    def is_learner(self) -> bool:
        return self._model is not None

    def weight(self, slot: _Slot) -> float:
        """이 슬롯을 뽑을 가중치.

        **못 이길수록 크다.**  기준은 최근 승률이 아니라 Elo 로 낸 기대 승률이다 --
        승률은 그 상대와 붙은 판만 보지만 Elo 는 다른 슬롯과의 결과까지 통해
        전해지므로, 몇 판 안 붙은 상대도 대략 어느 정도인지 알 수 있다.

        `(1 - p)^2` 는 PFSP 의 hard 가중이다.  선형(`1 - p`)이면 5:1 인 쏠림이
        제곱에서는 20:1 가까이 되어, 지고 있는 상대에 실제로 시간이 간다.
        """
        p = expected(self._elo, slot.elo)
        return FLOOR + (1.0 - p) ** PFSP_P

    # -- 학습 프로세스 -------------------------------------------------------

    def attach(self, model, run_dir: Path | None = None) -> None:
        """`my_network.build` 가 학습기를 물린다.

        🔴 **`_next_at` 은 이터다.**  `tick()` 이 `it >= self._next_at` 으로
        비교하는데 전에는 여기서 `num_timesteps`(스텝)를 넣었다.  새 실행은
        0 이라 안 드러나지만 **재개하면** (`build()` 이 `restore` 다음에 이것을
        부른다) 값이 수십억이 되어 **스냅샷이 영원히 안 찍힌다.**  게다가
        `restore()` 가 `pool.pt` 에서 살려 둔 이터 기준 `next_at` 까지 이 줄이
        덮어썼다.

        `max` 로 두는 이유: 되살린 값이 앞으로의 이터면 그대로 존중하고
        (`restore` 를 무의미하게 만들지 않는다), 없거나 이미 지난 값이면
        지금 이터로 당긴다.
        """
        self._model = model
        self._dir = run_dir
        import my_network                  # 순환 임포트라 `tick()` 처럼 지연한다
        self._next_at = max(int(self._next_at), my_network.iters_of(model))

    def tick(self) -> None:
        """이긴 상대를 내보내고, 빈 자리에 지금 정책을 넣는다.

        고정 간격으로 밀어내는 링버퍼가 아니다 -- 자리는 **이겨서** 난다.
        아직 아무도 못 이기면 풀은 그대로고, 계속 같은 상대와 붙는다.
        빈 자리를 바로 채우지 않고 `SNAPSHOT_EVERY_IT` 만큼 기다리는 것은, 방금
        넣은 것과 거의 같은 가중치를 또 넣으면 슬롯만 낭비되기 때문이다.
        """
        if self._model is None:
            return
        gone = [s for s in self.slots if s.beaten]
        for s in gone:
            self.slots.remove(s)
        import my_network
        it = my_network.iters_of(self._model)
        room = len(self.slots) < self.slot_max and it >= self._next_at
        if room:
            self._next_at = it + SNAPSHOT_EVERY_IT
            frozen = copy.deepcopy(self._model.policy)
            frozen.set_training_mode(False)
            for p in frozen.parameters():
                p.requires_grad_(False)
            # 스냅샷은 찍히는 순간의 나 자신이다 -- 레이팅도 그대로 물려받는다.
            self.slots.append(_Slot(self._tag(steps), frozen, self._elo))
            self._n += 1
        if gone or room:
            self._v += 1
            self.publish(full=True)

    def _tag(self, steps: int) -> str:
        """슬롯 이름 = **몇 이터의 나인가**.

        일련번호(`self@0`, `self@1`)로는 그 상대가 얼마나 옛날인지 알 수 없었다.
        이터를 넣으면 전적 표에서 "이터 40 의 나한테는 이기고 이터 220 의 나한테는
        진다" 가 바로 읽힌다.  같은 이터에 둘이 찍히면(은퇴 직후) 뒤에 글자를 붙여
        이름이 겹치지 않게 한다.
        """
        k = (int(getattr(self._model, "n_steps", 0))
             * int(getattr(self._model, "n_envs", 0)))
        it = steps // k if k else self._n
        used = {x.tag for x in self.slots} | self._used
        tag = f"self@{it}"
        for suf in ("", *"bcdefgh"):
            tag = f"self@{it}{suf}"
            if tag not in used:
                break
        self._used.add(tag)
        return tag

    def report(self, name: str, score: float) -> None:
        """판 결과.  `score` 는 승 1.0 / 무 0.5 / 패 0.0.

        Elo 는 양쪽을 같이 움직인다.  상대가 얼어 있어도 그 레이팅은 "실력"이
        아니라 "지금까지의 추정"이라, 결과가 나오면 같이 고쳐져야 한다.
        """
        for s in self.all_slots:
            if s.tag != name:
                continue
            p = expected(self._elo, s.elo)
            self._elo += ELO_K * (score - p)
            s.elo += ELO_K * ((1.0 - score) - (1.0 - p))
            s.recent.append(1 if score >= 1.0 else 0)   # 은퇴 판정은 순수 승률
            return

    def publish(self, full: bool = False) -> None:
        """워커가 읽을 파일을 낸다.  전적만 바뀌었으면 작은 쪽만 쓴다."""
        if self._dir is None or not self.all_slots:
            return
        if full or not (self._dir / SLOTS_F).exists():
            _swap(self._dir / SLOTS_F, lambda f: torch.save(self.state(), f))
        _swap(self._dir / WEIGHTS_F, lambda f: f.write_text(json.dumps(
            dict(v=self._v, elo=round(self._elo, 1),
                 fixed=[s.tag for s in self.fixed],
                 w={s.tag: round(self.weight(s), 4) for s in self.all_slots})),
            encoding="utf-8"), required=False)

    def pick(self, env, rng):
        """학습 프로세스에서 바로 고른다 (`VEC="dummy"`)."""
        pool = self.all_slots
        if not pool:
            return None
        w = np.array([self.weight(s) for s in pool], dtype=float)
        return self._bot(pool[rng.choice(len(w), p=w / w.sum())], env)

    # -- 러너 프로세스 -------------------------------------------------------

    def use_dir(self, run_dir: Path | None) -> None:
        """워커가 어느 실행을 따라갈지.  `my_network.make_vec` 의 클로저가 부른다."""
        self._dir = run_dir

    def follow(self, env, rng):
        """파일에서 풀을 읽어 상대를 고른다 (`VEC="subproc"`)."""
        if self._dir is None:
            return None
        f = self._dir / SLOTS_F
        try:
            m = f.stat().st_mtime
        except OSError:
            return None                 # 아직 첫 스냅샷 전이다
        if m != self._seen:
            try:
                self.restore(None, torch.load(f, weights_only=False, map_location="cpu"), env=env)
                self._seen = m
            except (OSError, EOFError, RuntimeError, KeyError):
                # 쓰는 중일 수 있다.  들고 있던 슬롯이 있으면 그대로 쓴다 --
                # 여기서 None 을 주면 그 판이 Circler 와 붙어 전적 표를 더럽힌다.
                if not self.slots:
                    return None
        pool = self.all_slots
        if not pool:
            return None
        w = self._weights()
        return self._bot(pool[rng.choice(len(w), p=w / w.sum())], env)

    def _weights(self) -> np.ndarray:
        """`pool_w.json` 의 최신 가중치.  없으면 슬롯이 들고 있는 전적으로."""
        try:
            got = json.loads((self._dir / WEIGHTS_F).read_text(encoding="utf-8"))["w"]
        except (OSError, ValueError, KeyError):
            got = {}
        return np.array([float(got.get(s.tag, self.weight(s))) for s in self.all_slots])

    # -- 저장 / 복원 ---------------------------------------------------------

    def state(self) -> dict:
        """디스크에 남길 풀 상태.  얼린 정책은 가중치만 꺼낸다."""
        return dict(v=self._v, n=self._n, next_at=self._next_at, elo=self._elo,
                    slots=[dict(tag=s.tag, recent=list(s.recent), elo=s.elo,
                                sd=s.policy.state_dict()) for s in self.slots],
                    # 고정 상대는 가중치가 없다 -- 이름과 레이팅·전적만 이어 간다
                    fixed=[dict(tag=s.tag, recent=list(s.recent), elo=s.elo)
                           for s in self.fixed])

    def restore(self, model, st: dict, env=None) -> None:
        """`state()` 가 남긴 것을 되살린다.

        정책 **구조**는 학습기의 것을 복제하거나(`model`), 학습기가 없는 워커에서는
        `my_network.blank_policy` 로 세운다.  얼린 망을 통째로 pickle 하지 않는
        이유는 모듈 이름이 박혀 파일을 옮기는 순간 못 읽기 때문이다 --
        `bc_net.zip` 이 정확히 그렇게 죽은 적이 있다.
        """
        import gymnasium as gym

        import my_network
        self._v = int(st.get("v", 0))
        self._n, self._next_at = st["n"], st["next_at"]
        self._elo = float(st.get("elo", ELO_START))
        blank = None
        if model is None:
            # 정책이 받는 폭은 관측 차원이 아니라 **쌓인** 폭이다 -- 학습자 쪽에서
            # `VecFrameStack` 이 그렇게 만든다 (`my_network.make_vec`).
            dim = my_network.policy_obs_dim(State(t_max=env.t_max).dim)
            blank = (gym.spaces.Box(-np.inf, np.inf, (dim,), dtype=np.float32),
                     env.action_space)
        # 고정 상대 구성도 학습 프로세스를 따라간다 (`my_pool.yaml` 로 판마다 바뀔 수 있다)
        if "fixed" in st:
            keep = {s.tag: s for s in self.fixed}
            self.fixed = []
            for row in st["fixed"]:
                tag = row["tag"]
                if tag not in BY_NAME:
                    continue
                s = keep.get(tag) or _Slot(tag, None)
                s.elo = float(row.get("elo", ELO_START))
                s.recent.clear()
                s.recent.extend(row.get("recent", []))
                self.fixed.append(s)
        self.slots = []
        self._used = set()
        for row in st["slots"]:
            frozen = (copy.deepcopy(model.policy) if model is not None
                      else my_network.blank_policy(*blank))
            try:
                frozen.load_state_dict(row["sd"])
            except RuntimeError as e:
                # LSTM 시절 `pool.pt` 가 여기로 오면 조용히 넘어가면 안 된다 --
                # 그 판은 Circler 와 붙고 전적 표만 더러워진다.
                raise RuntimeError(
                    f"상대풀 슬롯 {row['tag']} 이 지금 정책 구조와 맞지 않는다 "
                    f"(2026-09-17 LSTM 제거 이전의 pool.pt 인가?) -- {e}") from e
            frozen.set_training_mode(False)
            for p in frozen.parameters():
                p.requires_grad_(False)
            slot = _Slot(row["tag"], frozen, row.get("elo", ELO_START))
            self._used.add(row["tag"])
            slot.recent.extend(row["recent"])
            self.slots.append(slot)


POOL = Pool()


def foe(env, rng, fallback_rate: float):
    """`Task.sample` 이 부른다.

    풀이 정말 비었을 때만 `Circler` 로 간다.  `my_network.build` 가 학습을
    시작하기 전에 0 번 슬롯을 찍고 내보내므로, 정상 경로에서는 여기에 닿지 않는다 --
    전적 표에 `circler@N` 이 보이면 그 순간 풀이 비어 있었다는 뜻이다.
    """
    got = (POOL.pick(env, rng) if POOL.is_learner() else POOL.follow(env, rng))
    return got or Circler(fallback_rate)
