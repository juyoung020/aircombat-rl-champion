"""두 정책 맞대결 -- 설정을 바꾼 실행끼리 비교한다.

    python my_h2h.py A.zip B.zip [--games 100] [--procs 16] [--deterministic]

**대회 환경**(`my_env_config.Task` -- ABEAM 스폰)에서 잰다.  교수님이 스폰을 지금
학습 상태로 쓴다고 했으므로 `ace` 를 상대로 두면 이게 절대 실력이다.
`aircombat_gym` 의 gym id(`AirCombat/FairFight-v0` 등)는 스폰이 다른 **별개
시나리오**라 대회 성적이 아니다 -- 그쪽은 `my_eval_upstream.py` 가 잰다.

셀프플레이 Elo 는 실행 안에서 자기 복사본끼리 매긴 상대 점수라 **실행끼리 비교할 수
없다.**  그래서 최종 가중치 둘을 직접 붙인다.  채점이 아니라 학습과 같은 조건이다:

    배치       `ABEAM` (학습 스폰), 제한시간 `TRAIN_T_MAX`
    판정       셀프플레이 결투 판정 (동시 격추 = mutual)
    행동       양쪽 다 `my_selfplay.Driver` -- 학습 때 상대가 두는 방식 그대로 확률적으로

`--deterministic` 이면 **양쪽 다** argmax 로 둔다.  의 "학습은 stochastic,
평가·배치는 deterministic" 과 같은 조건이고, 실제 제출(`policy.Policy.act`)이 결정론이라
배치 성능을 보려면 이쪽을 봐야 한다.  기본은 확률적 -- 학습 중 승률과 같은 잣대다.
한쪽만 결정론으로 두면 잣대가 아니라 함정이다(그래서 옵션이 한 개다).  스크립트 봇
(`ace` 등)은 원래 결정론이라 이 옵션과 무관하다.

ABEAM 은 좌석이 대칭이 아니다 (내 속도 300~600 kt, 상대 325 kt).  그래서 같은 시드를
A 가 red 로 한 번, B 가 red 로 한 번 둔다 -- `--games 100` 이면 200 판.
결과는 A 기준으로 센다.
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

_FLIP = {"kill": "died", "died": "kill", "mutual": "mutual", "timeout": "timeout"}


#: 작업 프로세스 안의 정책 캐시 (스펙 -> 읽은 것)
_SIDE_CACHE: dict = {}


def _play(job):
    """job = (시드, A, B, A 가 빨강, 결정론[, 기록]).  기록이면 빨강 원시 관측 39 칸을 스텝마다 모아 넷째로 돌려준다
    (`my_buckets.py` -- 패 · 무 판 유형 분류)."""
    seed, a_path, b_path, a_red, det = job[:5]
    trace = len(job) > 5 and bool(job[5])
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(seed * 2 + int(a_red))
    import my_network
    import my_selfplay
    from my_env_config import TRAIN_SPAWN, TRAIN_T_MAX, Task

    import my_weird_bots  # noqa: F401  -- 이상한 전략 봇 이름을 BY_NAME 에 더한다
    from aircombat_gym.wvr.baselines import BY_NAME

    def side(path):
        """같은 작업 프로세스에서는 한 번만 읽는다 (판마다 다시 읽으면 메모리가 쌓여 MemoryError -- 2026-11-17)."""
        if path not in _SIDE_CACHE:
            _SIDE_CACHE[path] = _side(path)
        return _SIDE_CACHE[path]

    def _side(path):
        """가중치 zip 이거나 스크립트 봇 이름(`ace` 등).  봇이면 정책 대신 이름을 돌려준다.
        `team:<폴더>` 는 교수님 형식 (`tools.policies.load`) -> ("team", act, decode, 행동 모드),
        `hyb:<체력 차>,<거리 m>,<zip>` 은 정책 + "앞서면 도망" 규칙 -> ("hyb", 정책, 체력 차, 거리)."""
        if path in BY_NAME:
            return path
        if path.startswith("team:"):
            return _team(path[5:])
        if path.startswith("hyb:"):
            lead, rng_m, z = path[4:].split(",", 2)
            pol = my_network.load(z, "cpu").policy
            pol.set_training_mode(False)
            return ("hyb", pol, float(lead), float(rng_m))
        pol = my_network.load(path, "cpu").policy
        pol.set_training_mode(False)
        return pol

    def driver(slot_name, spec, env):
        if isinstance(spec, tuple) and spec[0] == "hyb":
            d = my_selfplay.Driver(my_selfplay._Slot(slot_name, spec[1]), env, deterministic=det)
            d.override = _flee_rule(env, spec[2], spec[3])
            return d
        return my_selfplay.Driver(my_selfplay._Slot(slot_name, spec), env, deterministic=det)

    # 교수님 정책 (`team:`) 이나 스크립트 봇은 **언제나 blue** 에 앉힌다 -- 교수님 `match.py` 와 같다.
    # discrete env 의 red 자리에 앉으면 `encode_action` 이 행동을 9 칸 격자로 깎아 연속 행동 정책
    # (연습2) 이 약해진다 (2026-11-18 재현 검사에서 찾음).  그 대신 출발 위치를 맞바꾼다.
    ext = lambda p: p in BY_NAME or p.startswith("team:")          # noqa: E731
    # 봇은 늘 파랑 (교수님 `match.py` 규칙) -- 11-30: A 가 제출 폴더 (`team:`) 여도 봇이 빨강에 앉지 않게 (빨강 이산 환경이 봇의 연속 행동을 9 칸으로 깎았다)
    bot = lambda p: p in BY_NAME                                      # noqa: E731
    starts_swapped = (not a_red) and ((ext(b_path) and not ext(a_path)) or (bot(b_path) and not bot(a_path)))
    if starts_swapped:
        red_path, blue_path = a_path, b_path
    else:
        red_path, blue_path = (a_path, b_path) if a_red else (b_path, a_path)
    red_pol, blue_pol = side(red_path), side(blue_path)

    class Match(Task):
        swap_seats = False                       # 좌석은 여기서 직접 바꾼다

        def _arena(self, rng, s):
            ic, foe = super()._arena(rng, s)
            if starts_swapped:                   # `arena.ArenaEnv` 의 swapped 와 같다
                sw = lambda pair: (pair[1], pair[0])                # noqa: E731
                ic = type(ic)(ic.name, sw(ic.xy), sw(ic.psi_deg), sw(ic.v_kt), sw(ic.alt_ft))
                self.swapped = True
            return ic, foe

        def _foe_for(self, rng, s):
            rng.uniform(*s.foe_turn_deg_s)       # 원래와 같은 난수 소비 순서
            rng.random()
            if isinstance(blue_pol, str):
                bot = BY_NAME[blue_pol]()
                bot.name = blue_pol
                return bot
            if isinstance(blue_pol, tuple) and blue_pol[0] == "team":
                return _TeamPilot(blue_pol[1], blue_pol[2])
            return driver("blue", blue_pol, self)

    # 빨강이 연속 행동 정책이면 연속 환경 (교수님 match.py 처럼 좌석마다 자기 모드).  교수님 정책 · 봇은
    # `encode_action` 이 연속 환경에서도 같은 델타를 낸다 (격자 값 / 끝값 = -1 · 0 · 1).
    red_cont = (not isinstance(red_pol, (str, tuple))) and (my_network.is_continuous(red_pol)
                                                            or my_network.is_quant(red_pol))
    # 교수님 형식 폴더도 자기 모드로 (11-30: 연속 모드 제출 폴더가 빨강에 앉으면 이산 환경이 떠서 `encode_action` 이
    # 27 칸 행동을 9 칸 격자로 깎았다 -- 빨강 자리 승 25 % 대 파랑 96.9 %)
    if isinstance(red_pol, tuple) and red_pol[0] == "team" and red_pol[3] == "continuous":
        red_cont = True
    env = Match(action_mode="continuous" if red_cont else "discrete", seed=seed, spawn=TRAIN_SPAWN,
                selfplay=True, t_max=TRAIN_T_MAX)
    red_team = isinstance(red_pol, tuple) and red_pol[0] == "team"
    red = (BY_NAME[red_pol]() if isinstance(red_pol, str)
           else _TeamPilot(red_pol[1], red_pol[2]) if red_team
           else driver("red", red_pol, env))
    obs, info = env.reset(seed=seed)
    red.reset()
    tr = []
    while True:
        if trace:
            tr.append(np.asarray(obs, dtype=np.float32).copy())
        if isinstance(red_pol, str) or red_team:
            a = env.encode_action(red.act(env._last["red"], obs))
        else:
            red.act(None, obs)
            a = red.last[0]
        obs, _, term, trunc, info = env.step(a)
        if term or trunc:
            break
    out = info["outcome"]
    res = (out if (a_red or starts_swapped) else _FLIP[out]), float(info["t"]), a_red
    if trace:
        tr.append(np.asarray(obs, dtype=np.float32).copy())
        return res + (np.stack(tr), bool(a_red or starts_swapped))
    return res


def _team(folder: str):
    """교수님 형식 정책 폴더 (policy.py + wrappers.py + policy_net.*) -> ("team", act, decode, 행동 모드).
    `templates/project_wvr/arena.load_team` · `decoder` 와 같은 길."""
    sys.path.insert(0, str(HERE.parent))
    from tools import policies
    from aircombat_gym.wvr import actions as A
    p = Path(folder)
    act, _note, mode = policies.load(p, policies.default_weights(p))
    if mode == "discrete":
        def decode(a):
            h, s = divmod(int(a), len(A.DELTA_SPEED_KT))
            return A.DELTA_HEADING_DEG[h], A.DELTA_SPEED_KT[s], 0.0
    else:
        def decode(a):
            import numpy as np
            a = np.clip(np.asarray(a, dtype=np.float32).ravel(), -1.0, 1.0)
            return (float(a[0]) * A.DELTA_HEADING_DEG[-1], float(a[1]) * A.DELTA_SPEED_KT[-1], 0.0)
    return ("team", act, decode, mode)


class _TeamPilot:
    """교수님 형식 정책을 한 좌석에 (`arena._PolicyPilot` 과 같다)."""

    name = "team"

    def __init__(self, act, decode):
        self._act, self._decode = act, decode

    def reset(self):
        pass

    def act(self, info=None, obs=None):
        return self._decode(self._act(obs))


def _flee_rule(env, lead: float, range_m: float):
    """하이브리드 상위 규칙: 체력이 `lead` 이상 앞서고 거리가 `range_m` 이상이면 상대 반대쪽으로 최고 속도.
    그 밖에는 정책 행동 그대로.  (도망 벌점이 없고 시간초과는 남은 체력으로 가른다 -- 교수님 규칙)"""
    import math
    from aircombat_gym.wvr import obs as O

    def rule(obs, a):
        d = O.unpack(obs)
        if d["own_health"] - d["opp_health"] < lead:
            return a
        dx, dy = d["own_x"] - d["opp_x"], d["own_y"] - d["opp_y"]
        if math.hypot(dx, dy) < range_m:
            return a
        err = (math.degrees(math.atan2(dx, dy) - d["own_psi"]) + 180.0) % 360.0 - 180.0
        dh = 30.0 if err > 15.0 else -30.0 if err < -15.0 else 0.0
        return env.encode_action((dh, 20.0, 0.0))
    return rule


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("a", help="가중치 zip 또는 스크립트 봇 이름 (ace / lead / pursuit / circler / evader)")
    ap.add_argument("b", help="같음")
    ap.add_argument("--games", type=int, default=100, help="시드 수.  판 수는 두 배")
    ap.add_argument("--seed0", type=int, default=50_000)
    ap.add_argument("--procs", type=int, default=16)
    ap.add_argument("--deterministic", action="store_true",
                    help="양쪽 다 argmax 로 둔다 (평가·배치 조건).  기본은 확률적 샘플링")
    args = ap.parse_args(argv)

    jobs = [(args.seed0 + i, args.a, args.b, a_red, args.deterministic)
            for i in range(args.games) for a_red in (True, False)]
    with mp.get_context("spawn").Pool(args.procs) as pool:
        rows = pool.map(_play, jobs, chunksize=1)

    def line(sel, label):
        c = Counter(o for o, _, _ in sel)
        n = len(sel)
        return (f"  {label:10s} {n:4d}판   A 승 {c['kill']/n:5.1%}  A 패 {c['died']/n:5.1%}  "
                f"동시 {c['mutual']/n:5.1%}  시간초과 {c['timeout']/n:5.1%}")

    print(f"A = {args.a}\nB = {args.b}"
          f"\n행동 = {'결정론(argmax, 양쪽)' if args.deterministic else '확률적 샘플링(양쪽)'}")
    print(line(rows, "전체"))
    print(line([r for r in rows if r[2]], "A 가 red"))
    print(line([r for r in rows if not r[2]], "A 가 blue"))
    c = Counter(o for o, _, _ in rows)
    decided = c["kill"] + c["died"]
    if decided:
        print(f"  승부가 난 판에서 A 승률 {c['kill']/decided:.1%}  ({c['kill']} : {c['died']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
