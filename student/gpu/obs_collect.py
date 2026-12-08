"""원본(CPU) 관측·보상의 진실값을 실제 판에서 모은다.

`student/gpu/obs.py` · `student/gpu/reward_t.py` 의 배치 구현을 대조할 기준
데이터만 만든다.  **원본은 읽기만 한다** -- `my_observation.State` 와
`my_reward.RewardFunction` 을 `wrappers.Shaped.step` 과 **똑같은 순서로** 부른다:

    reset:  prev = None ;  state.reset() ;  v0 = state(raw0)
    step k: state.note_action(a) ; raw, info = env.step(a)
            terms = fn.terms(info, prev) ; prev = info ; v = state(raw)

판 첫 스텝은 prev 가 None 이라 보상이 0 이다 (`my_reward` 머리말).

배열의 인덱스 k 는 "그 시점의 서버 9 값 / 49 채널 / info" 를 같이 가리킨다.
`terms[k]` 는 raw[k-1] -> raw[k] 로 넘어온 스텝의 보상이라 k=0 에서는 0 이고,
`action[k]` 는 raw[k] 를 본 뒤 누른 것이다 (판의 마지막 스텝은 -1).

    python gpu/obs_collect.py --out gpu/reference/obsrew.npz
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

from aircombat_gym.wvr import obs as O                      # noqa: E402
from my_env_config import ABEAM, TRAIN_T_MAX, make_task     # noqa: E402
from my_observation import State                            # noqa: E402
from my_reward import TERMS, RewardFunction                 # noqa: E402

#: 서버가 기체당 주는 9 개.  `gpu/obs.py` 의 S 축 2 순서와 같다.
NINE = ("x", "y", "h", "phi", "theta", "psi", "vx", "vy", "vz")

#: 보상이 읽는 info 필드 (스칼라).
INFO_F = ("range", "range_rate", "ata", "ata_signed", "ata_lead", "lead_signed",
          "aa", "track_time", "under_track", "own_health", "opp_health",
          "own_speed", "opp_speed", "t", "t_remaining", "own_alt", "alt_diff")
INFO_B = ("in_wez", "opp_in_wez")

from gpu.reward_t import OUTCOMES                         # noqa: E402  (엔진 코드 순서)
TERM_NAMES = tuple(sorted(TERMS))


def _pursuit(info) -> int:
    """리드 추격 휴리스틱.  격추·피격으로 끝나는 판을 만들려고 쓴다."""
    lead = float(info.get("lead_signed", 0.0))
    r = float(info.get("range", 1e4))
    i_h = 1 if abs(lead) < math.radians(10.0) else (2 if lead > 0 else 0)
    i_v = 2 if r > 2000.0 else (0 if r < 500.0 else 1)
    return i_h * 3 + i_v


def _episode(env, st, fn, rng, mode: str, max_steps: int, ep: int, out: dict):
    raw, info = env.reset(seed=ep)
    prev = dict(info)          # 추격 휴리스틱이 읽는 직전 info
    rprev = None               # 보상의 prev -- 판 첫 스텝은 없다 (`Shaped.reset`)
    st.reset()
    v = st(raw)
    terms: dict = {}
    reset_flag, done, k = True, False, 0
    while True:
        act = -1 if done else (int(rng.integers(0, env.action_space.n))
                               if mode == "random" else _pursuit(prev))
        d = O.unpack(raw)
        out["S"].append([[d[f"{w}_{n}"] for n in NINE] for w in ("own", "opp")])
        out["v49"].append(np.asarray(v, dtype=np.float32))
        out["terms"].append([terms.get(t, 0.0) for t in TERM_NAMES])
        out["info"].append([float(info.get(f, np.nan)) for f in INFO_F])
        out["flags"].append([bool(info.get(f, False)) for f in INFO_B])
        out["outcome"].append(OUTCOMES.index(info.get("outcome") or ""))
        out["ep"].append(ep)
        out["reset"].append(reset_flag)
        out["action"].append(act)
        if done:
            return k, info.get("outcome")
        st.note_action(act)
        raw, _, te, tr, info = env.step(act)
        terms = fn.terms(info, rprev)
        prev = dict(info)
        rprev = prev
        v = st(raw)
        k += 1
        reset_flag = False
        done = bool(te or tr) or k >= max_steps


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=str(HERE / "reference" / "obsrew.npz"))
    p.add_argument("--episodes", type=int, default=3)
    p.add_argument("--max-steps", type=int, default=4000)
    p.add_argument("--seed", type=int, default=7)
    a = p.parse_args()

    env = make_task(spawn=ABEAM, seed=a.seed, selfplay=True, t_max=TRAIN_T_MAX)
    st, fn = State(t_max=env.t_max), RewardFunction()
    out = {k: [] for k in ("S", "v49", "terms", "info", "flags", "outcome",
                           "ep", "reset", "action")}
    ep = 0
    for mode in ("pursuit", "random"):
        for _ in range(a.episodes):
            rng = np.random.default_rng(a.seed * 131 + ep)
            n, oc = _episode(env, st, fn, rng, mode, a.max_steps, ep, out)
            print(f"  ep {ep} [{mode}]: {n} steps  outcome={oc}", flush=True)
            ep += 1
    env.close()

    np.savez_compressed(
        a.out,
        S=np.asarray(out["S"], dtype=np.float64),
        v49=np.asarray(out["v49"], dtype=np.float32),
        terms=np.asarray(out["terms"], dtype=np.float64),
        info=np.asarray(out["info"], dtype=np.float64),
        flags=np.asarray(out["flags"], dtype=bool),
        outcome=np.asarray(out["outcome"], dtype=np.int64),
        ep=np.asarray(out["ep"], dtype=np.int64),
        reset=np.asarray(out["reset"], dtype=bool),
        action=np.asarray(out["action"], dtype=np.int64),
        term_names=np.asarray(TERM_NAMES),
        info_names=np.asarray(INFO_F),
        flag_names=np.asarray(INFO_B),
        weights=np.asarray([fn.w.get(t, 0.0) for t in TERM_NAMES]),
    )
    print(f"saved {a.out}  steps={len(out['S'])}  eps={ep}")


if __name__ == "__main__":
    main()
