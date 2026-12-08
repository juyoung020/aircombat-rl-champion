"""HP 채널이 환경 health 와 **오차 없이** 일치하는지 검증한다.

    python test/test_damage_matches_env.py            # 관측 v1 (my_observation)
    python test/test_damage_matches_env.py --obs 2    # 관측 v2 (my_observation_v2)
    python test/test_damage_matches_env.py --obs 3    # 관측 v3 (my_observation_v3)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import gymnasium as gym
import aircombat_gym.wvr.envs
from aircombat_gym.core.aircraft import DECISION_HZ
from aircombat_gym.wvr.baselines import Ace

import my_observation
import my_observation_v2
import my_observation_v3

DT = 1.0 / DECISION_HZ


def run(episodes: int = 12, obs: int = 1) -> int:
    mod = {1: my_observation, 2: my_observation_v2, 3: my_observation_v3}[int(obs)]
    State = mod.State
    I_OWN, I_OPP = mod.NAMES.index("hp_own"), mod.NAMES.index("hp_opp")
    print(f"관측 v{obs} ({mod.__name__}, {mod.DIM} 채널)")
    env = gym.make("AirCombat/Circular-v0")
    rng = np.random.default_rng(0)
    worst_own = worst_opp = worst_f32 = 0.0
    rows = []

    for ep in range(episodes):
        raw, info = env.reset(seed=ep)
        st = State(DT)
        bot = Ace() if ep < episodes // 2 else None
        if bot:
            bot.reset()
        st(raw)
        v, n = None, 0
        while True:
            act = (env.unwrapped.encode_action(bot.act(info, raw)) if bot
                   else int(rng.integers(env.action_space.n)))
            st.note_action(act)
            raw, _, term, trunc, info = env.step(act)
            v = st(raw)
            n += 1


            worst_own = max(worst_own, abs((1.0 - st.dmg_to_own) - info["own_health"]))
            worst_opp = max(worst_opp, abs((1.0 - st.dmg_to_opp) - info["opp_health"]))
            worst_f32 = max(worst_f32, abs(float(v[I_OWN]) - info["own_health"]),
                            abs(float(v[I_OPP]) - info["opp_health"]))
            if term or trunc:
                break
        rows.append((ep, n, info.get("outcome", ""), info["opp_health"],
                     float(v[I_OPP]), info["own_health"], float(v[I_OWN])))

    print(f"{'ep':>3}{'스텝':>7}{'결과':>9}"
          f"{'환경 opp_h':>12}{'우리':>10}{'환경 own_h':>12}{'우리':>10}")
    for ep, n, outcome, eo, vo, es, vs in rows:
        print(f"{ep:>3}{n:>7}{outcome:>9}{eo:>12.6f}{vo:>10.6f}{es:>12.6f}{vs:>10.6f}")

    print()
    print(f"내부 누적(float64) 최대오차   hp_own {worst_own:.3e}   hp_opp {worst_opp:.3e}")
    print(f"관측 채널(float32) 최대오차   {worst_f32:.3e}   <- float32 반올림")


    ok = worst_own < 1e-12 and worst_opp < 1e-12
    print("환경 수식과 정확히 일치" if ok else "어긋남 -- 무기 모델을 확인할 것")


    moved = any(r[3] < 1.0 or r[5] < 1.0 for r in rows)
    print("HP 채널이 실제로 변함" if moved else "HP 가 상수 -- 무기 모델이 안 걸린다")
    return 0 if (ok and moved) else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--obs", type=int, default=1, choices=(1, 2, 3), help="관측 판")
    raise SystemExit(run(obs=ap.parse_args().obs))
