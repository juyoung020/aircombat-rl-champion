"""쫓김 판 들여다보기 (12-03 사용자 "쫓김일 때 벗어나는 방법을 찾아야") -- 교수님 공식 match.py 와 **똑같이** 대진 (다섯 판) 을
통째로 날리고 (같은 환경 · 같은 정책 객체를 이어 쓰고, 도주 횟수도 대진 안에서 이어 센다), 그중 '추격' 을 맞바꾼 판
(우리 = red 가 앞 기체 = 쫓기는 쪽) 만 스텝마다 두 기체 위치 · 기수 · 속도 · 체력 · 거리 · 각도 · 서로의 사거리 안 여부와
우리 행동을 남긴다.  판 결과는 match.py 의 집계 (Tally, 도주 판정 포함) 그대로.

    python probe.py <우리 팀 폴더> <상대 팀 폴더> <출력 npz> [seed0 2000000] [대진 수 8]

실행 위치: templates/project_wvr.  씨앗 · 순서는 match.py --seed0 --n 과 같다 (같은 판이 나온다).
"""
import sys
from pathlib import Path

import numpy as np

WVR = Path("C:/aircombat-rl-private/templates/project_wvr")
sys.path = [p for p in sys.path if "student" not in p.replace("\\", "/").split("/")]
sys.path.insert(0, str(WVR))
sys.path.insert(1, "C:/aircombat-rl-private")

import arena          # noqa: E402
import match          # noqa: E402
from aircombat_gym.wvr import obs as O   # noqa: E402

KEEP = ("range", "range_rate", "ata", "aa", "in_wez", "opp_in_wez", "damage_rate", "own_health", "opp_health")
COLS = ["own_x", "own_y", "own_psi", "opp_x", "opp_y", "opp_psi", "own_v", "opp_v", *KEEP, "a_hdg", "a_spd"]


def main():
    me, foe, out = sys.argv[1:4]
    seed0 = int(sys.argv[4]) if len(sys.argv) > 4 else 2_000_000
    n = int(sys.argv[5]) if len(sys.argv) > 5 else 8
    cfg = arena.load_config()    # match.py 와 같이 -- 출발마다 흔들기 (randomize) 를 합친다
    red = arena.load_team(Path(me))
    blue = arena.load_team(Path(foe))
    tally = match.Tally({"red": red.name, "blue": blue.name}, cfg["flee"]["forgiven"])   # match.py main 과 같다
    env = match.arena_env(cfg, red, blue)
    games = []
    for p in match.match_plan(cfg, seed0, tally, n):
        obs, info = env.reset(seed=p.seed, options={"swapped": p.swapped, "start": p.start, "fled_before": p.fled_before})
        keep = p.scenario == "chase" and p.swapped
        rows = []
        while True:
            a = red.act(obs)
            if keep:
                d = O.unpack(obs)
                rows.append([d["own_x"], d["own_y"], d["own_psi"], d["opp_x"], d["opp_y"], d["opp_psi"],
                             float(np.hypot(d["own_vx"], d["own_vy"])), float(np.hypot(d["opp_vx"], d["opp_vy"])),
                             *[float(info.get(k, np.nan)) for k in KEEP], *np.asarray(a, dtype=np.float64).ravel()[:2]])
            obs, _, term, trunc, info = env.step(a)
            if term or trunc:
                tally.add(p, info)
                break
        if keep:
            res = tally.matches[-1][-1]          # 도주 규칙까지 적용한 집계 결과 (kill 승 · died 패 · mutual / timeout 무)
            games.append(dict(seed=p.seed, outcome=str(res), won=info.get("won"), t=float(info.get("t", np.nan)),
                              rows=np.array(rows, dtype=np.float64)))
            print(f"  씨앗 {p.seed}: 집계 {res} (환경 {info.get('outcome')}, won={info.get('won')}, t={games[-1]['t']:.1f})", flush=True)
    np.savez(out, cols=np.array(COLS), seeds=np.array([g["seed"] for g in games]), outcome=np.array([g["outcome"] for g in games]),
             won=np.array([str(g["won"]) for g in games]), t=np.array([g["t"] for g in games]),
             **{f"g{k}": g["rows"] for k, g in enumerate(games)})


if __name__ == "__main__":
    main()
