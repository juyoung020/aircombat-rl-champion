"""우리 정책을 **교수님 원본 환경**에서 N 판 돌려 승률을 잰다.

    python my_eval_upstream.py runs/g0probe/last.zip --env fair --games 300

`my_h2h.py` 와 다르다 -- 그쪽은 우리 학습 환경(`my_env_config.Task`, ABEAM 스폰,
200 초)에서 잰다.  이쪽은 `my_watch.py` 와 같이 **정답지의 gym id 를 그대로**
`gym.make` 한다 (`wvr/play.py` 와 같은 호출).  그래서 스폰·제한시간(120 초)·상대·
판정이 전부 원본이다.

🔴 **대회 성적이 아니다.**  대회 환경은 우리 학습 환경(ABEAM 스폰)이고 그건
`my_h2h.py` 가 잰다 (교수님이 스폰을 지금 학습 상태로 쓴다고 했다).  이 파일이 재는
것은 **교수님이 만든 다른 시나리오들** -- 스폰이 달라서, 여기 숫자는 처음 보는 시작
조건에 대한 **일반화**를 뜻한다.  한 번 이것을 대회 성적으로 착각해 "학습 환경
92 % 가 부풀려졌다" 고 잘못 적은 적이 있다 (2026-09-21, 되돌림).

행동은 `policy.Policy.act` -- 제출 경로 그대로(결정론).  원본 상대(`Ace` 등)는
스크립트라 원래 결정론이다.  그러니 판을 가르는 것은 시드뿐이다.
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor


def _one(args):
    weights, env_name, seed = args
    import gymnasium as gym

    from policy import Policy
    from aircombat_gym.wvr.play import ENV_BY_NAME

    env = gym.make(ENV_BY_NAME[env_name], action_mode="discrete")
    pol = Policy(weights=weights, device="cpu")
    obs, info = env.reset(seed=seed)
    while True:
        obs, _r, term, trunc, info = env.step(pol.act(obs))
        if term or trunc:
            break
    return str(info.get("outcome", "?")), float(info.get("t", 0.0))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("weights")
    ap.add_argument("--env", default="fair")
    ap.add_argument("--games", type=int, default=300)
    ap.add_argument("--seed0", type=int, default=70_000)
    ap.add_argument("--procs", type=int, default=14)
    a = ap.parse_args(argv)

    jobs = [(a.weights, a.env, a.seed0 + i) for i in range(a.games)]
    with ProcessPoolExecutor(a.procs) as ex:
        res = list(ex.map(_one, jobs))

    c = Counter(o for o, _ in res)
    n = len(res)
    print(f"환경 {a.env}  가중치 {a.weights}  {n} 판 (결정론)")
    for k in sorted(c):
        ts = [t for o, t in res if o == k]
        print(f"  {k:<10} {c[k]:4d}  {100*c[k]/n:5.1f} %   평균 {sum(ts)/len(ts):5.1f} s")
    win = c.get("kill", 0)
    lose = c.get("died", 0)
    if win + lose:
        print(f"  승부가 난 판에서 승률 {100*win/(win+lose):.1f} %  ({win} : {lose})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
