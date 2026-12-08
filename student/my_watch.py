"""우리 정책을 **교수님 원본 환경**에 태워 **교수님 원본 뷰어**로 본다.

    python my_watch.py runs/g0probe/last.zip                 # FairFight (대 ace)
    python my_watch.py runs/g0probe/last.zip --env advantaged

🔴 **우리 학습 환경(`my_env_config.Task`)을 쓰지 않는다.**  환경은 정답지
`aircombat_gym/wvr/play.py` 와 **똑같이** 만든다:

    gym.make(ENV_BY_NAME[env], action_mode="discrete")

그래서 스폰·제한시간·상대·판정이 전부 교수님 원본 그대로다.  우리 학습 조건
(ABEAM 스폰 · 200 초)과 다르다 -- 원본은 **120 초**이고 스폰 배치도 다르다.

    circular     AirCombat/Circular-v0       상대 Circler
    evader       AirCombat/Evader-v0         상대 Evader
    fair         AirCombat/FairFight-v0      상대 Ace          <- 기본
    advantaged   AirCombat/AdvantagedFight-v0 상대 Ace (유리한 시작)

뷰어도 원본이다 -- `aircombat_gym/tools/auto_operation.fly`.  README 가 "TacView on
the left, the pygame panel on the right" 라고 한 그 오른쪽 패널이다.

우리 쪽은 `policy.Policy.act` 하나뿐 -- **제출 경로 그대로**(결정론).  제한시간을
넘기지 않는다 (`t_max=None`): 정책의 "남은 시간" 채널이 **환경의 120 초**를 읽어야
채점 조건과 같다.  학습의 200 초를 넣으면 그 채널이 조용히 틀린다
(`my_env_config.TRAIN_T_MAX` 주석).

조작:  SPACE 멈춤 · TAB 배속 · BACKSPACE 새 판 · ESC 종료
"""
from __future__ import annotations

import argparse
import sys


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("weights", help="가중치 zip (예: runs/g0probe/last.zip)")
    ap.add_argument("--env", default="comp",
                    help="comp(대회 환경 = 학습 환경, 기본) / circular / evader / fair / advantaged")
    ap.add_argument("--foe", default="ace", help="comp 일 때 상대 스크립트 봇")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--acmi", default=None, help="TacView 파일로도 남긴다")
    a = ap.parse_args(argv)

    import gymnasium as gym

    from policy import Policy

    from aircombat_gym.tools.auto_operation import fly
    from aircombat_gym.wvr.play import ENV_BY_NAME     # import 가 gym id 를 등록한다

    if a.env == "comp":
        # 🔴 **대회 환경 = 우리 학습 환경** (교수님이 스폰을 지금 학습 상태로 쓴다고
        # 했다).  `my_h2h.py` 가 절대 실력 92.3 % 를 잰 **그 판**과 똑같이 만든다:
        # ABEAM 스폰 · `TRAIN_T_MAX` · 상대는 스크립트 봇.  좌석은 우리가 red.
        from my_env_config import TRAIN_SPAWN, TRAIN_T_MAX, Task
        from aircombat_gym.wvr.baselines import BY_NAME
        if a.foe not in BY_NAME:
            print(f"상대 봇 이름이 아니다: {a.foe!r}  (있는 것: {sorted(BY_NAME)})")
            return 2
        foe = a.foe

        class Match(Task):
            swap_seats = False

            def _foe_for(self, rng, s):
                rng.uniform(*s.foe_turn_deg_s)     # my_h2h 와 같은 난수 소비 순서
                rng.random()
                bot = BY_NAME[foe]()
                bot.name = foe
                return bot

        pol = Policy(weights=a.weights, device="cpu", t_max=TRAIN_T_MAX)
        # 연속 정책 · 잘게 자른 행동 격자 정책은 [-1, 1] 두 값을 낸다 -- 교수님 continuous 모드로 받는다
        import my_network
        cont = my_network.is_continuous(pol.model) or my_network.is_quant(pol.model)
        task = Match(action_mode="continuous" if cont else "discrete", seed=a.seed, spawn=TRAIN_SPAWN,
                     selfplay=True, t_max=TRAIN_T_MAX)
        label = f"학습 환경 ({TRAIN_SPAWN.layout}, {TRAIN_T_MAX:g} s) vs {foe}"
    else:
        if a.env not in ENV_BY_NAME:
            print(f"환경 이름이 아니다: {a.env!r}  (있는 것: comp, {sorted(ENV_BY_NAME)})")
            return 2
        # 원본 gym 시나리오 -- 대회 환경이 아니다 (스폰이 다르다).  일반화 확인용.
        env = gym.make(ENV_BY_NAME[a.env], action_mode="discrete")   # play.py 와 같은 호출
        task = env.unwrapped
        label = f"{ENV_BY_NAME[a.env]} (원본 시나리오, 대회 아님)"
        pol = Policy(weights=a.weights, device="cpu")      # t_max 는 환경에서 읽는다
    print(f"환경 {label}  ({type(task).__name__})  t_max {task.t_max:g} s")

    sinks = []
    if a.acmi:
        from aircombat_gym.core.tacview import AcmiFile
        sinks.append(AcmiFile(a.acmi))

    kills, eps = fly(task, pol.act, title=f"ours vs {a.env}",
                     subtitle=label, seed=a.seed, sinks=tuple(sinks))
    print(f"판 {eps} · 격추 {kills}")
    for s in sinks:
        s.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
