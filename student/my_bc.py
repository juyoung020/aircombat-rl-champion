"""행동 복제 -- Ace 의 시연을 정책 망에 옮긴다.

    python my_bc.py --episodes 60 --epochs 20

좌우 2000 ft 배치에서 Ace(제공된 BT)가 Circler 의 꼬리를 잡아 격추하는 판을
모아, 그 (관측 -> 행동) 사상을 정책 망에 지도학습으로 옮긴다.

시연자는 `info` 의 lead_signed / range / range_rate 를 보고 날지만, 복제되는
망은 그것을 못 본다.  망이 보는 것은 `my_observation.State` 가 내는 `DIM` 차원을
`my_network.FRAME_STACK` 벌 쌓은 것뿐이다.  그래서 이것은 "Ace 를 복사"가 아니라
"이 입력으로 Ace 를 흉내낼 수 있는가"의 측정이기도 하다 -- 학습 정확도가 그 답이다.

**쌓는 규약은 학습과 같아야 한다.**  `my_network.FrameStacker` 를 쓰고, 그것이
`VecFrameStack` 과 같은 규약(새 관측이 맨 뒤, 판 시작은 0 패딩)이다.

마지막에 `soften()` 이 행동 헤드의 **로짓 온도**를 맞춘다 -- BC 가 만드는 정책은
엔트로피가 0.02 nats 짜리라 거기서 출발한 RL 이 대안을 시도해 볼 기회 자체가 없다.
자세한 근거는 `soften` 의 문서에.
"""
from __future__ import annotations

import argparse
import math

import numpy as np
import torch
import torch.nn as nn

from aircombat_gym.wvr.baselines import Ace

import my_network
import wrappers
from my_env_config import ABEAM as DEMO_SPAWN
from my_env_config import Spawn, make_task
from my_observation import State


def _encoder(env):
    """봇의 (delta 기수, delta 속도) -> Discrete(9) 인덱스."""
    grid = [env.decode(a) for a in range(env.action_space.n)]

    def enc(turn: float, dv: float) -> int:
        return int(np.argmin([abs(g[0] - turn) + abs(g[1] - dv) for g in grid]))
    return enc


def demo(n: int, seed0: int = 0, spawn: Spawn = DEMO_SPAWN) -> list[tuple]:
    """`n` 판을 Ace 로 날린다.  판마다 (입력, 행동, 결과) 하나.

    `X` 는 이미 **쌓인** 폭(`DIM * FRAME_STACK`)이다 -- 학습이 정책에 넣는 것과
    같은 벡터여야 복제한 가중치를 그대로 워밍스타트로 쓸 수 있다.
    """
    env = make_task(spawn=spawn)
    enc, ace = _encoder(env), Ace()
    out = []
    for i in range(n):
        obs, info = env.reset(seed=seed0 + i)
        ace.reset()
        st = State(t_max=env.t_max)
        stack = my_network.FrameStacker()       # 판마다 새것 -- 첫 세 스텝은 0 패딩
        X, Y = [], []
        while True:
            X.append(stack.push(st(obs)).copy())
            turn, dv, _ = ace.act(info, obs)
            a = enc(turn, dv)
            Y.append(a)
            st.note_action(a)
            obs, _, term, trunc, info = env.step(a)
            if term or trunc:
                break
        out.append((np.asarray(X, dtype=np.float32),
                    np.asarray(Y, dtype=np.int64),
                    info.get("outcome")))
    return out


def clone(model, episodes: list[tuple], epochs: int = 20,
          batch: int | None = None, lr: float = 3e-4, seed: int = 0):
    """시연을 `model.policy` 의 행동 헤드에 옮긴다.

    이력이 입력 안에 들어 있으므로(프레임 스태킹) 스텝끼리 독립이다 -- 판 순서를
    지킬 이유가 없어 전부 섞어 미니배치로 돈다.  `batch` 기본은 학습과 같은
    `my_network.BATCH_SIZE`.  가치망은 건드리지 않는다 (BC 는 행동만 복제한다).
    """
    batch = my_network.BATCH_SIZE if batch is None else int(batch)
    p = model.policy
    torch.manual_seed(seed)
    trained = [q for m in (p.pi_features_extractor, p.mlp_extractor.policy_net,
                           p.action_net) for q in m.parameters()]
    opt = torch.optim.Adam(trained, lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    x = torch.as_tensor(np.concatenate([e[0] for e in episodes]))
    y = torch.as_tensor(np.concatenate([e[1] for e in episodes]))
    g = torch.Generator().manual_seed(seed)
    hist = []
    for ep in range(epochs):
        tot = hit = 0
        loss_sum = 0.0
        order = torch.randperm(len(x), generator=g)
        for s in range(0, len(x), batch):
            sel = order[s:s + batch]
            xb, yb = x[sel], y[sel]
            logits = p.action_net(p.mlp_extractor.forward_actor(p.pi_features_extractor(xb)))
            loss = loss_fn(logits, yb)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(trained, my_network.MAX_GRAD_NORM)
            opt.step()
            loss_sum += float(loss.detach()) * len(xb)
            hit += int((logits.argmax(1) == yb).sum())
            tot += len(xb)
        hist.append((ep, loss_sum / tot, hit / tot))
        print(f"  epoch {ep:3d}   loss {loss_sum/tot:7.4f}   정확도 {hit/tot:6.2%}")
    return hist


def soften(model, X: np.ndarray, target: float | None = None) -> tuple[float, float, float]:
    """행동 헤드의 **로짓 온도**를 맞춘다.  돌아온 값은 (배율 s, 전 엔트로피, 후 엔트로피).

    BC 가 만드는 정책은 실측 **0.02 nats** 다 (최대 ln9 = 2.197 의 1 %).  거의 매번
    같은 행동만 내므로, 거기서 출발한 PPO 는 대안을 뽑아 비교할 기회 자체가 없다 --
    RL 이 BC 를 재확인만 하다 끝난다.  그래서 `my_network.ENT_TARGET` 에 맞춰 둔다.

    ## 왜 온도인가 (다른 셋을 왜 안 골랐나)

    문제는 **틀린 행동을 배운 것이 아니라 너무 확신하는 것**이다.  고칠 곳은 로짓의
    크기 하나뿐이고, 온도는 정확히 그것만 건드린다.

        온도       `action_net` 의 weight·bias 를 s 배 하면 로짓이 s 배다.  이것은
                   저장되는 가중치에 그대로 들어가고, **argmax 도 행동 순위도 안 바뀐다.**
                   목표 엔트로피를 딱 맞출 수 있는 유일한 방법이기도 하다 (아래 이분법).
        라벨 스무딩  확신은 낮추지만 남는 확률을 8 개에 **균등하게** 흘린다 -- 물리적으로
                   말이 안 되는 반대 선회까지 같은 몫을 받는다.  온도는 학습된 로짓에
                   비례해 흘리므로 "그럴듯한 차선"부터 시도된다.  탐험의 질이 다르다.
        에폭 줄이기  확신과 **정확도를 같이** 떨어뜨리고, 결과 엔트로피를 조준할 수 없다.
                   BC 의 목적은 Ace 를 잘 흉내내는 것이므로 정확도를 깎을 이유가 없다.
        아무것도 안 함  제어기가 0.02 를 `ENT_TARGET` 까지 끌어올리는 동안이 전부
                   "BC 재확인" 이다.  계수가 바닥(`ENT_COEF_MIN` 0.001)에서 천장
                   (`ENT_COEF_MAX` 0.05)까지 가는 데 `ln(50) / (ENT_GAIN x 오차)` 업데이트가
                   들고, 지금 상수(`ENT_GAIN` 1.0, 목표 1.40, 오차 1.38)로는 3 업데이트다
                   -- `ENT_GAIN` 이 0.1 이던 때는 같은 계산이 28 업데이트였다.  계수가
                   천장에 닿은 뒤 **정책이 실제로 풀리는 데는 그보다 훨씬 오래 걸린다.**
                   온도로 미리 맞춰 두면 그 구간을 공짜로 없앨 수 있다.

    결정론 경로(`policy.Policy.act`, `my_h2h --deterministic`)는 argmax 라 **결과가
    한 판도 안 바뀐다.**  바뀌는 것은 확률적으로 뽑을 때뿐이고, 그게 노리는 것이다.

    엔트로피는 s 에 대해 단조감소(s->0 균등, s->무한대 원핫)라 로그 축 이분법으로 찾는다.
    """
    target = my_network.ENT_TARGET if target is None else float(target)
    p = model.policy
    with torch.no_grad():
        z = p.action_net(p.mlp_extractor.forward_actor(
            p.pi_features_extractor(torch.as_tensor(X, dtype=torch.float32))))

    def H(s: float) -> float:
        lp = torch.log_softmax(z * s, dim=-1)
        return float((-(lp.exp() * lp).sum(-1)).mean())

    before = H(1.0)
    lo, hi = 1e-4, 1e4                   # H(lo) ~ ln9,  H(hi) ~ 0
    if not (H(hi) <= target <= H(lo)):
        return 1.0, before, before       # 목표가 닿는 범위 밖 -- 손대지 않는다
    for _ in range(60):
        mid = math.sqrt(lo * hi)
        lo, hi = (mid, hi) if H(mid) > target else (lo, mid)
    s = math.sqrt(lo * hi)
    after = H(s)
    p.action_net.weight.data.mul_(s)
    p.action_net.bias.data.mul_(s)
    return s, before, after


def evaluate(model, n: int = 15, seed0: int = 10_000,
             spawn: Spawn = DEMO_SPAWN) -> list[str]:
    """복제된 정책을 직접 태워 결과를 센다.  `Policy.act` 와 같은 호출 경로."""
    env = make_task(spawn=spawn)
    out = []
    for i in range(n):
        obs, info = env.reset(seed=seed0 + i)
        st, stack = State(t_max=env.t_max), my_network.FrameStacker()
        while True:
            a, _ = model.predict(stack.push(st(obs)), deterministic=True)
            st.note_action(a)
            obs, _, term, trunc, info = env.step(int(a))
            if term or trunc:
                break
        out.append(info.get("outcome"))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=60)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="bc_net.zip")
    ap.add_argument("--entropy", type=float, default=None, metavar="NATS",
                    help="저장 전에 로짓 온도로 맞출 행동 엔트로피.  "
                         f"기본은 my_network.ENT_TARGET(={my_network.ENT_TARGET}).  "
                         "0 이나 음수면 온도를 건드리지 않는다")
    args = ap.parse_args()

    print(f"시연 수집 {args.episodes} 판 (Ace, 좌우 2000 ft)")
    eps = demo(args.episodes, seed0=args.seed)
    kills = [e for e in eps if e[2] == "kill"]
    steps = sum(len(e[0]) for e in kills)
    print(f"  격추 {len(kills)}/{len(eps)} 판, 학습에 쓸 {steps:,} 쌍\n")

    # BC 는 무작위 초기화에서 출발한다.  init=False 가 없으면 지난 BC 가중치를
    # 물고 시작해, 다시 돌려도 이전 결과가 섞인다.
    model = my_network.build(wrappers.make_env, seed=args.seed, device="cpu",
                             log=False, init=False)
    clone(model, kills, epochs=args.epochs, seed=args.seed)

    # 로짓 온도 -- 학습이 이어받을 정책의 엔트로피를 제어기의 목표에 맞춰 둔다.
    # **저장 전에** 해야 `bc_net.zip` 이 워밍스타트로도 앵커 참조로도 같은 것이 된다.
    if args.entropy is None or args.entropy > 0:
        s, h0, h1 = soften(model, np.concatenate([e[0] for e in kills]),
                           target=args.entropy)
        print(f"\n로짓 온도 -- 엔트로피 {h0:.3f} -> {h1:.3f} nats "
              f"(action_net x {s:.4f}, T = {1 / s:.2f}), 최대 {math.log(9):.3f}")
        print("  argmax 는 그대로다 -- 결정론 평가 결과는 한 판도 안 바뀐다")

    model.save(args.out)
    print(f"\n저장 {args.out}")

    from collections import Counter
    print()
    print("복제된 정책 평가 (학습에 안 쓴 시드):")
    r = evaluate(model)
    print(f"  {dict(Counter(r))}   격추율 {r.count('kill')}/{len(r)}")
    print("  대조: Ace 는 같은 스폰에서 15/15")


if __name__ == "__main__":
    main()
