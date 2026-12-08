"""정책이 관측을 보고 있는지 잰다.

    python my_probe.py                      # 최신 실행의 체크포인트
    python my_probe.py bc_net.zip           # 특정 가중치
    python my_probe.py A.zip B.zip ...      # 여러 개 비교

**승률로는 이 고장이 안 보인다.**  2026-09-16 에 145M 스텝을 돌린 정책이 좌선회 -30 도만
확률 0.89 로 내는 상수 정책이 되어 있었는데, 셀프플레이 승률은 20 % 대였고 손실 곡선도
멀쩡했다 (`explained_variance` 0.99).  상수 정책이면 결과가 스폰 조건만으로 정해져 가치망이
잘 맞는 것처럼 보이기 때문이다.  그래서 이 잣대를 따로 둔다.

재는 것은 **관측 반응성** -- 실제 교전 궤적에서 모은 입력 여러 개를 하나씩 넣어, 나오는
행동 확률이 입력에 따라 얼마나 달라지는지의 표준편차 합이다.  정책이 받는 입력은 관측
한 벌이 아니라 `my_network.FRAME_STACK` 벌을 쌓은 것이라(LSTM 을 걷어낸 2026-09-17 부터),
여기서 모으고 다시 넣는 것도 **쌓인 벡터**다.  은닉 상태가 없으므로 한 벡터를 넣으면
그 자체로 정책의 출력이 정해진다 -- 예전처럼 상태를 0 으로 초기화할 일이 없다.

    0.8 ~ 1.3   정상.  BC 가 0.88, 학습 초반 스냅샷들이 0.73 ~ 1.29 였다
    0.2 이하    무너지는 중
    0.05 이하   상수 정책.  관측을 전혀 안 본다

같이 찍는 엔트로피는 **최대치 대비**로 본다.  행동이 이산 9 개(heading 3 x speed 3)라
최대가 `ln 9` = 2.197 이고, 아래 출력의 분모는 그 값을 환경의 `action_space.n` 에서
그때그때 계산한 것이다 (행동 수가 바뀌면 분모도 따라 바뀐다).

    0.1 아래    한 행동으로 굳었다
    1.1 위      균등분포로 풀리는 중

🔴 **위 1.1 은 `my_network.ENT_TARGET` 이 0.70 이던 때의 경보선이다.**  2026-09-17 23:00
에 목표를 **1.40**(ln 9 의 64 %, 최빈행동 p ~ 0.64)으로 올렸으므로, 지금은 1.1~1.5 가
**제어기가 조준하고 있는 정상 구간**이고 그것만으로 붕괴가 아니다.  붕괴는 위 반응성
수치(0.2 이하)로 판정해라 -- 2026-09-16 의 상수 정책은 엔트로피가 0.55 로 정상 범위
안이었는데도 무너져 있었다.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

N_OBS = 400          # 잴 관측 수.  한 판(4,000 스텝)의 앞부분이면 충분하다
SEED = 1


def trajectory(weights, n: int = N_OBS, seed: int = SEED) -> np.ndarray:
    """그 정책이 실제로 지나가는 입력을 모은다 -- 가공한 벡터로는 의미가 없다.

    모으는 것은 `my_network.FrameStacker` 로 쌓은 벡터, 곧 **정책이 실제로 받는 것**이다.
    학습(`VecFrameStack`)·상대(`my_selfplay.Driver`)와 같은 규약이다.
    """
    import my_network
    import wrappers

    model = my_network.load(str(weights), "cpu")
    pol = model.policy
    pol.set_training_mode(False)
    # 관측 판은 체크포인트가 정한다 (v1 49 x 4, v2 325 + 특권 0 칸).
    v = my_network.version_of(model)
    stack = my_network.FrameStacker() if v == 1 else my_network.make_stacker(v)
    if v == 1:
        env = wrappers.make_env(seed=seed)
    else:
        from my_env_config import TRAIN_SPAWN, TRAIN_T_MAX, make_task
        from my_reward import RewardFunction
        base = make_task(spawn=TRAIN_SPAWN, seed=seed, selfplay=True, t_max=TRAIN_T_MAX)
        env = wrappers.Shaped(base, my_network.make_state(v, t_max=base.t_max),
                              RewardFunction())
    obs, _ = env.reset(seed=seed)
    rng = np.random.default_rng(0)
    out = []
    for _ in range(n):
        x = my_network.policy_input(stack.push(obs), v)
        with torch.no_grad():
            dist = pol.get_distribution(
                torch.as_tensor(x, dtype=torch.float32).reshape(1, -1))
        out.append(x.copy())
        p = dist.distribution.probs.numpy()[0]
        obs, _, term, trunc, _ = env.step(int(rng.choice(len(p), p=p)))
        if term or trunc:
            obs, _ = env.reset()
            stack.reset()              # 판이 바뀌면 이력을 버린다 (학습자와 같다)
    return np.array(out)


def probe(weights, obs) -> dict:
    """같은 입력 묶음에 대한 행동 확률의 분포."""
    import my_network

    pol = my_network.load(str(weights), "cpu").policy
    pol.set_training_mode(False)
    rows = []
    with torch.no_grad():
        for o in obs:
            dist = pol.get_distribution(
                torch.as_tensor(o, dtype=torch.float32).reshape(1, -1))
            rows.append(dist.distribution.probs.numpy()[0])
    p = np.array(rows)
    ent = -(p * np.log(p + 1e-12)).sum(1)
    return dict(sens=float(p.std(0).sum()), ent=float(ent.mean()),
                top=int(p.mean(0).argmax()), top_p=float(p.mean(0).max()))


def verdict(sens: float) -> str:
    return "상수 정책" if sens < 0.05 else "무너지는 중" if sens < 0.2 else "정상"


def main(argv=None) -> int:
    args = list(argv if argv is not None else sys.argv[1:])
    if not args:
        runs = HERE / "runs"
        latest = (runs / "latest.txt")
        name = latest.read_text(encoding="utf-8").strip() if latest.is_file() else None
        last = (runs / name / "last.zip") if name else None
        if last is None or not last.is_file():
            print("체크포인트를 못 찾았다.  가중치를 인자로 넘겨라.")
            return 1
        args = [str(last)]

    import my_network
    obs = trajectory(args[0])
    _v = my_network.version_of(my_network.load(args[0], "cpu"))
    _k = my_network.frame_stack(_v)
    obs_m = obs
    print(f"입력 {len(obs_m)}개 x {obs_m.shape[1]}차원 "
          f"(관측 v{_v} {my_network.obs_dim(_v)} x {_k} 프레임"
          f"{f' + 특권 {my_network.priv_dim(_v)}' if my_network.priv_dim(_v) else ''}), "
          f"채널별 표준편차 평균 {obs_m.std(0).mean():.3f}")
    import math

    import wrappers
    grid = wrappers.make_env(seed=SEED).unwrapped
    # 최대 엔트로피는 행동 수에서 나온다 -- 숫자를 적어 두면 행동 공간이 바뀔 때 갈라진다.
    h_max = math.log(int(grid.action_space.n))
    for w in args:
        r = probe(w, obs)
        dh, dv, _ = grid.decode(r["top"])
        print(f"  {Path(w).name:<22} 반응성 {r['sens']:.3f} ({verdict(r['sens'])})  "
              f"엔트로피 {r['ent']:.2f}/{h_max:.2f}  최빈행동 {r['top']} "
              f"({dh:+.0f}deg {dv:+.0f}kt) p={r['top_p']:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
