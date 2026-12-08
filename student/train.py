"""Training loop.

    build learner -> learn `--steps` in one go -> save

**val 도 채점도 없다.**  셀프플레이만 한다 (2026-09-16 결정).  원래는 25,000 스텝마다
학습 프로세스에서 Circular 30 판을 순서대로 돌려 최고 기록을 골랐는데, 그 과제는
BC 가중치만으로 30/30 이라 아무것도 재지 못했고 학습 시간의 절반쯤을 먹었다.
진행은 학습 창의 진행 줄(`my_network._PoolBridge._report`: 최근 판 승·무·패, Elo)과
대시보드로 본다.

Writes `results/s<seed><tag>/policy_net.zip` (마지막 가중치) and `result.json`.
재개용 체크포인트는 여기가 아니라 `runs/<실행>/last.zip` 이다.
Algorithm, network, hyperparameters: `<design>/policy.py`.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent

# The design folder goes on the path before its modules are imported, so
# `--design` has to be read here rather than in `main`.
DESIGN = "."           # 평평한 구조: policy.py/wrappers.py가 이 폴더에 바로 있다
for _i, _a in enumerate(sys.argv):
    if _a == "--design" and _i + 1 < len(sys.argv):
        DESIGN = sys.argv[_i + 1]
    elif _a.startswith("--design="):
        DESIGN = _a.split("=", 1)[1]

sys.path.insert(0, str(HERE / DESIGN))

from policy import Policy                                            # noqa: E402
from wrappers import make_env                                        # noqa: E402


def train(args) -> dict:
    device = "cuda" if (args.cuda and torch.cuda.is_available()) else "cpu"

    # --- output directory ----------------------------------------------------
    out = Path(args.out) / args.design / f"s{args.seed}{args.tag}"
    out.mkdir(parents=True, exist_ok=True)

    # --- learner -------------------------------------------------------------
    model = Policy.make_learner(make_env, args.seed, device)
    training_policy = Policy(model=model)      # same object as `model`

    print(f"=== seed {args.seed} / {training_policy} / {args.steps:,} steps / {device} ===",
          flush=True)

    # --- training ------------------------------------------------------------
    # 한 번에 부른다.  25,000 스텝씩 나눠 부르면 SB3 의 `time/iterations`·`time/fps`
    # 가 호출마다 처음부터 다시 센다.
    t0 = time.time()
    stopped = None
    try:
        model.learn(total_timesteps=args.steps, reset_num_timesteps=False,
                    progress_bar=False)
    except SystemExit as e:
        # `.stop` 이나 `--until` 시각으로 멈췄다(`my_network._PoolBridge`).  체크포인트는 이미
        # 남았고, 여기서 마지막 가중치도 남긴다 -- 밤새 돌린 결과를 `my_h2h.py` 에 바로 쓰게.
        if e.code not in (0, None):
            raise
        stopped = e
    model.save(out / "policy_net")

    # --- record --------------------------------------------------------------
    result = dict(seed=args.seed, policy=str(training_policy),
                  steps=int(model.num_timesteps), requested_steps=args.steps,
                  stopped_early=stopped is not None, device=device,
                  minutes=round((time.time() - t0) / 60, 1))
    (out / "result.json").write_text(json.dumps(result, indent=2))
    print(f"\ndone {int(model.num_timesteps):,} steps in {result['minutes']:.0f} min"
          f"  ->  {out / 'policy_net.zip'}", flush=True)
    if stopped is not None:
        raise stopped
    return result


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--design", default=DESIGN,
                    help="folder with policy.py and wrappers.py.  Read before "
                         "the imports above; listed here so --help shows it")
    ap.add_argument("--seed", type=int, default=0, help="random stream of the run")
    ap.add_argument("--steps", type=int, default=Policy.TOTAL_STEPS,
                    help="default: `Policy.TOTAL_STEPS`")
    ap.add_argument("--tag", default="", help="suffix for the result directory")
    ap.add_argument("--out", default=str(HERE / "results"))
    ap.add_argument("--cuda", action="store_true")
    train(ap.parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
