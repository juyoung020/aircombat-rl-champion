"""ace 대 ace -- GPU 진짜 물리 vs JSBSim.

    python student/gpu/combat_h2h.py [--games 4096] [--device cuda]

동역학이 맞는지 보는 **행동 수준의** 대조다.  `combat_verify.py` 는 교전 규칙을
수식으로 맞추고, `rbdyn_validate.py`/`flcs_verify.py` 는 한 궤적을 맞춘다.  여기서는
같은 봇 둘을 수천 판 붙여 **결과 분포**를 본다 -- 물리가 조금만 달라도 선회 싸움의
승패가 갈려 분포가 움직이므로, 통과하면 꽤 강한 증거가 된다.

기준선은 `student/my_h2h.py ace ace` (JSBSim, **16,384 판**):

    전체     A 승 39.3 %  A 패 39.3 %  동시 7.6 %  시간초과 13.8 %
    빠른쪽   A 승 75.5 %  A 패  4.0 %
    느린쪽   A 승  4.0 %  A 패 75.5 %

(300 판짜리 옛 기준선 "시간초과 15.3 %" 를 쓰지 마라 -- 아래 `JSBSIM` 주석 참조.)

`my_h2h` 는 같은 시드를 좌석만 바꿔 두 번 두므로 좌석이 정확히 반반이다.  그래서
비교할 때는 `--swap-p 0.5` 로 맞춘다.  학습 스폰은 0.7 이라(불리한 좌석에 시간을
더 주려고) 그 숫자도 같이 낸다.

**ABEAM 은 좌석이 대칭이 아니다.**  한쪽은 U(300,600) kt, 다른 쪽은 325 kt 고정이라
빠른 쪽이 압도한다.  전체 승/패가 같은 것은 좌석이 반반이기 때문이지 무승부가
많아서가 아니다.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import combat as C  # noqa: E402

#: JSBSim 기준선.  `my_h2h.py ace ace`, **16,384 판** 실측 (32 프로세스, 2 분).
#:
#: 🔴 **300 판짜리 기준선을 쓰지 마라.**  전에 여기 `timeout 15.3` 이 박혀 있었는데
#: `--games 150`(= 300 판) 값이었고, 300 판이면 1σ 가 ±2.1 %p 다.  참값은 13.8 % 이고
#: **그 1.5 %p 차이가 실제로 사람을 헛다리 짚게 했다** -- "GPU 가 3.2 %p 어긋난다" 고
#: 믿고 FLCS 잔차를 범인으로 지목했는데, 그 잔차를 고쳐도 시간초과는 11.9 -> 11.8 %
#: 로 안 움직였다.  진짜 격차는 **2.0 %p** 다 (13.8 vs 11.8).
#:
#: 판수를 키운 것은 정밀도 때문이다.  16,384 판이면 차이의 SE 가 0.31 %p 라 2.0 %p 가
#: 6σ 로 실재한다고 말할 수 있다.  300 판으로는 애초에 "1 %p 이내" 를 **측정할 수 없다.**
#: 빠른좌석 승률도 같은 함정이었다 -- +4.0 %p 인 줄 알았던 것이 실제로는 +1.2 %p 다.
#:
#: 재려면 판수를 같이 적어라.  판수 없는 비율은 비교할 수 없는 숫자다.
JSBSIM = {"kill": 39.3, "died": 39.3, "mutual": 7.6, "timeout": 13.8}
JSBSIM_FAST = {"kill": 75.5, "died": 4.0, "mutual": 7.6, "timeout": 13.8}


def play(n: int, device: str, model: str, swap_p: float, seed: int,
         t_max: float = 200.0, graph: bool | None = None) -> dict:
    """ace 대 ace 를 n 판.  한 판도 남기지 않고 전부 끝날 때까지 돌린다.

    auto-reset 을 끄고 돌린다 -- 켜 두면 일찍 끝난 판이 새 판으로 바뀌어
    "n 판의 분포" 가 아니라 "구간 안에 끝난 판의 분포" 가 된다 (짧은 판이
    과대 표집된다).

    cuda 면 CUDA 그래프를 쓴다.  그래프의 `vs_ace` 모드는 좌석 1 만 봇이 몰므로
    좌석 0 의 ace 델타는 바깥에서 만들어 넣는다 -- 그래도 6-DOF 여섯 서브스텝이
    통째로 한 번의 재생이라 eager 보다 훨씬 빠르다.
    """
    eng = C.BatchEngine(n=n, device=device, model=model, seed=seed,
                        swap_p=swap_p, t_max=t_max, auto_reset=False)
    S = eng.reset(seed=seed)
    graph = (device == "cuda") if graph is None else graph
    if graph:
        eng.enable_graph(mode="vs_ace")
        S = eng.reset(seed=seed)
    # 좌석 0 이 빠른 쪽(U(300,600) kt)인 판.  느린 쪽은 정확히 325 kt 고정이다.
    v0 = torch.linalg.vector_norm(S[:, 0, 6:9], dim=-1) / C.KT_TO_MS
    fast0 = (v0 - 325.0).abs() > 1e-3

    outcome = torch.zeros(n, dtype=torch.int64, device=eng.device)
    live = torch.ones(n, dtype=torch.bool, device=eng.device)
    steps = int(t_max * C.DECISION_HZ) + 2
    t0 = time.perf_counter()
    for _ in range(steps):
        if graph:
            S, info = eng.step_graph(C.ace_deltas(S)[:, 0])
        else:
            S, info = eng.step(S, C.ace_deltas(S))
        just = live & info["done"]
        outcome = torch.where(just, info["outcome"], outcome)
        live = live & ~info["done"]
        if not bool(live.any()):
            break
    dt = time.perf_counter() - t0

    def tally(mask):
        k = int(mask.sum())
        out = {}
        for c, name in enumerate(C.OUTCOME_NAMES):
            if c == 0:
                continue
            out[name] = 100.0 * float((outcome[mask] == c).sum()) / max(k, 1)
        out["n"] = k
        return out

    all_ = torch.ones_like(live)
    return dict(total=tally(all_), fast=tally(fast0), slow=tally(~fast0),
                seconds=dt, unfinished=int(live.sum()))


def line(label: str, d: dict, ref: dict | None = None) -> str:
    s = (f"  {label:<14}{d['n']:>6}판   승 {d['kill']:>5.1f} %  패 {d['died']:>5.1f} %"
         f"  동시 {d['mutual']:>4.1f} %  시간초과 {d['timeout']:>5.1f} %")
    if ref:
        s += (f"\n  {'  vs JSBSim':<14}{'':>6}     "
              f"{d['kill'] - ref['kill']:>+6.1f}    {d['died'] - ref['died']:>+6.1f}"
              f"      {d['mutual'] - ref['mutual']:>+5.1f}       "
              f"{d['timeout'] - ref['timeout']:>+6.1f}")
    return s


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=4096)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--model", default="full", choices=("full", "turn_rate"))
    ap.add_argument("--seed", type=int, default=50_000)
    a = ap.parse_args()

    print("=" * 80)
    print(f"ace 대 ace  ({a.model}, {a.device}, {a.games:,} 판, ABEAM, t_max 200 s)")
    print("=" * 80)
    print("JSBSim 기준선 (my_h2h.py ace ace, 16,384 판 -- 300 판짜리가 아니다)")
    print(line("  전체", dict(JSBSIM, n=16384)))
    print(line("  빠른 좌석", dict(JSBSIM_FAST, n=8192)))

    for swap_p, note in ((0.5, "my_h2h 와 같은 좌석 반반"),
                         (0.7, "학습 스폰 (SWAP_P=0.7)")):
        r = play(a.games, a.device, a.model, swap_p, a.seed)
        print(f"\nGPU  swap_p={swap_p}  ({note})   {r['seconds']:.1f} s"
              + (f"  [미종료 {r['unfinished']}]" if r["unfinished"] else ""))
        print(line("  전체", r["total"], JSBSIM if swap_p == 0.5 else None))
        print(line("  빠른 좌석", r["fast"], JSBSIM_FAST))
        print(line("  느린 좌석", r["slow"]))
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
