"""배치 교전 엔진 속도·메모리 측정.

    python student/gpu/combat_bench.py

비교 기준은 **현재 JSBSim 경로의 4,200 steps/s** 다 (러너 28 개, `my_env_config`
머리말의 실측 3,625~3,714 를 올림한 값).  단위는 **환경-스텝** = 배치 x 스텝이다.

두 가지로 잰다.  둘 다 상대 좌석에 ace 봇이 앉는다 (실제 학습 조건).
    ace      보통 호출 (eager)
    graph    같은 일을 CUDA 그래프 한 번의 재생으로 (cuda 전용)
`--models full turn_rate` 로 진짜 6-DOF 와 임시 동역학을 같이 잰다.
정책 신경망은 여기 없다.  롤아웃 전체 속도는 여기에 정책 순전파를 더한 것이다.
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

JSBSIM_BASELINE = 4200.0


def _sync(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()


def bench(n: int, device: str, mode: str, steps: int = 400,
          warmup: int = 60, dtype=torch.float32, model: str = "full") -> dict:
    eng = C.BatchEngine(n=n, device=device, dtype=dtype, seed=1, model=model)
    S = eng.reset()
    if mode == "graph":
        eng.enable_graph(mode="vs_ace")
        S = eng.reset()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    def one(S):
        if mode == "graph":
            a = torch.randint(0, C.ACTION_N, (n,), device=device)
            return eng.step_graph(a)
        if mode == "ace":
            a = torch.randint(0, C.ACTION_N, (n,), device=device)
            return eng.step_vs_ace(S, a)
        a = torch.randint(0, C.ACTION_N, (n, 2), device=device)
        return eng.step(S, a)

    for _ in range(warmup):
        S, _ = one(S)
    _sync(device)

    t0 = time.perf_counter()
    for _ in range(steps):
        S, _ = one(S)
    _sync(device)
    dt = time.perf_counter() - t0

    env_steps = n * steps
    res = dict(n=n, device=device, mode=mode, model=model, seconds=dt,
               steps_s=env_steps / dt,
               us_per_batch_step=1e6 * dt / steps,
               tensors_mb=eng.memory_mb(), episodes=int(eng.episodes))
    if device == "cuda":
        res["peak_mb"] = torch.cuda.max_memory_allocated() / 1e6
        res["reserved_mb"] = torch.cuda.max_memory_reserved() / 1e6
    else:
        res["peak_mb"] = float("nan")
        res["reserved_mb"] = float("nan")
    del eng, S
    if device == "cuda":
        torch.cuda.empty_cache()
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--sizes", type=int, nargs="+",
                    default=[1024, 4096, 16384])
    ap.add_argument("--models", nargs="+", default=["full"],
                    choices=("full", "turn_rate"))
    ap.add_argument("--devices", nargs="+", default=None)
    a = ap.parse_args()

    devices = a.devices or (
        ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
    print("=" * 84)
    print("배치 교전 엔진 -- 속도 (환경-스텝/초 = 배치 x 스텝)")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}   torch {torch.__version__}")
    print(f"기준: JSBSim 러너 28 개 = {JSBSIM_BASELINE:,.0f} steps/s")
    print("=" * 84)
    print(f"{'동역학':<10}{'device':<7}{'행동':<8}{'배치':>7}{'steps/s':>14}"
          f"{'JSBSim 대비':>12}{'스텝당 us':>12}{'텐서 MB':>10}{'GPU 최대 MB':>13}")

    rows = []
    for model in a.models:
        for device in devices:
            modes = ("ace",) + (("graph",) if device == "cuda" else ())
            for mode in modes:
                for n in a.sizes:
                    r = bench(n, device, mode, steps=a.steps, model=model)
                    rows.append(r)
                    peak = ("-" if r["peak_mb"] != r["peak_mb"]
                            else f"{r['peak_mb']:.1f}")
                    print(f"{model:<10}{device:<7}{mode:<8}{n:>7}"
                          f"{r['steps_s']:>14,.0f}"
                          f"{r['steps_s'] / JSBSIM_BASELINE:>11.1f}x"
                          f"{r['us_per_batch_step']:>12.1f}"
                          f"{r['tensors_mb']:>10.2f}{peak:>13}")

    best = max(rows, key=lambda r: r["steps_s"])
    print("=" * 84)
    print(f"최고 {best['steps_s']:,.0f} steps/s "
          f"({best['model']}, {best['device']}, {best['mode']}, 배치 {best['n']}) "
          f"-- JSBSim 경로의 {best['steps_s'] / JSBSIM_BASELINE:.0f} 배")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
