"""`rbdyn.py` 한 스텝(120 Hz) 속도·메모리.  CPU / CUDA, 배치 1024 / 4096.

기준선: JSBSim 경로는 4,200 physics-steps/s (20 Hz 결정 = 210 결정/s).
목표는 그 10 배다.
"""
from __future__ import annotations

import sys
import time

import torch

sys.path.insert(0, r"C:\aircombat-rl-private\student\gpu")

from rbdyn import MassProps, RigidBody6DOF, Wrench  # noqa: E402

DT = 1.0 / 120.0
#: 측정된 JSBSim 경로 처리량 [physics steps / s] -- 비교 기준
JSBSIM_STEPS_PER_S = 4200.0


def bench(device: str, batch: int, integrator: str, dtype=torch.float32,
          n_ac: int = 2, iters: int = 400, warmup: int = 50) -> dict:
    dev = torch.device(device)
    body = RigidBody6DOF((batch, n_ac), dt=DT, device=dev, dtype=dtype,
                         integrator=integrator)
    s = torch.zeros(batch, n_ac, 9, device=dev, dtype=dtype)
    s[..., 2] = 6096.0
    s[..., 7] = 230.0
    body.set_from_contract(s)

    f = torch.zeros(batch, n_ac, 3, device=dev, dtype=dtype)
    f[..., 0] = 60000.0
    f[..., 2] = -90000.0
    m = torch.zeros(batch, n_ac, 3, device=dev, dtype=dtype)
    w = Wrench(force=f, moment=m)
    mp = body.mass_props   # 디바이스 텐서.  파이썬 실수를 넘기면 스텝마다 복사된다

    for _ in range(warmup):
        body.step(w, mp)
    if dev.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    for _ in range(iters):
        body.step(w, mp)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    dt_s = (time.perf_counter() - t0) / iters

    peak = torch.cuda.max_memory_allocated() / 2 ** 20 if dev.type == "cuda" else float("nan")
    # 한 스텝에 전진시킨 기체-스텝 수 = batch * n_ac
    # "판 기준" 처리량은 batch 만 센다 (한 판 = 기체 2 대)
    return dict(step_ms=dt_s * 1e3,
                env_steps_per_s=batch / dt_s,
                sim_seconds_per_s=batch * DT / dt_s,
                peak_mb=peak)


def bench_graph(batch: int, integrator: str = "jsbsim", dtype=torch.float32,
                n_ac: int = 2, iters: int = 500, warmup: int = 20) -> dict:
    """CUDA 그래프로 캡처해 한 스텝을 잰다.  커널 런치 오버헤드가 빠진다.

    eager 는 스텝당 수십 개의 작은 커널을 던지느라 **배치와 무관하게** 1~3 ms
    가 깔린다 (런치 바운드).  실제 배선은 그래프를 쓰므로 이 숫자가 기준이다.
    """
    dev = torch.device("cuda")
    body = RigidBody6DOF((batch, n_ac), dt=DT, device=dev, dtype=dtype,
                         integrator=integrator)
    s = torch.zeros(batch, n_ac, 9, device=dev, dtype=dtype)
    s[..., 2] = 6096.0
    s[..., 7] = 230.0
    body.set_from_contract(s)

    f = torch.zeros(batch, n_ac, 3, device=dev, dtype=dtype)
    f[..., 0] = 60000.0
    f[..., 2] = -90000.0
    w = Wrench(force=f, moment=torch.zeros(batch, n_ac, 3, device=dev, dtype=dtype))
    mask = torch.zeros(batch, n_ac, device=dev, dtype=torch.bool)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(warmup):
            body.reset_masked(mask, s)
            body.step(w)
    torch.cuda.current_stream().wait_stream(stream)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        body.reset_masked(mask, s)
        body.step(w)

    for _ in range(10):
        g.replay()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        g.replay()
    torch.cuda.synchronize()
    dt_s = (time.perf_counter() - t0) / iters
    return dict(step_ms=dt_s * 1e3, env_steps_per_s=batch / dt_s,
                sim_seconds_per_s=batch * DT / dt_s)


def main() -> None:
    print("=" * 96)
    print("한 스텝(1/120 s) 에 실제로 걸리는 시간.  배치 = 동시 교전 판 수, 판마다 기체 2 대")
    print("=" * 96)
    print(f"  {'장치':<7}{'적분기':<9}{'dtype':<10}{'배치':>7}{'스텝[ms]':>11}"
          f"{'판스텝/s':>13}{'모의초/실초':>13}{'JSBSim대비':>12}{'peak[MB]':>11}")

    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for device in devices:
        for dtype, dname in ((torch.float32, "float32"), (torch.float64, "float64")):
            if device == "cpu" and dtype is torch.float64:
                continue
            for integrator in ("jsbsim", "rk4"):
                for batch in (1024, 4096):
                    r = bench(device, batch, integrator, dtype)
                    print(f"  {device:<7}{integrator:<9}{dname:<10}{batch:>7}"
                          f"{r['step_ms']:>11.3f}{r['env_steps_per_s']:>13,.0f}"
                          f"{r['sim_seconds_per_s']:>13,.1f}"
                          f"{r['env_steps_per_s'] / JSBSIM_STEPS_PER_S:>11,.0f}x"
                          f"{r['peak_mb']:>11.1f}")

    if torch.cuda.is_available():
        print()
        print("  큰 배치 확장 (cuda, jsbsim, float32)")
        for batch in (8192, 16384, 32768):
            r = bench("cuda", batch, "jsbsim", torch.float32)
            print(f"    배치 {batch:>6}  스텝 {r['step_ms']:>7.3f} ms  "
                  f"판스텝/s {r['env_steps_per_s']:>12,.0f}  "
                  f"JSBSim 대비 {r['env_steps_per_s'] / JSBSIM_STEPS_PER_S:>7,.0f}x  "
                  f"peak {r['peak_mb']:.1f} MB")

    if torch.cuda.is_available():
        print()
        print("  CUDA 그래프 모드 (리셋+스텝 캡처) -- 실제 배선이 쓰는 경로")
        for batch in (1024, 4096, 16384):
            r = bench_graph(batch)
            print(f"    배치 {batch:>6}  스텝 {r['step_ms']:>7.3f} ms  "
                  f"판스텝/s {r['env_steps_per_s']:>12,.0f}  "
                  f"모의초/실초 {r['sim_seconds_per_s']:>10,.0f}  "
                  f"JSBSim 대비 {r['env_steps_per_s'] / JSBSIM_STEPS_PER_S:>7,.0f}x")

    print()
    print("  상태 메모리: 기체당 13 float (pos3 + uvw3 + quat4 + pqr3)")
    print("  + Adams-Bashforth 과거값 2 종 x 3 개 x 3 성분 = 18")
    for batch in (1024, 4096):
        n = batch * 2 * (13 + 18) * 4
        print(f"    배치 {batch:>5} float32 -> {n / 2 ** 20:.2f} MB (상태 + AB 이력)")


if __name__ == "__main__":
    main()
