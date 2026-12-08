"""학습기 한 이터를 커널 수 · 시간으로 쪼개 잰다 (`docs/학습_루프_속도.md` 15 절).

    cd student
    PYTHONUTF8=1 python tools/prof_iter.py --envs 8448 -- --run p --runs-dir <스크래치> --scratch

`--` 뒤는 `gpu.train_gpu` 인자 그대로다.  `collect_multi` · `train_multi` 를 감싸
- 이터 3 ~ (3+REPS) 은 구간마다 동기화 벽시계 (최솟값 · 가운데값),
- 이터 PROF 는 `torch.profiler` 로 커널 수 · 커널 시간 합 · 이름별 상위 를 찍고 끝낸다.
Main 갱신은 이터의 첫 `train_multi`, 착취자 갱신은 둘째다.
"""
from __future__ import annotations

import argparse
import os
import statistics as st
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gpu"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import gpu_cap  # noqa: E402

gpu_cap.cap()

import torch  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--reps", type=int, default=6)
ap.add_argument("--warm", type=int, default=3)
ap.add_argument("--top", type=int, default=40)
ap.add_argument("--no-prof", action="store_true")
ap.add_argument("--no-kgen", action="store_true", help="비교용: 생성 커널 (gpu/kgen) 없이 torch 판으로")
ap.add_argument("--trace", default=None, help="크롬 추적 파일 (선택)")
a, rest = ap.parse_known_args()
if rest and rest[0] == "--":
    rest = rest[1:]

import gpu.train_gpu as T  # noqa: E402

if a.no_kgen:
    from gpu import kgen as _KG
    _KG.apply = lambda vec, verify=True: []

times = defaultdict(list)
state = dict(it=0, phase=0)
PROF_IT = a.warm + a.reps
prof_rows = {}


def _wrap(name_fn, fn):
    def w(*x, **k):
        nm = name_fn()
        it = state["it"]
        torch.cuda.synchronize()
        if it == PROF_IT and not a.no_prof:
            from torch.profiler import ProfilerActivity, profile
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
                t0 = time.perf_counter()
                r = fn(*x, **k)
                torch.cuda.synchronize()
                wall = time.perf_counter() - t0
            prof_rows[nm] = (wall, p)
            if a.trace:
                p.export_chrome_trace(f"{a.trace}_{nm}.json")
        else:
            t0 = time.perf_counter()
            r = fn(*x, **k)
            torch.cuda.synchronize()
            if it >= a.warm:
                times[nm].append(time.perf_counter() - t0)
        return r
    return w


_cm = T.collect_multi


def _roll_name():
    state["it"] += 1
    state["phase"] = 0
    return "rollout"


def _upd_name():
    state["phase"] += 1
    return "main_upd" if state["phase"] == 1 else "exp_upd"


T.collect_multi = _wrap(_roll_name, _cm)
T.train_multi = _wrap(_upd_name, T.train_multi)

_orig_iter_end = None


def _report():
    print("\n=== 구간 벽시계 (동기화, 이터 %d ~ %d) ===" % (a.warm, PROF_IT - 1))
    for k in ("rollout", "main_upd", "exp_upd"):
        v = times.get(k) or [float("nan")]
        print(f"{k:>9}: 최소 {min(v)*1e3:8.1f} ms  가운데 {st.median(v)*1e3:8.1f} ms  (n={len(v)})")
    for nm, (wall, p) in prof_rows.items():
        evs = [e for e in p.events() if e.device_type == torch.autograd.DeviceType.CUDA]
        ker = [e for e in evs if "memcpy" not in e.name.lower() and "memset" not in e.name.lower()]
        tot = sum(e.device_time for e in ker) / 1e3
        agg = defaultdict(lambda: [0, 0.0])
        for e in ker:
            agg[e.name][0] += 1
            agg[e.name][1] += e.device_time / 1e3
        cpu = [e for e in p.events() if e.device_type == torch.autograd.DeviceType.CPU]
        launches = sum(1 for e in cpu if e.name in ("cudaLaunchKernel", "cuLaunchKernel", "cudaLaunchKernelExC"))
        glaunch = sum(1 for e in cpu if e.name in ("cudaGraphLaunch",))
        syncs = sum(1 for e in cpu if "Synchronize" in e.name)
        print(f"\n=== {nm}: 벽시계(프로파일러) {wall*1e3:.1f} ms, 커널 {len(ker):,} 개, 커널 시간 합 {tot:.1f} ms, "
              f"낱개 런치 {launches}, 그래프 재생 {glaunch}, 동기화 {syncs}")
        for name, (n, t) in sorted(agg.items(), key=lambda kv: -kv[1][1])[: a.top]:
            print(f"  {t:8.2f} ms {t / max(tot, 1e-9) * 100:5.1f} %  x{n:6d}  {name[:110]}")
    sys.stdout.flush()
    os._exit(0)


_tm = T.train_multi


def _tm2(*x, **k):
    r = _tm(*x, **k)
    if state["it"] >= PROF_IT and state["phase"] >= 2 and (prof_rows.get("exp_upd") or a.no_prof):
        _report()
    return r


T.train_multi = _tm2
sys.argv = ["train_gpu"] + rest
T.main(rest)
