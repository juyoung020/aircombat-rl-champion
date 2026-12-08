"""`gpu/obs.py` · `gpu/reward_t.py` 가 CUDA 그래프 캡처와 부분 리셋에서 안전한지.

물리 계층(`rbdyn_graph_test.py`)이 쓴 기준을 그대로 쓴다:

1. **상태 텐서 신원(주소) 유지** -- 재대입이 하나라도 있으면 캡처된 커널이 옛
   주소를 계속 읽어 **그래프 모드에서만** 조용히 틀린다.  `data_ptr()` 을 직접 본다.
2. **마스크 부분 리셋이 마스크 밖 판을 안 건드린다** -- 비트 단위로.
3. **eager 경로와 CUDA 그래프 경로가 비트 단위로 같다** -- 판 경계를 여러 번
   포함해 256 판 x 200 스텝.
4. 호스트 동기화 금지 (`.any()`/`.item()`/`nonzero()`) -- 캡처가 되면 통과한 것이다.

실행::

    python student/gpu/obs_graph_test.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

from gpu import obs as GO                                   # noqa: E402
from gpu import reward_t as GR                              # noqa: E402

REF = HERE / "reference" / "obsrew.npz"
DT, T_MAX = 0.05, 200.0


# ---------------------------------------------------------------- 도우미

def snapshot(obj, attrs):
    return {a: getattr(obj, a).clone() for a in attrs}


def restore(obj, snap):
    for a, v in snap.items():
        getattr(obj, a).copy_(v)


def ptrs(obj, attrs):
    return {a: getattr(obj, a).data_ptr() for a in attrs}


def _frames(lanes: int, steps: int, device, dtype, seed: int = 11):
    """실제 판에서 모은 서버 값으로 레인마다 **다른 시점에 끊기는** 테이프를 만든다.

    구간 길이를 15~60 스텝으로 잘라 넣어 리셋이 흩어지게 한다 -- 그래프가 가장
    조용히 틀리는 곳이 이력 리셋이라, 여기서 많이 밟아 본다.
    """
    d = np.load(REF, allow_pickle=False)
    S, info, oc = d["S"], d["info"], d["outcome"]
    eps = [np.flatnonzero(d["ep"] == e) for e in sorted(set(d["ep"].tolist()))]
    rng = np.random.default_rng(seed)
    idx = np.zeros((lanes, steps), dtype=np.int64)
    rst = np.zeros((lanes, steps), dtype=bool)
    for j in range(lanes):
        t = 0
        while t < steps:
            e = eps[int(rng.integers(len(eps)))]
            off = int(rng.integers(0, max(1, len(e) - 70)))
            ln = min(int(rng.integers(15, 61)), steps - t, len(e) - off)
            idx[j, t:t + ln] = e[off:off + ln]
            rst[j, t] = True
            t += ln
    tt = lambda a, dt_: torch.as_tensor(a, device=device, dtype=dt_)  # noqa: E731
    return dict(
        S=tt(S[idx], dtype),
        health=tt(np.stack([info[idx, 9], info[idx, 10]], -1), dtype),
        track=tt(np.stack([info[idx, 7], info[idx, 8]], -1), dtype),
        outcome=tt(oc[idx], torch.int64),
        action=tt(rng.integers(0, 9, size=(lanes, steps)), torch.int64),
        done=tt(rst, torch.bool),
        n_reset=int(rst.sum()),
    )


class Pipe:
    """관측 + 보상 한 스텝.  학습 파이프라인이 부르는 순서 그대로다.

        엔진 step -> (S 는 auto-reset **뒤**, info 는 리셋 **직전**)
        보상: 리셋 직전 값으로 계산  ->  prev 버리기  ->  새 판 prev 심기
        관측: 끝난 판 이력 비우기    ->  49 채널      ->  행동 기록
    """

    def __init__(self, n, device, dtype):
        self.obs = GO.BatchState(n, dt=DT, t_max=T_MAX, device=device, dtype=dtype)
        self.rw = GR.BatchReward(n, device=device, dtype=dtype, gamma_=0.999)
        self.obs.reset()
        self.rw.reset()

    def step(self, S, health, track, outcome, action, done):
        total, _ = self.rw.step(S, health, track, outcome)
        self.rw.reset(done)
        self.rw.prime(S, health, track, mask=done)
        self.obs.reset(done)
        v = self.obs(S)
        self.obs.note_action(action)
        return v, total

    def state(self):
        return (snapshot(self.obs, GO.BatchState.STATE)
                | {"rw_" + k: v for k, v in
                   snapshot(self.rw, GR.BatchReward.STATE).items()})

    def load(self, snap):
        restore(self.obs, {k: v for k, v in snap.items()
                           if not k.startswith("rw_")})
        restore(self.rw, {k[3:]: v for k, v in snap.items()
                          if k.startswith("rw_")})


# ---------------------------------------------------------------- 1. 주소

def test_identity(device="cpu") -> int:
    print("=" * 74)
    print("1. 상태 텐서 신원 유지 (재대입 금지)")
    print("=" * 74)
    n = 16
    p = Pipe(n, device, torch.float32)
    f = _frames(n, 12, device, torch.float32, seed=5)
    before = ptrs(p.obs, GO.BatchState.STATE) | {
        "rw_" + k: v for k, v in ptrs(p.rw, GR.BatchReward.STATE).items()}
    for t in range(12):
        p.step(f["S"][:, t], f["health"][:, t], f["track"][:, t],
               f["outcome"][:, t], f["action"][:, t], f["done"][:, t])
    after = ptrs(p.obs, GO.BatchState.STATE) | {
        "rw_" + k: v for k, v in ptrs(p.rw, GR.BatchReward.STATE).items()}
    bad = [k for k in before if before[k] != after[k]]
    for k in sorted(before):
        print(f"    {k:<16} {'유지' if before[k] == after[k] else '**재대입됨**'}")
    print(f"  -> {len(before) - len(bad)}/{len(before)} 유지")
    return len(bad)


# ---------------------------------------------------------------- 2. 부분 리셋

def test_masked_reset(device="cpu") -> int:
    print("=" * 74)
    print("2. 마스크 부분 리셋 -- 마스크 밖 판이 비트 단위로 그대로인가")
    print("=" * 74)
    n = 64
    p = Pipe(n, device, torch.float32)
    f = _frames(n, 30, device, torch.float32, seed=6)
    for t in range(30):                      # 이력을 충분히 쌓는다
        p.step(f["S"][:, t], f["health"][:, t], f["track"][:, t],
               f["outcome"][:, t], f["action"][:, t],
               torch.zeros(n, dtype=torch.bool, device=device))
    before = p.state()
    m = torch.zeros(n, dtype=torch.bool, device=device)
    m[::3] = True
    p.obs.reset(m)
    p.rw.reset(m)
    after = p.state()
    keep = ~m
    bad = 0
    for k in before:
        a, b = before[k], after[k]
        sel = keep if a.ndim == 1 else keep[:, None]
        diff = (a != b) & sel
        cnt = int(diff.sum().item())
        if k in ("_work", "_out", "rw__total"):
            continue                          # 작업 버퍼는 리셋 대상이 아니다
        if cnt:
            print(f"    {k:<16} **마스크 밖 {cnt} 자리가 바뀜**")
            bad += 1
    changed = sum(int(((before[k] != after[k]) & (m if before[k].ndim == 1
                                                  else m[:, None])).sum().item())
                  for k in before if k not in ("_work", "_out", "rw__total"))
    print(f"    마스크 안에서 바뀐 자리 {changed} (0 이면 리셋이 안 된 것)")
    print(f"  -> {'통과' if bad == 0 and changed > 0 else '실패'}")
    return bad + (changed == 0)


# ---------------------------------------------------------------- 3. 그래프

def test_graph(lanes: int = 256, steps: int = 200,
               dtype=torch.float32) -> int:
    print("=" * 74)
    print(f"3. eager vs CUDA 그래프 -- {lanes} 판 x {steps} 스텝")
    print("=" * 74)
    if not torch.cuda.is_available():
        print("    CUDA 없음 -- 건너뜀")
        return 0
    dev = "cuda"
    f = _frames(lanes, steps, dev, dtype, seed=12)
    print(f"    리셋 {f['n_reset']} 회")

    # --- eager --------------------------------------------------------------
    pe = Pipe(lanes, dev, dtype)
    init = pe.state()
    ev, er = [], []
    for t in range(steps):
        v, r = pe.step(f["S"][:, t], f["health"][:, t], f["track"][:, t],
                       f["outcome"][:, t], f["action"][:, t], f["done"][:, t])
        ev.append(v.clone())
        er.append(r.clone())
    eager_end = pe.state()

    # --- graph --------------------------------------------------------------
    pg = Pipe(lanes, dev, dtype)
    pg.load(init)
    st = {k: torch.zeros_like(f[k][:, 0]) for k in
          ("S", "health", "track", "outcome", "action", "done")}

    def one():
        return pg.step(st["S"], st["health"], st["track"], st["outcome"],
                       st["action"], st["done"])

    warm = torch.cuda.Stream()
    warm.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warm):
        for t in range(3):
            for k in st:
                st[k].copy_(f[k][:, t])
            one()
    torch.cuda.current_stream().wait_stream(warm)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        gv, gr = one()
    pg.load(init)                            # 워밍업·캡처가 건드린 상태를 되돌린다

    gvs, grs = [], []
    for t in range(steps):
        for k in st:
            st[k].copy_(f[k][:, t])
        g.replay()
        gvs.append(gv.clone())
        grs.append(gr.clone())
    graph_end = pg.state()

    e_obs = max((a - b).abs().max().item() for a, b in zip(ev, gvs))
    e_rew = max((a - b).abs().max().item() for a, b in zip(er, grs))
    print(f"    관측 49 채널 최대오차 {e_obs:.3e}")
    print(f"    보상 합계     최대오차 {e_rew:.3e}")
    bad = 0
    for k in eager_end:
        if k in ("_work", "_out", "rw__total"):
            continue
        a, b = eager_end[k], graph_end[k]
        e = (a.double() - b.double()).abs().max().item()
        if e:
            print(f"    상태 {k:<16} 최대오차 {e:.3e}   <-- 불일치")
            bad += 1
    print(f"    끝 상태 {len(eager_end) - bad}/{len(eager_end)} 일치")
    ok = (e_obs == 0.0) and (e_rew == 0.0) and bad == 0
    print(f"  -> {'통과 (0.000e+00)' if ok else '실패'}")
    return 0 if ok else 1


def bench(sizes=(1024, 4096), iters: int = 200, dtype=torch.float32) -> None:
    """eager 와 그래프 replay 의 한 스텝 시간.  관측+보상 한 묶음이다."""
    import time
    print("=" * 74)
    print("4. 속도 -- 관측 + 보상 한 스텝 (eager vs CUDA 그래프)")
    print("=" * 74)
    for dev in (("cpu", "cuda") if torch.cuda.is_available() else ("cpu",)):
        for n in sizes:
            p = Pipe(n, dev, dtype)
            f = _frames(n, 8, dev, dtype, seed=3)
            st = {k: f[k][:, 0].clone() for k in
                  ("S", "health", "track", "outcome", "action", "done")}
            call = lambda: p.step(st["S"], st["health"], st["track"],   # noqa: E731
                                  st["outcome"], st["action"], st["done"])

            def timed(fn, n_it):
                for _ in range(10):
                    fn()
                if dev == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(n_it):
                    fn()
                if dev == "cuda":
                    torch.cuda.synchronize()
                return (time.perf_counter() - t0) / n_it

            e = timed(call, iters)
            line = f"    {dev:<4} B={n:<5} eager {e * 1e3:7.3f} ms"
            if dev == "cuda":
                warm = torch.cuda.Stream()
                warm.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(warm):
                    for _ in range(3):
                        call()
                torch.cuda.current_stream().wait_stream(warm)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    call()
                gt = timed(g.replay, iters)
                line += (f"   그래프 {gt * 1e3:7.3f} ms   "
                         f"x{e / gt:5.1f}   ({gt / n * 1e6:6.3f} us/판)")
            else:
                line += f"   ({e / n * 1e6:6.3f} us/판)"
            print(line)


def main() -> None:
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--dtype", default="float32", choices=("float32", "float64"))
    p.add_argument("--bench-only", action="store_true")
    a = p.parse_args()
    dt = torch.float32 if a.dtype == "float32" else torch.float64
    bad = 0
    if not a.bench_only:
        bad = test_identity()
        bad += test_masked_reset()
        bad += test_graph(dtype=dt)
    bench(dtype=dt)
    print("=" * 74)
    print("전체 통과" if bad == 0 else f"실패 {bad} 건")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
