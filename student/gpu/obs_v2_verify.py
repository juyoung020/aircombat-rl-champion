"""관측 v2 배치판(`gpu/obs_v2.py`)을 CPU 원본(`my_observation_v2.py`)과 **수치로** 대조한다.

`gpu/obs_verify.py`(v1) 와 같은 기준 데이터를 쓴다 -- `gpu/obs_collect.py` 가 대회 환경
(ABEAM)에서 모은 실제 판 6 개(서버 9 값 · 행동 · 판 경계, 15,694 스텝).  v1 의 49 채널
진실값은 거기 들어 있지만 v2 것은 없으므로 **여기서 CPU 원본을 판마다 처음부터 돌려**
만든다 (행동도 기록된 그대로 `note_action` 한다).

    [1] 343 채널 -- 레인마다 판 순서를 돌린 테이프 (판이 서로 다른 시점에 끝난다)
    [2] 판 경계에서 reset() 을 안 부르고 위치 점프 감지에만 맡기기 (채점기와 같은 조건)
    [3] CUDA 그래프 -- 주소 불변 / 마스크 부분 리셋 / eager 와 비트 단위 일치
    [4] 속도 (--bench)

    python gpu/obs_v2_verify.py                              # float64, cpu
    python gpu/obs_v2_verify.py --device cuda --dtype float32
    python gpu/obs_v2_verify.py --bench

허용 오차: float64 는 **1e-9** (식이 같으면 1e-12 대가 나와야 한다).  float32 는
**1e-4** 다 -- 출력 반올림(6e-8)이 아니라 **조건수**가 정한다: 리드각은 환경과 같은
`acos` 라 각이 0 근처에서 float32 cos 한 ulp 가 1e-4 도 대로 커지고(WEZ 여유 채널),
A 블록은 안의 v1 을 float64 로 돌리므로 (`obs_v2.BatchState.__init__`) 거기서는 안
생긴다.  넘으면 채널 이름을 찍는다.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

from aircombat_gym.wvr import obs as O                      # noqa: E402

import my_observation_v2 as M                               # noqa: E402
from gpu import obs_v2 as G2                                # noqa: E402

REF = HERE / "reference" / "obsrew.npz"
NINE = ("x", "y", "h", "phi", "theta", "psi", "vx", "vy", "vz")
DT, T_MAX = 0.05, 200.0
TOL = {torch.float64: 1e-9, torch.float32: 1e-4}


# ---------------------------------------------------------------- 기준값

def _raw(s9) -> np.ndarray:
    """(2, 9) 서버 값 -> 39 채널 원시 관측.  9 값 밖은 0 (v2 는 안 읽는다)."""
    v = np.zeros(O.STATE_DIM, dtype=np.float64)
    for k, who in enumerate(("own", "opp")):
        for j, n in enumerate(NINE):
            v[O.index(f"{who}_{n}")] = s9[k, j]
    return v


def reference(d) -> np.ndarray:
    """스텝마다의 CPU v2 채널.  판마다 새 `State` 로 처음부터, 기록된 행동 그대로."""
    out = np.zeros((len(d["S"]), M.DIM), dtype=np.float32)
    st = None
    for i in range(len(d["S"])):
        if d["reset"][i]:
            st = M.State(DT, T_MAX)
        out[i] = st(_raw(d["S"][i]))
        if d["action"][i] >= 0:
            st.note_action(int(d["action"][i]))
    return out


def _tape(d, lanes: int, steps: int):
    """레인마다 판 순서를 돌려 이어 붙인 인덱스 테이프 (`obs_verify._tape` 와 같다)."""
    ep = d["ep"]
    eps = [np.flatnonzero(ep == e) for e in sorted(set(ep.tolist()))]
    idx = np.zeros((lanes, steps), dtype=np.int64)
    rst = np.zeros((lanes, steps), dtype=bool)
    for j in range(lanes):
        seq, k = [], j
        while sum(len(x) for x in seq) < steps:
            seq.append(eps[k % len(eps)])
            k += 1
        cat = np.concatenate(seq)[:steps]
        idx[j] = cat
        rst[j] = d["reset"][cat]
    return idx, rst


def _report(err: torch.Tensor, tol: float, top: int = 6) -> int:
    """채널별 최대오차를 묶음별로 줄여 찍는다.  넘은 채널 수를 돌려준다."""
    e = err.double().cpu().numpy()
    groups = (("스칼라", 0, M.VEC0), ("벡터", M.VEC0, M.HIST0),
              ("행동 이력", M.HIST0, M.V10), ("v1 전술", M.V10, M.TACT0),
              ("1위 스칼라", M.TACT0, M.PHYS0), ("물리 재구성", M.PHYS0, M.ATT0),
              ("자세 벡터", M.ATT0, M.MEM0), ("기억", M.MEM0, M.DIM))
    for name, lo, hi in groups:
        k = lo + int(e[lo:hi].argmax())
        print(f"    {name:<10} {hi - lo:>4} 채널  최대 {e[lo:hi].max():.3e}  ({M.NAMES[k]})")
    order = np.argsort(-e)[:top]
    print("    가장 큰 채널: " + ", ".join(f"{M.NAMES[i]} {e[i]:.1e}" for i in order))
    bad = int((e > tol).sum())
    if bad:
        print("    **넘은 채널**: " + ", ".join(M.NAMES[i] for i in np.flatnonzero(e > tol)))
    return bad


# ---------------------------------------------------------------- [1] [2]

def verify(dtype, device, lanes: int, steps: int, fused: bool = False) -> int:
    d = {k: v for k, v in np.load(REF, allow_pickle=False).items()}
    n_ep = len(set(d["ep"].tolist()))
    t0 = time.perf_counter()
    ref = reference(d)
    print(f"기준 데이터 {len(ref):,} 스텝 / {n_ep} 판  (CPU v2 {time.perf_counter() - t0:.1f} s)"
          f"   dtype={str(dtype).split('.')[-1]} device={device}")
    tol = TOL[dtype]
    S = torch.as_tensor(d["S"], device=device, dtype=dtype)
    R = torch.as_tensor(ref, device=device)
    act = torch.as_tensor(d["action"], device=device)
    idx, rst = _tape(d, lanes, steps)
    ti = torch.as_tensor(idx, device=device)
    tr = torch.as_tensor(rst, device=device)
    fails = 0

    for label, explicit in ((f"[1] {M.DIM} 채널 -- reset() 을 판 경계에서 부른다", True),
                            ("[2] reset() 없이 위치 점프 감지만 (채점기 조건)", False)):
        st = G2.BatchState(lanes, dt=DT, t_max=T_MAX, device=device, dtype=dtype)
        st.reset()
        fo = None
        if fused:                                  # CUDA 융합 커널 (gpu/fused_obs.py)
            import fused_obs
            fo = fused_obs.FusedObs(st)
        err = torch.zeros(M.DIM, device=device)
        hits = 0
        for t in range(steps):
            i = ti[:, t]
            if fo is not None:
                v = fo(S[i], done=tr[:, t] if explicit else None)
            else:
                if explicit:
                    st.reset(tr[:, t])
                v = st(S[i])
            if not explicit:
                hits += int(st.new_episode.sum())
            err = torch.maximum(err, (v - R[i]).abs().max(dim=0).values)
            a = act[i]
            if fo is not None:
                fo.note_action(a, mask=a >= 0)
            else:
                st.note_action(a, mask=a >= 0)
        print(f"\n{label}\n    레인 {lanes} x {steps} 스텝 ({lanes * steps:,} 대조), "
              f"판 경계 {int(rst.sum())} 회")
        fails += _report(err, tol)
        if not explicit:
            want = int(rst[:, 1:].sum())       # t=0 은 첫 판이라 점프가 아니다
            print(f"    자동 감지 {hits} 회 / 실제 판 경계 {want} 회"
                  f"   {'통과' if hits == want else '실패'}")
            fails += hits != want
    return fails


# ---------------------------------------------------------------- [3] 그래프

def _frames(lanes, steps, device, dtype, seed):
    """레인마다 15~60 스텝씩 끊어 붙인 테이프 (`obs_graph_test._frames` 와 같은 모양)."""
    d = np.load(REF, allow_pickle=False)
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
    return dict(S=torch.as_tensor(d["S"][idx], device=device, dtype=dtype),
                action=torch.as_tensor(rng.integers(0, 9, (lanes, steps)), device=device),
                done=torch.as_tensor(rst, device=device), n_reset=int(rst.sum()))


def _snap(st):
    return {k: getattr(st, k).clone() for k in G2.BatchState.STATE}


def _load(st, snap):
    for k, v in snap.items():
        getattr(st, k).copy_(v)


def _step(st, S, a, done):
    st.reset(done)
    v = st(S)
    st.note_action(a)
    return v


def check_graph(lanes: int = 256, steps: int = 200, dtype=torch.float32) -> int:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    fails = 0
    print("\n[3] CUDA 그래프 대비")

    # 주소 불변 -- 재대입이 하나라도 있으면 그래프가 옛 주소를 읽는다 (guards [4])
    f = _frames(16, 40, dev, dtype, seed=5)
    st = G2.BatchState(16, dt=DT, t_max=T_MAX, device=dev, dtype=dtype)
    st.reset()
    before = {k: getattr(st, k).data_ptr() for k in G2.BatchState.STATE}
    for t in range(40):
        _step(st, f["S"][:, t], f["action"][:, t], f["done"][:, t])
    moved = [k for k in before if getattr(st, k).data_ptr() != before[k]]
    # 등록 누락 -- 텐서 속성인데 `STATE` 에 없으면 거울(`vec._mirror`)이 빠뜨린다 (guards [1])
    const = {k for k in vars(st) if k.startswith("_") and k != "_out"}
    listed = set(G2.BatchState.STATE)
    missing = sorted(k for k, v in vars(st).items()
                     if torch.is_tensor(v) and k not in listed and k not in const)
    print(f"    주소 불변 {len(before) - len(moved)}/{len(before)}"
          + (f"  **재대입**: {moved}" if moved else "")
          + (f"   **STATE 누락**: {missing}" if missing else "   STATE 누락 없음"))
    fails += len(moved) + len(missing)

    # 마스크 부분 리셋 -- 마스크 밖은 비트 단위로 그대로
    m = torch.zeros(16, dtype=torch.bool, device=dev)
    m[::3] = True
    a = _snap(st)
    st.reset(m)
    b = _snap(st)
    out_bad, in_changed = 0, 0
    for k in a:
        if k == "_out":
            continue
        sel = ~m if a[k].ndim == 1 else (~m).reshape(-1, *([1] * (a[k].ndim - 1)))
        out_bad += int(((a[k] != b[k]) & sel).sum())
        insel = m if a[k].ndim == 1 else m.reshape(-1, *([1] * (a[k].ndim - 1)))
        in_changed += int(((a[k] != b[k]) & insel).sum())
    print(f"    마스크 부분 리셋: 마스크 밖 바뀐 자리 {out_bad}, 안에서 바뀐 자리 {in_changed}"
          f"   {'통과' if not out_bad and in_changed else '실패'}")
    fails += int(out_bad > 0) + int(in_changed == 0)

    if dev != "cuda":
        print("    CUDA 없음 -- eager/그래프 대조 건너뜀")
        return fails
    f = _frames(lanes, steps, dev, dtype, seed=12)
    pe = G2.BatchState(lanes, dt=DT, t_max=T_MAX, device=dev, dtype=dtype)
    pe.reset()
    init = _snap(pe)
    ev = [_step(pe, f["S"][:, t], f["action"][:, t], f["done"][:, t]).clone()
          for t in range(steps)]
    end_e = _snap(pe)

    pg = G2.BatchState(lanes, dt=DT, t_max=T_MAX, device=dev, dtype=dtype)
    buf = {k: torch.zeros_like(f[k][:, 0]) for k in ("S", "action", "done")}
    warm = torch.cuda.Stream()
    warm.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warm):
        for t in range(3):
            for k in buf:
                buf[k].copy_(f[k][:, t])
            _step(pg, buf["S"], buf["action"], buf["done"])
    torch.cuda.current_stream().wait_stream(warm)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        gv = _step(pg, buf["S"], buf["action"], buf["done"])
    _load(pg, init)
    gvs = []
    for t in range(steps):
        for k in buf:
            buf[k].copy_(f[k][:, t])
        g.replay()
        gvs.append(gv.clone())
    end_g = _snap(pg)
    e_obs = max(float((x - y).abs().max()) for x, y in zip(ev, gvs))
    e_st = max(float((end_e[k].double() - end_g[k].double()).abs().max()) for k in end_e)
    ok = e_obs == 0.0 and e_st == 0.0
    print(f"    eager vs 그래프 ({lanes} 판 x {steps} 스텝, 리셋 {f['n_reset']} 회): "
          f"관측 최대오차 {e_obs:.3e}, 끝 상태 {e_st:.3e}   {'통과' if ok else '실패'}")
    return fails + int(not ok)


# ---------------------------------------------------------------- [4] 속도

def bench(sizes=(4096, 65472), iters: int = 50) -> None:
    import gpu.obs as G1
    if not torch.cuda.is_available():
        print("CUDA 없음")
        return
    print("\n[4] 한 스텝 (관측 + note_action), float32 cuda, eager / 그래프")
    for B in sizes:
        S = torch.randn(B, 2, 9, device="cuda")
        S[..., :2] *= 2000.0
        S[..., 2] = 6000.0
        S[..., 6:9] *= 200.0
        a = torch.randint(0, 9, (B,), device="cuda")
        for tag, cls in (("v1", G1.BatchState), ("v2", G2.BatchState)):
            st = cls(B, device="cuda")
            st.reset()

            def one():
                st(S)
                st.note_action(a)
            for _ in range(3):
                one()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(iters):
                one()
            torch.cuda.synchronize()
            eager = (time.perf_counter() - t0) / iters
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                one()
            torch.cuda.current_stream().wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                one()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(iters):
                g.replay()
            torch.cuda.synchronize()
            gr = (time.perf_counter() - t0) / iters
            print(f"    B={B:<6} {tag}  eager {eager * 1e3:7.3f} ms   그래프 {gr * 1e3:7.3f} ms")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dtype", default="float64", choices=("float64", "float32"))
    p.add_argument("--device", default="cpu")
    p.add_argument("--lanes", type=int, default=8)
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--bench", action="store_true")
    p.add_argument("--fused", action="store_true",
                   help="GPU 쪽을 CUDA 융합 커널(gpu/fused_obs.py)로 대조한다 (cuda)")
    a = p.parse_args()
    if a.bench:
        bench()
        return
    dt = torch.float64 if a.dtype == "float64" else torch.float32
    fails = verify(dt, a.device, a.lanes, a.steps, fused=a.fused)
    fails += check_graph()
    print(f"\n=== {'통과' if fails == 0 else f'실패 {fails} 건'} ===")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
