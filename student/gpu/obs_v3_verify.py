"""관측 v3 배치판(`gpu/obs_v3.py`) · 융합 커널(`gpu/fused_obs.py` v3 경로)을 CPU 원본
(`my_observation_v3.py`)과 **수치로** 대조한다.  `gpu/obs_v2_verify.py` 와 같은 기준 데이터
(대회 환경 실제 판 6 개, 15,694 스텝)와 같은 테이프를 쓴다.

    [1] 389 칸 -- 판 경계에서 reset() 을 부른다
    [2] reset() 없이 위치 점프 감지만 (채점기 조건)
    [3] CUDA 그래프 -- 주소 불변 · STATE 누락 · 마스크 부분 리셋 · eager 와 비트 일치
    [4] 융합 커널 대 torch 판 -- 같은 입력을 나란히 (--fused-vs-torch, cuda)
    [5] 속도 (--bench)

    python gpu/obs_v3_verify.py                                    # float64, cpu
    python gpu/obs_v3_verify.py --device cuda --dtype float32      # 학습 정밀도
    python gpu/obs_v3_verify.py --device cuda --dtype float64 --fused
    python gpu/obs_v3_verify.py --fused-vs-torch
    python gpu/obs_v3_verify.py --bench

허용 오차는 v2 와 같다 (float64 1e-9, float32 1e-4).  **값이 {-1, 0, +1} 뿐인 칸**(상대 행동
추정 20)은 문턱 근처에서 float32 반올림 하나로 칸이 통째로 뒤집힐 수 있으므로 최대오차 대신
**뒤집힌 비율**을 따로 세고, float32 에서 1e-4 아래면 통과로 친다 (float64 는 0 이어야 한다).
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

import my_observation_v3 as M                               # noqa: E402
from gpu import obs_v3 as G3                                # noqa: E402
from gpu import obs_v2_verify as V2V                        # noqa: E402
if "--v8" in sys.argv:                                       # 판 8 (고도 칸 직선) 을 같은 기준으로 대조
    sys.argv.remove("--v8")
    import my_observation_v8 as M                            # noqa: E402,F811
    from gpu import obs_v8 as G3                             # noqa: E402,F811
    print("판 8 (고도 칸 직선 0 ~ 1) 대조")

#: `--cont` -- 기록된 이산 행동 대신 같은 자리에 [-1, 1] 두 칸 실수 행동을 넣어 명령 기록 경로를 대조 (2026-11-20 연속 행동)
CONT = "--cont" in sys.argv
if CONT:
    sys.argv.remove("--cont")
    print("연속 행동 (기수 x30 · 속도 x20) 으로 명령 기록 대조")

REF = V2V.REF


def _cont_actions(n):
    return np.random.default_rng(7).uniform(-1.0, 1.0, (n, 2)).astype(np.float32)
DT, T_MAX = V2V.DT, V2V.T_MAX
TOL = {torch.float64: 1e-9, torch.float32: 1e-4}
FLIP_TOL = {torch.float64: 0.0, torch.float32: 1e-4}
DISC = torch.zeros(M.DIM, dtype=torch.bool)
DISC[list(M.DISCRETE_IDX)] = True


def reference(d) -> np.ndarray:
    """스텝마다의 CPU v3 채널.  판마다 새 `State` 로, 기록된 행동 그대로."""
    out = np.zeros((len(d["S"]), M.DIM), dtype=np.float32)
    st = None
    for i in range(len(d["S"])):
        if d["reset"][i]:
            st = M.State(DT, T_MAX)
        out[i] = st(V2V._raw(d["S"][i]))
        if d["action"][i] >= 0:
            st.note_action(d["cont"][i] if CONT else int(d["action"][i]))
    return out


GROUPS = (("v2 스칼라", 0, M.V2.VEC0), ("v2 벡터", M.V2.VEC0, M.V2.HIST0),
          ("v2 행동 이력", M.V2.HIST0, M.V2.V10), ("v2 v1 전술", M.V2.V10, M.V2.TACT0),
          ("v2 1위 스칼라", M.V2.TACT0, M.V2.PHYS0), ("v2 물리", M.V2.PHYS0, M.V2.ATT0),
          ("v2 자세", M.V2.ATT0, M.V2.MEM0), ("v2 기억", M.V2.MEM0, M.V2DIM),
          ("A 결판·시계", M.FIN0, M.LMEM0), ("A 긴 기억", M.LMEM0, M.TURN0),
          ("A 회전·선회", M.TURN0, M.ALT0), ("B 고도·양력", M.ALT0, M.OPPH0),
          ("C 상대 행동", M.OPPH0, M.INIT0), ("D 판 시작", M.INIT0, M.DIM))


def _report(err: torch.Tensor, flips: torch.Tensor, n: int, tol: float, ftol: float,
            top: int = 6) -> int:
    """묶음별 최대오차.  연속 칸은 `tol`, 이산 칸은 뒤집힌 비율로 `ftol`."""
    e = err.double().cpu().numpy()
    fl = flips.double().cpu().numpy()
    disc = DISC.numpy()
    for name, lo, hi in GROUPS:
        k = lo + int(e[lo:hi].argmax())
        extra = (f"   뒤집힘 {int(fl[lo:hi].sum())} / {n * (hi - lo):,}"
                 if disc[lo:hi].any() else "")
        print(f"    {name:<12} {hi - lo:>4} 칸  최대 {e[lo:hi].max():.3e}  ({M.NAMES[k]}){extra}")
    cont = np.where(disc, 0.0, e)
    order = np.argsort(-cont)[:top]
    print("    가장 큰 연속 칸: " + ", ".join(f"{M.NAMES[i]} {cont[i]:.1e}" for i in order))
    bad = int((cont > tol).sum())
    rate = fl[disc].sum() / max(1, n * int(disc.sum()))
    if bad:
        print("    **넘은 칸**: " + ", ".join(M.NAMES[i] for i in np.flatnonzero(cont > tol)))
    if rate > ftol:
        print(f"    **이산 칸 뒤집힘 비율 {rate:.2e} > {ftol:.0e}**")
    return bad + int(rate > ftol)


def verify(dtype, device, lanes: int, steps: int, fused: bool = False) -> int:
    d = {k: v for k, v in np.load(REF, allow_pickle=False).items()}
    if CONT:
        d["cont"] = _cont_actions(len(d["S"]))
    n_ep = len(set(d["ep"].tolist()))
    t0 = time.perf_counter()
    ref = reference(d)
    print(f"기준 데이터 {len(ref):,} 스텝 / {n_ep} 판  (CPU v3 {time.perf_counter() - t0:.1f} s)"
          f"   dtype={str(dtype).split('.')[-1]} device={device}"
          + ("  [융합 커널]" if fused else ""))
    S = torch.as_tensor(d["S"], device=device, dtype=dtype)
    R = torch.as_tensor(ref, device=device)
    act = torch.as_tensor(d["action"], device=device)
    U = torch.as_tensor(d["cont"], device=device) if CONT else None
    idx, rst = V2V._tape(d, lanes, steps)
    ti = torch.as_tensor(idx, device=device)
    tr = torch.as_tensor(rst, device=device)
    disc = DISC.to(device)
    fails = 0
    for label, explicit in ((f"[1] {M.DIM} 칸 -- reset() 을 판 경계에서 부른다", True),
                            ("[2] reset() 없이 위치 점프 감지만 (채점기 조건)", False)):
        st = G3.BatchState(lanes, dt=DT, t_max=T_MAX, device=device, dtype=dtype)
        st.reset()
        fo = None
        if fused:
            import fused_obs
            fo = fused_obs.FusedObs(st)
        err = torch.zeros(M.DIM, device=device)
        flips = torch.zeros(M.DIM, device=device)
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
            dif = (v - R[i]).abs()
            err = torch.maximum(err, torch.where(disc, torch.zeros_like(dif), dif).max(dim=0).values)
            flips += (dif > 0.5).sum(dim=0).to(flips.dtype) * disc
            a = act[i]
            if CONT:
                u = U[i].clamp(-1.0, 1.0)
                (fo if fo is not None else st).note_deltas(u[:, 0] * 30.0, u[:, 1] * 20.0, mask=a >= 0)
            elif fo is not None:
                fo.note_action(a, mask=a >= 0)
            else:
                st.note_action(a, mask=a >= 0)
        print(f"\n{label}\n    레인 {lanes} x {steps} 스텝 ({lanes * steps:,} 대조), "
              f"판 경계 {int(rst.sum())} 회")
        fails += _report(err, flips, lanes * steps, TOL[dtype], FLIP_TOL[dtype])
        if not explicit:
            want = int(rst[:, 1:].sum())
            print(f"    자동 감지 {hits} 회 / 실제 판 경계 {want} 회"
                  f"   {'통과' if hits == want else '실패'}")
            fails += hits != want
    return fails


# ---------------------------------------------------------------- [3] 그래프

def _snap(st):
    return {k: getattr(st, k).clone() for k in G3.BatchState.STATE}


def _load(st, snap):
    for k, v in snap.items():
        getattr(st, k).copy_(v)


def check_graph(lanes: int = 256, steps: int = 200, dtype=torch.float32) -> int:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    fails = 0
    print("\n[3] CUDA 그래프 대비 (torch 판)")
    f = V2V._frames(16, 40, dev, dtype, seed=5)
    st = G3.BatchState(16, dt=DT, t_max=T_MAX, device=dev, dtype=dtype)
    st.reset()
    before = {k: getattr(st, k).data_ptr() for k in G3.BatchState.STATE}
    for t in range(40):
        V2V._step(st, f["S"][:, t], f["action"][:, t], f["done"][:, t])
    moved = [k for k in before if getattr(st, k).data_ptr() != before[k]]
    const = {k for k in vars(st) if k.startswith("_") and k != "_out"}
    listed = set(G3.BatchState.STATE)
    missing = sorted(k for k, v in vars(st).items()
                     if torch.is_tensor(v) and k not in listed and k not in const)
    print(f"    주소 불변 {len(before) - len(moved)}/{len(before)}"
          + (f"  **재대입**: {moved}" if moved else "")
          + (f"   **STATE 누락**: {missing}" if missing else "   STATE 누락 없음"))
    fails += len(moved) + len(missing)

    m = torch.zeros(16, dtype=torch.bool, device=dev)
    m[::3] = True
    a = _snap(st)
    st.reset(m)
    b = _snap(st)
    out_bad, in_changed = 0, 0
    for k in a:
        if k == "_out":
            continue
        shape = (-1, *([1] * (a[k].ndim - 1)))
        out_bad += int(((a[k] != b[k]) & (~m).reshape(shape)).sum())
        in_changed += int(((a[k] != b[k]) & m.reshape(shape)).sum())
    print(f"    마스크 부분 리셋: 마스크 밖 바뀐 자리 {out_bad}, 안에서 바뀐 자리 {in_changed}"
          f"   {'통과' if not out_bad and in_changed else '실패'}")
    fails += int(out_bad > 0) + int(in_changed == 0)
    if dev != "cuda":
        print("    CUDA 없음 -- eager/그래프 대조 건너뜀")
        return fails

    f = V2V._frames(lanes, steps, dev, dtype, seed=12)
    pe = G3.BatchState(lanes, dt=DT, t_max=T_MAX, device=dev, dtype=dtype)
    pe.reset()
    init = _snap(pe)
    ev = [V2V._step(pe, f["S"][:, t], f["action"][:, t], f["done"][:, t]).clone()
          for t in range(steps)]
    end_e = _snap(pe)
    pg = G3.BatchState(lanes, dt=DT, t_max=T_MAX, device=dev, dtype=dtype)
    buf = {k: torch.zeros_like(f[k][:, 0]) for k in ("S", "action", "done")}
    warm = torch.cuda.Stream()
    warm.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warm):
        for t in range(3):
            for k in buf:
                buf[k].copy_(f[k][:, t])
            V2V._step(pg, buf["S"], buf["action"], buf["done"])
    torch.cuda.current_stream().wait_stream(warm)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        gv = V2V._step(pg, buf["S"], buf["action"], buf["done"])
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


# ---------------------------------------------------------------- [4] 융합 대 torch

def fused_vs_torch(lanes: int = 4096, steps: int = 400) -> int:
    """같은 입력을 torch 판과 융합 커널에 나란히 -- 부트스트랩 관측(S_term)과 부분 리셋 포함."""
    import fused_obs
    fails = 0
    print(f"\n[4] 융합 커널 대 torch 판 ({lanes} 판 x {steps} 스텝, 판 15~60 스텝씩 끊어 붙임)")
    for dtype in (torch.float64, torch.float32):
        f = V2V._frames(lanes, steps, "cuda", dtype, seed=21)
        a_t = G3.BatchState(lanes, dt=DT, t_max=T_MAX, device="cuda", dtype=dtype)
        b_t = G3.BatchState(lanes, dt=DT, t_max=T_MAX, device="cuda", dtype=dtype)
        a_t.reset()
        b_t.reset()
        fo = fused_obs.FusedObs(b_t)
        mirror = G3.BatchState(lanes, dt=DT, t_max=T_MAX, device="cuda", dtype=dtype)
        err = torch.zeros(M.DIM, device="cuda")
        flips = torch.zeros(M.DIM, device="cuda")
        err_t = torch.zeros(M.DIM, device="cuda")
        disc = DISC.cuda()
        for t in range(steps):
            S, done = f["S"][:, t], f["done"][:, t]
            S_term = f["S"][:, max(t - 1, 0)] + 3.0          # 부트스트랩 관측 입력 (아무 값)
            # torch: 거울로 부트스트랩 관측 -> reset(done) -> 관측
            for k in G3.BatchState.STATE:
                getattr(mirror, k).copy_(getattr(a_t, k))
            vt_term = mirror(S_term).clone()
            a_t.reset(done)
            vt = a_t(S).clone()
            vf, vf_term = fo(S, done=done, S_term=S_term)
            for x, y, e in ((vt, vf, err), (vt_term, vf_term, err_t)):
                dif = (x - y).abs()
                e.copy_(torch.maximum(e, torch.where(disc, torch.zeros_like(dif), dif).max(0).values))
                flips += (dif > 0.5).sum(0).to(flips.dtype) * disc
            act = f["action"][:, t]
            a_t.note_action(act)
            fo.note_action(act)
        tol = {torch.float64: 1e-9, torch.float32: 1e-4}[dtype]
        rate = float(flips.sum()) / (2 * lanes * steps * int(disc.sum()))
        # 출력 버퍼(`_out`, 안의 v1 `v1__out`)는 상태가 아니다 -- 커널은 v1 출력을 지역 배열로 낸다
        st_err = max(float((getattr(a_t, k).double() - getattr(b_t, k).double()).abs().max())
                     for k in G3.BatchState.STATE if not k.endswith("_out"))
        ok = (float(err.max()) <= tol and float(err_t.max()) <= tol
              and rate <= FLIP_TOL[dtype] and st_err <= max(tol, 1e-3 if dtype == torch.float32 else tol))
        k = int(err.argmax())
        print(f"    {str(dtype).split('.')[-1]}: 관측 최대 {float(err.max()):.3e} ({M.NAMES[k]}), "
              f"부트스트랩 관측 {float(err_t.max()):.3e}, 이산 칸 뒤집힘 {rate:.1e}, "
              f"끝 상태 {st_err:.3e}   {'통과' if ok else '실패'}")
        fails += int(not ok)
    return fails


# ---------------------------------------------------------------- [5] 속도

def bench(sizes=(4096, 65472), iters: int = 50) -> None:
    import fused_obs
    from gpu import obs_v2 as G2
    print("\n[5] 한 스텝 (관측 + note_action), float32 cuda, 융합 커널")
    for B in sizes:
        S = torch.randn(B, 2, 9, device="cuda")
        S[..., :2] *= 2000.0
        S[..., 2] = 6000.0
        S[..., 6:9] *= 200.0
        a = torch.randint(0, 9, (B,), device="cuda")
        for tag, cls in (("v2", G2.BatchState), ("v3", G3.BatchState)):
            st = cls(B, device="cuda")
            st.reset()
            fo = fused_obs.FusedObs(st)
            for _ in range(3):
                fo(S)
                fo.note_action(a)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(iters):
                fo(S)
                fo.note_action(a)
            torch.cuda.synchronize()
            print(f"    B={B:<6} {tag}  {(time.perf_counter() - t0) / iters * 1e3:7.3f} ms")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dtype", default="float64", choices=("float64", "float32"))
    p.add_argument("--device", default="cpu")
    p.add_argument("--lanes", type=int, default=8)
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--fused", action="store_true", help="GPU 쪽을 융합 커널로 (cuda)")
    p.add_argument("--fused-vs-torch", action="store_true")
    p.add_argument("--bench", action="store_true")
    a = p.parse_args()
    if a.bench:
        bench()
        return
    if a.fused_vs_torch:
        fails = fused_vs_torch()
    else:
        dt = torch.float64 if a.dtype == "float64" else torch.float32
        fails = verify(dt, a.device, a.lanes, a.steps, fused=a.fused)
        fails += check_graph()
    print(f"\n=== {'통과' if fails == 0 else f'실패 {fails} 건'} ===")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
