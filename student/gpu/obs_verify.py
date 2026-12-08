"""배치 관측·보상을 원본(CPU)과 **수치로** 대조한다.

`gpu/obs_collect.py` 가 모은 실제 판(서버 9 값 · 49 채널 · info · 항별 보상)을
읽어, 같은 입력을 `gpu/obs.py` · `gpu/reward_t.py` 에 넣고 채널별 · 항별 최대
절대오차를 표로 낸다.

판 여러 개를 **레인마다 다른 순서로** 이어 붙인 테이프를 만들어 돌리므로,
배치 안에서 판이 서로 다른 시점에 끝나는 비동기 리셋이 그대로 검증된다.

    python gpu/obs_verify.py [--dtype float64|float32] [--device cpu|cuda]
    python gpu/obs_verify.py --bench          # 속도만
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

from gpu import obs as GO                                   # noqa: E402
from gpu import reward_t as GR                              # noqa: E402

REF = HERE / "reference" / "obsrew.npz"


# ---------------------------------------------------------------- 도우미

def _load():
    d = np.load(REF, allow_pickle=False)
    return {k: d[k] for k in d.files}


def _alt_fields(s9) -> dict:
    """에너지 포텐셜이 읽는 `own_alt` · `alt_diff` [ft].  S 에서 만든다."""
    h0, h1 = float(s9[0, 2]), float(s9[1, 2])
    return dict(own_alt=h0 / 0.3048, alt_diff=(h1 - h0) / 0.3048)


def _infos(d):
    """저장한 배열을 원본 `TERMS` 가 읽는 info 딕셔너리로 되돌린다.

    `own_alt` · `alt_diff` 는 2026-09-23 전에 모은 npz 에 없다 -- 그때는 S 에서 채운다
    (그 두 칸은 양자화 열에서 빠진다).
    """
    names = [str(x) for x in d["info_names"]]
    flags = [str(x) for x in d["flag_names"]]
    oc = GR.OUTCOMES
    out = []
    for i in range(len(d["outcome"])):
        info = {n: float(d["info"][i, j]) for j, n in enumerate(names)}
        info.update({n: bool(d["flags"][i, j]) for j, n in enumerate(flags)})
        if "own_alt" not in info:
            info.update(_alt_fields(d["S"][i]))
        c = oc[int(d["outcome"][i])]
        if c:
            info["outcome"] = c
        out.append(info)
    return out


def _look_ref(S, health, track, outcome):
    """**원본 `wvr/engagement.look` 을 그대로 불러** 같은 S 에서 info 를 만든다.

    환경이 준 info 는 float64 기체 상태에서 나온 값인데, 서버 패킷 `S` 는
    float32 다 (`wvr/obs.encode` 가 float32 로 자른다).  그래서 환경 info 와의
    차이에는 **양자화가 섞여 있다** -- 구현이 맞는지는 이렇게 같은 S 에서
    원본 함수를 돌려야 갈라진다.  `opp_ata` 는 `look(그, 나).ata` -- 보상 A2 의 진실값.
    """
    import math

    from aircombat_gym.wvr.engagement import look
    from aircombat_gym.wvr.envs.base import _Kin
    oc = GR.OUTCOMES
    out = []
    for i in range(len(S)):
        k = [_Kin(*(float(S[i, s, j]) for j in (0, 1, 2)),
                  float(S[i, s, 5]), float(S[i, s, 4]),
                  *(float(S[i, s, j]) for j in (6, 7, 8))) for s in (0, 1)]
        e, f = look(k[0], k[1], 30.0), look(k[1], k[0], 30.0)
        d = dict(range=e.r, ata=e.ata, aa=e.aa, opp_ata=f.ata,
                 own_speed=math.dist(S[i, 0, 6:9], (0, 0, 0)) / 0.514444,
                 opp_speed=math.dist(S[i, 1, 6:9], (0, 0, 0)) / 0.514444,
                 own_health=float(health[i, 0]), opp_health=float(health[i, 1]),
                 **_alt_fields(S[i]))
        if oc[int(outcome[i])]:
            d["outcome"] = oc[int(outcome[i])]
        out.append(d)
    return out


def _ref_raw_terms(infos, reset):
    """원본 `my_reward.TERMS` 를 그대로 불러 **가중치 전** 항값을 만든다.

    리셋 줄(판의 스폰 상태)은 보상이 없다.  그 다음 줄(판 첫 스텝)은 prev 가 None 이라
    전부 0 이다 -- `wrappers.Shaped` 와 같다.
    """
    import my_reward as R
    names = GR.TERM_NAMES
    out = np.zeros((len(infos), len(names)))
    ok = np.zeros(len(infos), dtype=bool)
    for i in range(len(infos)):
        if reset[i]:
            continue
        prev = None if reset[i - 1] else infos[i - 1]
        for j, n in enumerate(names):
            out[i, j] = float(R.TERMS[n](infos[i], prev))
        ok[i] = True
    return out, ok


def _tape(d, lanes: int, steps: int):
    """레인마다 판 순서를 돌려 이어 붙인 인덱스 테이프 (lanes, steps)."""
    ep = d["ep"]
    eps = [np.flatnonzero(ep == e) for e in sorted(set(ep.tolist()))]
    idx = np.zeros((lanes, steps), dtype=np.int64)
    rst = np.zeros((lanes, steps), dtype=bool)
    for j in range(lanes):
        seq, k = [], j
        while len(seq) < steps:
            e = eps[k % len(eps)]
            seq.append(e)
            k += 1
        cat = np.concatenate(seq)[:steps]
        idx[j] = cat
        rst[j] = d["reset"][cat]
    return idx, rst


# ---------------------------------------------------------------- 대조

def verify(dtype, device, lanes: int, steps: int) -> int:
    GO.assert_in_sync()
    GR.assert_in_sync()
    d = _load()
    N = len(d["outcome"])
    print(f"기준 데이터 {N} 스텝 / {len(set(d['ep'].tolist()))} 판   "
          f"dtype={str(dtype).split('.')[-1]} device={device}")

    S = torch.as_tensor(d["S"], device=device, dtype=dtype)
    ref49 = torch.as_tensor(d["v49"], device=device, dtype=torch.float32)
    health = torch.as_tensor(
        np.stack([d["info"][:, 9], d["info"][:, 10]], 1), device=device, dtype=dtype)
    track = torch.as_tensor(
        np.stack([d["info"][:, 7], d["info"][:, 8]], 1), device=device, dtype=dtype)
    oc = torch.as_tensor(d["outcome"], device=device)
    act = torch.as_tensor(d["action"], device=device)

    fails = 0

    # --- 1. 교전 기하 --------------------------------------------------------
    # 보상이 읽는 것은 거리와 두 ATA 뿐이다 (`reward_t.geometry` = `combat.look_batch`).
    # 진실값은 **원본 `look()` 을 같은 S 로 돌린 값**이다 -- A2 는 `look(그, 나).ata`.
    import math
    ref_infos = _look_ref(d["S"], d["info"][:, 9:11], d["info"][:, 7:9],
                          d["outcome"])
    got = GR.geometry(S)
    print("\n[1] 교전 기하 (보상이 읽는 것)")
    print(f"    {'필드':<12} {'vs 원본 look(S)':>18}")
    for k, key, ref in (
            ("range [m]", "range", [i["range"] for i in ref_infos]),
            ("A1 [deg]", "a1", [math.degrees(i["ata"]) for i in ref_infos]),
            ("A2 [deg]", "a2", [math.degrees(i["opp_ata"]) for i in ref_infos])):
        mine = got[key].double()
        pure = torch.as_tensor(ref, device=device, dtype=torch.float64)
        e1 = (mine - pure).abs().max().item()
        scale = max(1e-12, pure.abs().max().item())
        rtol = 1e-12 if dtype == torch.float64 else 1e-6
        flag = "" if e1 / scale < rtol else "   <-- 불일치"
        print(f"    {k:<12} {e1:>18.3e}{flag}")
        fails += e1 / scale >= rtol

    # --- 2. 49 채널 (테이프 재생, 비동기 리셋 포함) -------------------------
    idx, rst = _tape(d, lanes, steps)
    ti = torch.as_tensor(idx, device=device)
    tr = torch.as_tensor(rst, device=device)
    st = GO.BatchState(lanes, dt=0.05, t_max=200.0, device=device, dtype=dtype)
    st.reset()
    err = torch.zeros(GO.DIM, device=device)
    for t in range(steps):
        i = ti[:, t]
        st.reset(tr[:, t])
        v = st(S[i])
        err = torch.maximum(err, (v - ref49[i]).abs().max(dim=0).values)
        a = act[i]
        st.note_action(a, mask=a >= 0)
    print(f"\n[2] 관측 49 채널 -- 레인 {lanes} x {steps} 스텝 "
          f"({lanes * steps} 대조), 판 경계 {int(rst.sum())} 회")
    print(f"    {'#':>3} {'채널':<18} 최대절대오차")
    worst = 0.0
    for c in range(GO.DIM):
        e = err[c].item()
        worst = max(worst, e)
        flag = "" if e <= 1e-6 else "   <-- 불일치"
        print(f"    {c:>3} {GO.NAMES[c]:<18} {e:.3e}{flag}")
        fails += e > 1e-6
    print(f"    전체 최대 {worst:.3e}")

    # --- 3. 보상 항 (같은 테이프) ------------------------------------------
    # 진실값은 **원본 `TERMS` 를, 원본 `look()` 이 같은 S 에서 만든 info 로** 부른
    # 값이다.  환경 info 를 쓰면 서버 패킷 float32 양자화가 섞여 구현 오차와
    # 구분이 안 된다 (아래 `양자화` 열이 그 크기다).
    import my_reward as R
    infos = ref_infos
    env_infos = _infos(d)
    ref_raw, ok = _ref_raw_terms(infos, d["reset"])
    env_raw, _ = _ref_raw_terms(env_infos, d["reset"])
    quant = np.abs(ref_raw - env_raw)[ok].max(axis=0)
    ref_raw_t = torch.as_tensor(ref_raw, device=device, dtype=torch.float64)
    ok_t = torch.as_tensor(ok, device=device)
    rw = GR.BatchReward(lanes, device=device, dtype=dtype)
    rw.reset()
    wv = torch.as_tensor([rw.w[n] for n in GR.TERM_NAMES], device=device,
                         dtype=torch.float64)
    terr = torch.zeros(len(GR.TERM_NAMES), device=device, dtype=torch.float64)
    tot_err = 0.0
    seen = 0
    for t in range(steps):
        i = ti[:, t]
        m = tr[:, t]
        _, raws = rw.step(S[i], health[i], track[i], oc[i], raw=True)
        total = sum(raws[n].double() * rw.w[n] for n in GR.TERM_NAMES)
        # 리셋 줄(스폰 상태)은 실제 파이프라인에서 step 되지 않는다 -- 그 레인의
        # prev 를 버려서 다음 줄(판 첫 스텝)이 0 이 되게 한다 (`vec` 의 `prime(mask)`).
        rw.reset(m)
        live = ok_t[i] & ~m
        if not bool(live.any()):
            continue
        seen += int(live.sum().item())
        for j, n in enumerate(GR.TERM_NAMES):
            e = ((raws[n].double() - ref_raw_t[i, j]).abs() * live).max()
            terr[j] = torch.maximum(terr[j], e)
        ref_tot = (ref_raw_t[i] * wv).sum(1)
        tot_err = max(tot_err,
                      float(((total.double() - ref_tot).abs() * live).max()))
    print(f"\n[3] 보상 항 -- {seen} 대조 (판 첫 스텝 포함 -- 그때는 전부 0).  가중치 곱하기 전 값.")
    print(f"    {'항':<16} {'가중치':>9}  {'vs 원본 TERMS(같은 S)':>22}"
          f"  {'서버 float32 양자화':>20}")
    # float32 는 포텐셜이 ~3e4 m 눈금이고, ATA 가 0/180 도 근처면 acos 의 조건수가 나빠
    # 각이 1e-4 rad 대로 틀린다 -- 곱하기 전 포텐셜에서 1 m 안쪽 (보상으로는 1.5e-4 안쪽).
    tol = 1e-9 if dtype == torch.float64 else 1.0
    for j, n in enumerate(GR.TERM_NAMES):
        e = terr[j].item()
        flag = "" if e <= tol else "   <-- 불일치"
        print(f"    {n:<16} {rw.w.get(n, 0.0):>9.4g}  {e:>22.3e}"
              f"  {quant[j]:>20.3e}{flag}")
        fails += e > tol
    print(f"    가중합(= 한 스텝 보상) 최대오차 {tot_err:.3e}")
    fails += tot_err > tol

    # --- 4. 판 결과 5 갈래 (합성) -------------------------------------------
    # 끝난 스텝(격추/피격/동시/시간초과)은 다음 포텐셜이 0 이다 -- 같은 두 상태에
    # 판정 코드만 바꿔 넣어 원본과 대조한다.
    print("\n[4] 판 결과 5 갈래 (진행중/kill/died/mutual/timeout) -- 합성 대조")
    rng = np.random.default_rng(3)
    pick = rng.choice(np.flatnonzero(ok), size=400, replace=False)
    worst4 = {n: 0.0 for n in GR.TERM_NAMES}
    for code, name in enumerate(GR.OUTCOMES):       # 엔진 코드 순서
        rw2 = GR.BatchReward(len(pick), device=device, dtype=dtype)
        ii = torch.as_tensor(pick, device=device)
        run = torch.full((len(pick),), GR.NONE, device=device)
        rw2.reset()
        rw2.step(S[ii - 1], health[ii - 1], track[ii - 1], run)
        _, raws = rw2.step(S[ii], health[ii], track[ii],
                           torch.full((len(pick),), code, device=device), raw=True)
        for j, n in enumerate(GR.TERM_NAMES):
            ref = np.empty(len(pick))
            for a, i in enumerate(pick):
                info = dict(infos[i])
                info.pop("outcome", None)
                if name:
                    info["outcome"] = name
                ref[a] = float(R.TERMS[n](info, infos[i - 1]))
            e = float((raws[n].double().cpu().numpy() - ref).__abs__().max())
            worst4[n] = max(worst4[n], e)
    for n in GR.TERM_NAMES:
        flag = "" if worst4[n] <= tol else "   <-- 불일치"
        print(f"    {n:<16} {worst4[n]:.3e}{flag}")
        fails += worst4[n] > tol

    # --- 5. 위치 점프 자동 리셋 --------------------------------------------
    print("\n[5] 판 경계에서 reset() 을 안 부르고 위치 점프 감지에만 맡기기")
    st2 = GO.BatchState(lanes, dt=0.05, t_max=200.0, device=device, dtype=dtype)
    st2.reset()
    e2 = 0.0
    hits = 0
    for t in range(steps):
        i = ti[:, t]
        v = st2(S[i])                        # reset() 을 부르지 않는다
        hits += int(st2.new_episode.sum().item())
        e2 = max(e2, (v - ref49[i]).abs().max().item())
        a = act[i]
        st2.note_action(a, mask=a >= 0)
    miss = int(rst[:, 1:].sum())             # t=0 은 첫 판이라 점프가 아니다
    print(f"    자동 감지 {hits} 회 / 실제 판 경계 {miss} 회, 최대오차 {e2:.3e}")
    fails += e2 > 1e-6 or hits != miss

    print(f"\n=== {'통과' if fails == 0 else f'실패 {fails} 건'} ===")
    return fails


# ---------------------------------------------------------------- 속도

def bench(device, dtype, sizes=(1024, 4096), iters: int = 50) -> None:
    print(f"\n[속도] device={device} dtype={str(dtype).split('.')[-1]}")
    for B in sizes:
        S = torch.randn(B, 2, 9, device=device, dtype=dtype)
        S[:, :, 0] *= 2000.0
        S[:, :, 1] *= 2000.0
        S[:, :, 2] = 6000.0
        S[:, :, 6:9] *= 200.0
        h = torch.ones(B, 2, device=device, dtype=dtype)
        tk = torch.zeros(B, 2, device=device, dtype=dtype)
        o = torch.zeros(B, device=device, dtype=torch.int64)
        a = torch.randint(0, 9, (B,), device=device)
        st = GO.BatchState(B, device=device, dtype=dtype)
        rw = GR.BatchReward(B, device=device, dtype=dtype)
        st.reset(); rw.reset()

        def run(n):
            for _ in range(n):
                st(S)
                st.note_action(a)
                rw.step(S, h, tk, o)
        run(5)
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        run(iters)
        if device == "cuda":
            torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / iters
        # 관측만 / 보상만 따로
        def run1(fn, n):
            for _ in range(n):
                fn()
        for label, fn in (("관측", lambda: st(S)),
                          ("보상", lambda: rw.step(S, h, tk, o))):
            run1(fn, 5)
            if device == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            run1(fn, iters)
            if device == "cuda":
                torch.cuda.synchronize()
            e = (time.perf_counter() - t1) / iters
            print(f"    B={B:<5} {label} {e * 1e3:8.3f} ms  "
                  f"({e / B * 1e6:7.3f} us/판)")
        print(f"    B={B:<5} 합계 {dt * 1e3:8.3f} ms  ({dt / B * 1e6:7.3f} us/판)")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dtype", default="float64", choices=("float64", "float32"))
    p.add_argument("--device", default="cpu")
    p.add_argument("--lanes", type=int, default=8)
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--bench", action="store_true")
    p.add_argument("--no-verify", action="store_true")
    a = p.parse_args()
    dt = torch.float64 if a.dtype == "float64" else torch.float32
    code = 0
    if not a.no_verify:
        code = verify(dt, a.device, a.lanes, a.steps)
    if a.bench:
        bench("cpu", torch.float32)
        if torch.cuda.is_available():
            bench("cuda", torch.float32)
    sys.exit(1 if code else 0)


if __name__ == "__main__":
    main()
