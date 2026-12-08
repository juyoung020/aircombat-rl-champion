"""보상의 CPU 원본(`my_reward`)과 GPU 배치판(`gpu/reward_t`)이 **같은 값**을 내는가.

    python test/test_reward.py              # cpu (+ cuda 가 있으면 cuda 도)

1. 상수 · 포텐셜 모양      경계 연속, `Phi_geom(R_OUT) = 0`, 엔진 쪽 사본(WEZ · g)
2. 무작위 상태            거리 0 ~ 12 km (구간 셋 + 거리 0), 무작위 자세·속도·체력·판정.
                         CPU 는 원본 `look()` 이 같은 S 에서 만든 info 로 부른다.
                         float64, **보상(가중치 곱한 항)** 오차 <= 1e-9.  곱하기 전 포텐셜은
                         m 눈금(~3e4)이라 절대오차가 1e-9 대까지 나온다 -- 같이 적는다
3. 실제 판               GPU 엔진 ace 대 ace · random 대 ace 롤아웃을 `vec` 과 같은 순서
                         (step -> prime(mask=done))로 다시 돌려 CPU 와 대조.  float64 <= 1e-9.
                         그리고 엄밀한 PBRS 의 성질: 한 판의 할인 포텐셜 합이
                         `gamma^(T-1) Phi(s_T) - Phi(s_1)` (격추·피격·동시는 Phi(s_T) = 0)
4. 가중치                 합계 = sum w x 항, 성향 배수(`league.PROFILES`), 핫리로드 --
                         제자리 대입(주소 불변), 모르는 이름 -> ValueError, 그래프 재생에 반영
"""
from __future__ import annotations

import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "gpu"))

import my_reward as R  # noqa: E402
from gpu import combat as C  # noqa: E402
from gpu import reward_t as GR  # noqa: E402

TOL = 1e-9
W = R.read_weights()[0]
WV = np.array([W[n] for n in GR.TERM_NAMES])
GAMMA = R._gamma()


def _look_infos(S, health, outcome) -> list[dict]:
    """원본 `wvr/engagement.look` 을 같은 S 로 불러 보상이 읽는 info 를 만든다."""
    from aircombat_gym.wvr.engagement import look
    from aircombat_gym.wvr.envs.base import _Kin
    out = []
    for i in range(len(S)):
        k = [_Kin(*(float(S[i, s, j]) for j in (0, 1, 2)),
                  float(S[i, s, 5]), float(S[i, s, 4]),
                  *(float(S[i, s, j]) for j in (6, 7, 8))) for s in (0, 1)]
        e = look(k[0], k[1], 30.0)
        h0, h1 = float(S[i, 0, 2]), float(S[i, 1, 2])
        d = dict(range=e.r, ata=e.ata, aa=e.aa,
                 own_speed=math.dist(S[i, 0, 6:9], (0, 0, 0)) / R.KT,
                 opp_speed=math.dist(S[i, 1, 6:9], (0, 0, 0)) / R.KT,
                 own_alt=h0 / R.FT, alt_diff=(h1 - h0) / R.FT,
                 own_health=float(health[i, 0]), opp_health=float(health[i, 1]))
        name = GR.OUTCOMES[int(outcome[i])]
        if name:
            d["outcome"] = name
        out.append(d)
    return out


def _report(dev, what, err, tot=None) -> int:
    """곱하기 전 오차 `err` -> 보상(가중치 곱한 항) 오차로 판정."""
    werr = err * np.abs(WV)
    ok = bool((werr <= TOL).all()) and (tot is None or tot <= TOL)
    raw = "  ".join(f"{nm} {e:.1e}" for nm, e in zip(GR.TERM_NAMES, err))
    wl = "  ".join(f"{nm} {e:.1e}" for nm, e in zip(GR.TERM_NAMES, werr))
    print(f"    {dev:4s} {what}\n           곱하기 전  {raw}\n           보상       {wl}"
          + (f"  합계 {tot:.1e}" if tot is not None else "")
          + f"   {'통과' if ok else '**실패**'}")
    return int(not ok)


def _cpu_terms(info, prev) -> np.ndarray:
    return np.array([R.TERMS[n](info, prev) for n in GR.TERM_NAMES])


# ---------------------------------------------------------------- 1

def check_shape() -> int:
    print("[1] 상수 · 포텐셜 모양")
    bad = 0
    GR.assert_in_sync()
    ri, ro = R.POT_R_IN_M, R.POT_R_OUT_M
    print(f"    R_IN {ri:g} m (WEZ 최소) · R_OUT {ro:g} m (3.75 x WEZ 최대) · 조준 가중 {R.AIM_W}")
    bad += (ri, ro) != (150.0, 5625.0)
    worst = 0.0
    for a1, a2 in ((0, 0), (0, 90), (90, 0), (180, 0), (30, 170)):
        for r0 in (ri, ro):
            lo, hi = R.phi_geom(r0 - 1e-7, a1, a2), R.phi_geom(r0 + 1e-7, a1, a2)
            worst = max(worst, abs(hi - lo))
    z = R.phi_geom(ro, 0, 90)
    print(f"    경계 연속 (1e-7 m 양쪽 차) 최대 {worst:.2e} · Phi_geom(R_OUT) = {z:g}")
    bad += worst > 1e-5 or z != 0.0
    def first(d_ft, a1, a2):                     # claude_code/my_reward.py _shaping_potential
        if d_ft <= 500.0:
            b = d_ft + 14000.0
            return b * (90 - a1) / 90 * 2.5 - b * (90 - a2) / 90 * 2.5 + 999500.0
        if d_ft <= 15000.0:
            b = 15000.0 - d_ft
            return b + b * (90 - a1) / 90 * 2.5 - b * (90 - a2) / 90 * 2.5 + 985000.0
        return 1000000.0 - d_ft
    # 우리 식에 그쪽 경계(500 / 15,000 ft)를 넣으면 그쪽 식에서 오프셋 985,000 을 뺀 것과 같다
    rng = np.random.default_rng(0)
    e1 = 0.0
    try:
        R.POT_R_IN_M, R.POT_R_OUT_M = 500.0, 15000.0
        for _ in range(4000):
            d, a1, a2 = rng.uniform(0, 25000), rng.uniform(0, 180), rng.uniform(0, 180)
            e1 = max(e1, abs(R.phi_geom(d, a1, a2) - (first(d, a1, a2) - 985000.0)))
    finally:
        R.POT_R_IN_M, R.POT_R_OUT_M = ri, ro
    print(f"    그쪽 경계를 넣으면  `_shaping_potential` - 985,000 과 최대 차 {e1:.2e}")
    bad += e1 > 1e-6
    print("    " + ("통과" if not bad else "**실패**"))
    return bad


# ---------------------------------------------------------------- 2

def _random_S(n, rng):
    """거리 0 ~ 12 km (세 구간이 다 나오게), 무작위 자세 · 속도 · 고도."""
    S = np.zeros((n, 2, 9))
    r = np.concatenate([rng.uniform(0, 150, n // 4), rng.uniform(150, 5625, n // 4),
                        rng.uniform(5625, 12000, n // 4),
                        rng.uniform(0, 12000, n - 3 * (n // 4))])
    rng.shuffle(r)
    u = rng.normal(size=(n, 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    S[:, 0, 0:3] = rng.uniform(-2e4, 2e4, (n, 3)) * np.array([1, 1, 0]) + np.array([0, 0, 6000])
    S[:, 0, 2] = rng.uniform(1500, 9000, n)
    S[:, 1, 0:3] = S[:, 0, 0:3] + u * r[:, None]
    S[: 3, 1, 0:3] = S[: 3, 0, 0:3]               # 거리 0 (퇴화) 셋
    for s in (0, 1):
        S[:, s, 3] = rng.uniform(-math.pi, math.pi, n)            # phi
        S[:, s, 4] = rng.uniform(-1.2, 1.2, n)                    # theta
        S[:, s, 5] = rng.uniform(-math.pi, math.pi, n)            # psi
        v = rng.normal(size=(n, 3))
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        S[:, s, 6:9] = v * rng.uniform(100, 350, (n, 1))
    return S


def check_random(devices) -> int:
    print("\n[2] 무작위 상태 -- CPU 원본 vs GPU 배치판 (float64)")
    rng = np.random.default_rng(7)
    n, T = 256, 10
    Ss = [_random_S(n, rng) for _ in range(T)]
    # 체력은 줄기만 한다 (0 에서 잘림) -- 한 번에 크게 깎는 판(격추 스텝)도 섞는다
    h = np.ones((n, 2))
    hs, ocs = [], []
    for t in range(T):
        h = np.clip(h - rng.choice([0.0, 0.0165, 0.4, 1.0], size=(n, 2),
                                   p=[0.5, 0.3, 0.15, 0.05]), 0.0, 1.0)
        hs.append(h.copy())
        ocs.append(rng.integers(0, 5, n))
    resets = [rng.random(n) < 0.15 for _ in range(T)]
    infos = [_look_infos(Ss[t], hs[t], ocs[t]) for t in range(T)]
    ref = np.zeros((T, n, len(GR.TERM_NAMES)))
    for i in range(n):
        prev = None
        for t in range(T):
            ref[t, i] = _cpu_terms(infos[t][i], prev)
            prev = None if resets[t][i] else infos[t][i]
    bad = 0
    for dev in devices:
        rw = GR.BatchReward(n, device=dev, dtype=torch.float64)
        rw.reset()
        err = np.zeros(len(GR.TERM_NAMES))
        for t in range(T):
            _, raw = rw.step(torch.as_tensor(Ss[t]), torch.as_tensor(hs[t]), None,
                             torch.as_tensor(ocs[t]), raw=True)
            for j, nm in enumerate(GR.TERM_NAMES):
                err[j] = max(err[j], float(np.abs(raw[nm].cpu().numpy() - ref[t, :, j]).max()))
            rw.prime(mask=torch.as_tensor(resets[t], device=dev))
        bad += _report(dev, f"{n} x {T} 스텝", err)
    nz = (np.abs(ref) > 0).mean(axis=(0, 1))
    print("    항이 0 이 아닌 비율: " + "  ".join(f"{nm} {v:.0%}" for nm, v in zip(GR.TERM_NAMES, nz)))
    bad += bool((nz == 0).any())
    return bad


# ---------------------------------------------------------------- 3

def _rollout(mode: str, B: int, T: int, seed: int, t_max: float = C.T_MAX_S):
    """GPU 엔진 롤아웃 (float32).  보상 입력(S_final, health, outcome, done) 을 스텝마다 모은다."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)
    eng = C.BatchEngine(B, device=dev, seed=seed, auto_reset=True, t_max=t_max)
    eng.reset(seed=seed)
    g = torch.Generator(device=dev).manual_seed(seed)
    rec = {k: [] for k in ("S", "h", "oc", "done")}
    for _ in range(T):
        a = C.ace_deltas(eng.S)
        if mode == "random":
            idx = torch.randint(0, 9, (B,), device=dev, generator=g)
            dpsi, dv = C.decode_action(idx)
            a[:, 0, 0], a[:, 0, 1], a[:, 0, 2] = dpsi, dv, 0.0
        _, info = eng.step(None, a)
        rec["S"].append(info["S_final"].double().cpu().numpy())
        rec["h"].append(info["health"].double().cpu().numpy())
        rec["oc"].append(info["outcome"].cpu().numpy())
        rec["done"].append(info["done"].cpu().numpy())
    return {k: np.stack(v) for k, v in rec.items()}


def check_rollouts(devices) -> int:
    print("\n[3] 실제 판 -- GPU 엔진 롤아웃을 vec 순서로 다시 돌려 대조 (float64)")
    bad = 0
    # 셋째 줄은 제한시간을 30 초로 줄여 **시간초과(잘림)** 판을 만든다 -- Phi(s_T) 가 남는 경우
    for mode, B, T, tm in (("ace", 24, 1600, C.T_MAX_S), ("random", 24, 1000, C.T_MAX_S),
                           ("ace", 24, 700, 30.0)):
        d = _rollout(mode, B, T, seed=3, t_max=tm)
        n_end = int(d["done"].sum())
        kinds = {GR.OUTCOMES[c] or "?": int((d["oc"][d["done"]] == c).sum()) for c in range(1, 5)}
        # CPU 원본: 레인마다 판 첫 스텝 prev = None
        ref = np.zeros((T, B, len(GR.TERM_NAMES)))
        for i in range(B):
            infos = _look_infos(d["S"][:, i], d["h"][:, i], d["oc"][:, i])
            prev = None
            for t in range(T):
                ref[t, i] = _cpu_terms(infos[t], prev)
                prev = None if d["done"][t, i] else infos[t]
        for dev in devices:
            rw = GR.BatchReward(B, device=dev, dtype=torch.float64)
            rw.reset()
            err = np.zeros(len(GR.TERM_NAMES))
            got = np.zeros_like(ref)
            for t in range(T):
                _, raw = rw.step(torch.as_tensor(d["S"][t]), torch.as_tensor(d["h"][t]), None,
                                 torch.as_tensor(d["oc"][t]), raw=True)
                for j, nm in enumerate(GR.TERM_NAMES):
                    got[t, :, j] = raw[nm].cpu().numpy()
                rw.prime(mask=torch.as_tensor(d["done"][t], device=dev))
            err = np.abs(got - ref).max(axis=(0, 1))
            tot = float(np.abs((got - ref) @ WV).max())
            print(f"    {mode:6s} {B} x {T} 스텝, 끝난 판 {n_end} {kinds}")
            bad += _report(dev, "", err, tot)
        # 엄밀한 PBRS: 끝난 판마다 sum_{t>=2} gamma^(t-2) F_t = gamma^(T-1) Phi_T - Phi_1
        worst, n_ep = 0.0, 0
        for i in range(B):
            infos = _look_infos(d["S"][:, i], d["h"][:, i], d["oc"][:, i])
            start = 0
            for t in range(T):
                if not d["done"][t, i]:
                    continue
                for j, key in ((2, R.phi_geom_of), (3, R.phi_energy_of)):
                    F = ref[start:t + 1, i, j]
                    disc = sum(GAMMA ** (k - 1) * F[k] for k in range(1, len(F)))
                    phiT = 0.0 if infos[t].get("outcome") in R._ENDED else key(infos[t])
                    want = GAMMA ** (len(F) - 1) * phiT - key(infos[start])
                    worst = max(worst, abs(disc - want) / max(1.0, abs(want)))
                n_ep += 1
                start = t + 1
        print(f"    {mode:6s} PBRS 텔레스코핑 (끝난 판 {n_ep} 개): 상대오차 최대 {worst:.1e}")
        bad += worst > 1e-9 or n_ep == 0
    return bad


# ---------------------------------------------------------------- 4

def check_weights(devices) -> int:
    print("\n[4] 가중치 -- 합계 · 성향 배수 · 핫리로드")
    import league as L
    bad = 0
    rng = np.random.default_rng(11)
    n = 64
    S = [torch.as_tensor(_random_S(n, rng)) for _ in range(3)]
    h = [torch.ones(n, 2, dtype=torch.float64) * v for v in (1.0, 0.9, 0.5)]
    oc = torch.zeros(n, dtype=torch.int64)
    w = R.read_weights()[0]
    for dev in devices:
        rw = GR.BatchReward(n, device=dev, dtype=torch.float64, weights=w)
        rr = GR.BatchReward(n, device=dev, dtype=torch.float64, weights=w)
        rw.reset(), rr.reset()
        e = 0.0
        for t in range(3):
            tot, tw = rw.step(S[t], h[t], None, oc)
            _, raw = rr.step(S[t], h[t], None, oc, raw=True)
            want = sum(raw[k] * w[k] for k in GR.TERM_NAMES)
            e = max(e, float((tot - want).abs().max()),
                    max(float((tw[k] - raw[k] * w[k]).abs().max()) for k in GR.TERM_NAMES))
        print(f"    {dev:4s} 합계 = sum w x 항: 최대차 {e:.1e}")
        bad += e > 1e-12
    # 성향: 기준선 x 배수
    want = {"mirror_a": {}, "mirror_b": {},
            "aggro": dict(damage_taken=0.5, potential_geom=2.0, potential_energy=2.0),
            "cautious": dict(damage_taken=2.0)}
    ok = tuple(L.EXPLOITER_PROFILES) == tuple(want)
    for nm, mult in want.items():
        pw = L.profile_weights(nm)
        ok &= all(abs(pw[k] - L.BASE[k] * mult.get(k, 1.0)) < 1e-15 for k in GR.TERM_NAMES)
    print(f"    성향 {L.EXPLOITER_PROFILES}: 기준선 x 배수 {'맞다' if ok else '**틀렸다**'}")
    bad += not ok

    # 핫리로드 -- 진짜 파일은 안 건드린다 (돌고 있는 학습이 읽는다).  임시 파일로 바꿔 친다.
    tmp = Path(tempfile.mkdtemp(prefix="rw_hot_"))
    conf, exp = tmp / "my_reward.yaml", tmp / "my_exploiters.yaml"
    old_conf, old_exp = R.CONF_FILES, L.EXP_REWARD_FILE
    try:
        conf.write_text("damage_dealt: 10\ndamage_taken: 10\npotential_geom: 1.5e-4\n"
                        "potential_energy: 2.85e-4\n", encoding="utf-8")
        exp.write_text("{}\n", encoding="utf-8")
        R.CONF_FILES, L.EXP_REWARD_FILE = (conf, tmp / "none.json"), exp
        dev = devices[-1]
        B = 48
        spans = [("mirror_a", 16, 24), ("mirror_b", 24, 32), ("aggro", 32, 40),
                 ("cautious", 40, 48)]
        base = GR.BatchReward(B, device=dev, dtype=torch.float32)
        br = L.BlendedReward(base, spans, B, device=dev)
        ptr = {k: v.data_ptr() for k, v in br.w.items()}
        br.refresh()                                 # 첫 호출은 기준만 잡는다
        base.refresh()
        v0 = {k: v.clone() for k, v in br.w.items()}
        ok0 = (float(v0["damage_taken"][0]) == 10.0 and float(v0["damage_taken"][36]) == 5.0
               and float(v0["damage_taken"][44]) == 20.0
               and abs(float(v0["potential_geom"][36]) - 3e-4) < 1e-9)
        import os
        import time as _t
        _t.sleep(0.05)
        exp.write_text("cautious:\n  damage_taken: 30.0\n", encoding="utf-8")
        conf.write_text("damage_dealt: 10\ndamage_taken: 12\npotential_geom: 1.5e-4\n"
                        "potential_energy: 0.0\n", encoding="utf-8")
        os.utime(conf, None)
        ch = br.refresh()
        ok1 = (float(br.w["damage_taken"][0]) == 12.0 and float(br.w["damage_taken"][36]) == 6.0
               and float(br.w["damage_taken"][44]) == 30.0
               and float(br.w["potential_energy"][20]) == 0.0
               and all(v.data_ptr() == ptr[k] for k, v in br.w.items()) and bool(ch))
        _t.sleep(0.05)
        exp.write_text("cautious:\n  damage_takn: 1.0\n", encoding="utf-8")
        try:
            br.refresh()
            ok2 = False
        except ValueError:
            ok2 = float(br.w["damage_taken"][44]) == 30.0       # 이전 값 유지
        _t.sleep(0.05)
        exp.write_text("{}\n", encoding="utf-8")
        conf.write_text("damage_dealt: 10\ndamage_taken: 10\nbogus: 1\n", encoding="utf-8")
        try:
            base.refresh()
            ok3 = False
        except ValueError:
            ok3 = True
        print(f"    BlendedReward 성향 채움 {'맞다' if ok0 else '**틀렸다**'} · "
              f"갱신(제자리, 주소 불변) {'맞다' if ok1 else '**틀렸다**'} {ch[:3]}...")
        print(f"    모르는 이름 -> ValueError, 이전 가중치 유지: 착취자 파일 "
              f"{'맞다' if ok2 else '**틀렸다**'} · 기준선 파일 {'맞다' if ok3 else '**틀렸다**'}")
        bad += not (ok0 and ok1 and ok2 and ok3)
        # 그래프 재생이 바뀐 가중치를 읽는가
        if dev == "cuda":
            rw = GR.BatchReward(B, device=dev, dtype=torch.float32,
                                weights=dict(damage_dealt=10.0, damage_taken=10.0,
                                             potential_geom=1e-4, potential_energy=1e-4))
            Sg = torch.as_tensor(_random_S(B, rng), device=dev, dtype=torch.float32)
            hg = torch.full((B, 2), 0.5, device=dev)
            og = torch.zeros(B, dtype=torch.int64, device=dev)
            rw.reset()
            rw.step(Sg, hg, None, og)
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(2):
                    rw.step(Sg, hg, None, og)
            torch.cuda.current_stream().wait_stream(s)
            gr = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gr):
                out, _ = rw.step(Sg, hg, None, og)
            gr.replay()
            a = out.clone()
            rw.set_weights(dict(damage_dealt=10.0, damage_taken=10.0,
                                potential_geom=3e-4, potential_energy=0.0))
            gr.replay()
            b = out.clone()
            rw2 = GR.BatchReward(B, device=dev, dtype=torch.float32,
                                 weights=dict(damage_dealt=10.0, damage_taken=10.0,
                                              potential_geom=3e-4, potential_energy=0.0))
            rw2.reset()
            rw2.step(Sg, hg, None, og)
            c, _ = rw2.step(Sg, hg, None, og)
            okg = (not torch.equal(a, b)) and torch.allclose(b, c, rtol=1e-6, atol=1e-7)
            print(f"    CUDA 그래프: set_weights 뒤 재생이 새 가중치를 쓴다 "
                  f"{'맞다' if okg else '**틀렸다**'} (재캡처 없음)")
            bad += not okg
    finally:
        R.CONF_FILES, L.EXP_REWARD_FILE = old_conf, old_exp
        for f in tmp.iterdir():
            f.unlink()
        tmp.rmdir()
    return bad


def main() -> int:
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    bad = check_shape()
    bad += check_random(devices)
    bad += check_rollouts(devices)
    bad += check_weights(devices)
    print(f"\n=== {'통과' if not bad else f'실패 {bad} 건'} ===")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
