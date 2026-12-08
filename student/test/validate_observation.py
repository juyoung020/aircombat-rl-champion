"""관측을 실제 JSBSim 비행모델에 물려 검증한다.

    python test/validate_observation.py            # 관측 v1 (49 채널)
    python test/validate_observation.py --obs 2    # 관측 v2 (343 채널)
    python test/validate_observation.py --obs 3    # 관측 v3 (389 채널, v2 검사를 v3 모듈로)

v2 는 기하(거리·ATA·AA·거리 변화율)를 환경 값에, **재구성한 body 각속도와 G 미터를 시뮬의
진짜 `p, q, r` · `nx, ny, nz`** 에 대 본다 (관측은 그 여섯을 못 읽는다 -- 서버에서 0 이다).
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import gymnasium as gym
import aircombat_gym.wvr.envs
from aircombat_gym.core.aircraft import DECISION_HZ
from aircombat_gym.wvr import obs as O
from aircombat_gym.wvr.baselines import Ace
from stable_baselines3.common.vec_env import DummyVecEnv

from my_observation import NAMES, OMEGA_REF_DEG_S, State, _angle_to, nose_ned

#: ATA 대조를 걸러 볼 거리 띠 [m].  500 ft ~ 3,000 ft 이고, **환경의 WEZ 가 아니다** --
#: 환경은 `engagement.WEZ_R_MIN/MAX` = 150 ~ 1,500 m 이고 `my_observation` 도 그 값을 쓴다.
#: 여기 띠는 그 안쪽의 근접 구간을 따로 보려고 좁혀 둔 것이라, 아래 출력의 "WEZ 사거리"
#: 줄은 1,500 m 까지의 표본을 다 세지 않는다.  🔴 판정 자체(`test_wez_*`)는
#: `my_observation.WEZ_R_MIN_M/MAX_M` 로 하므로 이 값과 무관하다.
WEZ_LO, WEZ_HI = 152.4, 914.4
DT = 1.0 / DECISION_HZ


def collect(episodes: int, seed0: int = 0):
    env = gym.make("AirCombat/Circular-v0")
    rng = np.random.default_rng(seed0)
    vals, rng_, ata_, aa_, rate_, turn_ = [], [], [], [], [], []
    n_nan = 0

    for ep in range(episodes):
        raw, info = env.reset(seed=seed0 + ep)
        # Ace 만 돌리면 우리가 피탄되는 판이 안 나와 hp_own 이 상수로 남는다.
        # 무작위는 30판 중 5판꼴로 표적의 총에 걸리므로 2/3 을 무작위로 돌린다.
        bot = Ace() if ep % 3 == 0 else None
        if bot:
            bot.reset()
        st = State(DT)
        prev_psi = None
        while True:
            d = O.unpack(raw)
            v = st(raw)
            vals.append(v)
            n_nan += int(np.count_nonzero(~np.isfinite(v)))

            own, opp = st._plane(d, "own"), st._plane(d, "opp")
            g = st._geometry(own, opp)
            rng_.append((g["r"], info["range"]))
            # 환경의 ATA 는 정규화 안 된 근사 기수(cos theta 누락, engagement.py:131)
            # 로 잰다.  관측 채널은 참 기수를 쓰므로 값이 다르다 -- 정의가 다른 둘을
            # 비교하면 안 되므로, 여기서는 환경과 같은 기수로 다시 재서 대조한다.
            dp = opp[0] - own[0]
            ata_.append((math.degrees(_angle_to(dp, nose_ned(own[1]))),
                         math.degrees(info["ata"])))
            aa_.append((math.degrees(_angle_to(-dp, nose_ned(opp[1]))),
                        math.degrees(info["aa"])))
            rate_.append((g["closure_ms"], info["range_rate"]))

            psi = d["opp_psi"]
            if prev_psi is not None:
                dpsi = (psi - prev_psi + math.pi) % (2 * math.pi) - math.pi
                turn_.append((st.opp_turn, math.degrees(dpsi) / DT))
            prev_psi = psi

            act = (env.unwrapped.encode_action(bot.act(info, raw)) if bot
                   else int(rng.integers(env.action_space.n)))
            raw, _, term, trunc, info = env.step(act)
            if term or trunc:
                break

    return (np.array(vals), n_nan, np.array(rng_), np.array(ata_),
            np.array(aa_), np.array(rate_), np.array(turn_))


def check_geometry(episodes: int) -> bool:
    a, n_nan, rng_, ata_, aa_, rate_, turn_ = collect(episodes)
    ok = n_nan == 0

    print(f"=== 1. 기하 -- {episodes} 에피소드 / {len(a):,} 스텝 ===\n")
    print(f"비유한 값: {n_nan}")
    lo, hi = float(a.min()), float(a.max())
    in_range = lo >= -1.0 - 1e-6 and hi <= 1.0 + 1e-6
    ok &= in_range
    print(f"전체 범위: [{lo:.4f}, {hi:.4f}]  {'OK' if in_range else '범위 이탈!'}\n")


    print(f"{'채널':<16}{'min':>8}{'max':>8}{'mean':>8}{'std':>8}{'포화%':>7}   진단")
    weak, dead = [], []
    for i, n in enumerate(NAMES):
        c = a[:, i]
        sat = 100.0 * float(np.mean(np.abs(c) > 0.99))
        note = ("상수 -- 정보 없음" if c.std() < 1e-6 else
                "std 낮음 -- 흐리게 보임" if c.std() < 0.05 else
                "대부분 포화 -- 사실상 이진" if sat > 60.0 else "")
        if note:
            weak.append(n)
        if c.std() < 1e-6 and n not in SCENARIO_CONST:
            dead.append(n)
        print(f"{n:<16}{c.min():8.3f}{c.max():8.3f}{c.mean():8.3f}"
              f"{c.std():8.3f}{sat:7.1f}   {note}")
    if weak:
        print()
        print("  주의 " + str(len(weak)) + "개: " + ", ".join(weak))
    if dead:
        ok = False
        print("  상수 채널은 정보가 없다 -- 실패: " + ", ".join(dead))

    r = rng_[:, 0]
    m = (r >= WEZ_LO) & (r <= WEZ_HI)
    print(f"\n=== WEZ 사거리({WEZ_LO:.0f}~{WEZ_HI:.0f} m) 안 샘플: {int(m.sum()):,} ===")
    if m.any():
        e = np.abs(ata_[m, 0] - ata_[m, 1])
        print(f"  ATA 최대오차 {e.max():.5f} deg   평균 {e.mean():.5f} deg")
        for lim in (5.0, 1.0):
            t = m & (ata_[:, 1] <= lim)
            v = np.abs(ata_[t, 0] - ata_[t, 1]).max() if t.any() else float("nan")
            print(f"  그중 ATA<={lim:g}도 {int(t.sum()):>6,} 샘플   최대오차 {v:.5f} deg")
    else:
        ok = False
        print("  샘플 없음 -- 사격 구간이 검증되지 않았다")

    print("\n=== 환경 자체 계산과 대조 ===")
    for name, p, tol, unit in [("range", rng_, 1.0, "m"),
                               ("ATA(환경기수)", ata_, 0.01, "deg"),
                               ("range_rate", rate_, 1.0, "m/s")]:
        e = np.abs(p[:, 0] - p[:, 1])
        c = float(np.corrcoef(p[:, 0], p[:, 1])[0, 1])
        good = bool(e.max() < tol)
        ok &= good
        print(f"  {name:<11} 최대오차 {e.max():9.4f} {unit:<4} 평균 {e.mean():8.4f}"
              f"  상관 {c:+.5f}  {'OK' if good else '불일치!'}")


    e = np.abs((180.0 - aa_[:, 0]) - aa_[:, 1])
    good = bool(e.max() < 0.01)
    ok &= good
    print(f"  {'상대ATA':<11} 최대오차 {e.max():9.4f} {'deg':<4} 평균 {e.mean():8.4f}"
          f"  (180 - 환경AA)  {'OK' if good else '불일치!'}")

    c = float(np.corrcoef(turn_[:, 0], turn_[:, 1])[0, 1])
    bias = float(turn_[:, 0].mean() / turn_[:, 1].mean())
    good = bool(c > 0.85 and 0.8 < bias < 1.25)
    ok &= good
    print(f"\n  선회율(요각 4 점 후방차분, `State._turn_rate`) vs psi 1 점 차분 실측")
    print(f"    상관 {c:+.4f}   편향 {bias:.3f}배   "
          f"관측 {turn_[:, 0].mean():+7.3f} / 실측 {turn_[:, 1].mean():+7.3f} deg/s  "
          f"{'OK' if good else '불일치!'}")
    return ok


def check_timeout() -> bool:
    """시간을 뺐으므로 타임아웃이 절단으로 보고되어야 한다."""
    print("\n\n=== 2. 타임아웃이 truncated 로 오는가 ===\n")
    env = gym.make("AirCombat/Circular-v0")
    ok, rows = True, []
    rng = np.random.default_rng(0)
    for i in range(10):
        raw, info = env.reset(seed=200 + i)
        bot = Ace() if i < 5 else None
        if bot:
            bot.reset()
        n = 0
        while True:
            act = (env.unwrapped.encode_action(bot.act(info, raw)) if bot
                   else int(rng.integers(env.action_space.n)))
            raw, _, term, trunc, info = env.step(act)
            n += 1
            if term or trunc:
                break
        outcome = info.get("outcome", "")
        bad = (outcome == "timeout") != bool(trunc) or (outcome == "timeout" and term)
        ok &= not bad
        rows.append((outcome, bool(term), bool(trunc), n, bad))

    print(f"  {'결과':<10}{'terminated':>12}{'truncated':>11}{'스텝':>8}")
    for outcome, term, trunc, n, bad in rows:
        print(f"  {outcome:<10}{str(term):>12}{str(trunc):>11}{n:>8}"
              f"{'   <-- 잘못' if bad else ''}")

    venv = DummyVecEnv([lambda: gym.make("AirCombat/Circular-v0")])
    venv.reset()
    seen = None
    for _ in range(3000):
        _, _, dones, infos = venv.step(np.array([rng.integers(9)]))
        if dones[0]:
            seen = infos[0]
            break
    if seen is None:
        print("\n  VecEnv 확인 실패 -- 판이 안 끝남")
        return False
    has = "terminal_observation" in seen
    good = has and (seen.get("outcome") != "timeout" or seen.get("TimeLimit.truncated"))
    ok &= good
    print(f"\n  VecEnv  outcome={seen.get('outcome')}  "
          f"TimeLimit.truncated={seen.get('TimeLimit.truncated')}  "
          f"terminal_observation={has}")
    # SB3 `OnPolicyAlgorithm.collect_rollouts` 는 `TimeLimit.truncated` 와
    # `terminal_observation` 이 둘 다 있을 때만 `rewards += gamma * V(terminal_obs)` 를
    # 한다.  둘 중 하나라도 없으면 시간 초과가 "여기서 세상이 끝났다" 로 학습된다.
    print(f"  -> PPO 가 부트스트랩할 수 있는 형태: {'예' if good else '아니오'}")
    return ok


#: 이 시나리오(`AirCombat/Circular-v0`)에서만 상수인 칸 -- 실패로 치지 않는다.
#: `init_speed_opp` (관측 v3) 는 판 첫 스텝의 상대 속도인데 Circular 는 상대를 늘 같은 속도로
#: 띄운다.  학습·대회(ABEAM)는 좌석을 바꿔(`swap_p` 0.7 / `swap_seats`) 300~600 kt 와 325 kt 가
#: 오가므로 거기서는 변한다.
SCENARIO_CONST = ("init_speed_opp",)


def _stats(a, names) -> bool:
    """채널 표.  상수 채널이 있으면 실패 (`SCENARIO_CONST` 는 빼고)."""
    ok = True
    lo, hi = float(a.min()), float(a.max())
    in_range = lo >= -1.0 - 1e-6 and hi <= 1.0 + 1e-6
    ok &= in_range
    print(f"전체 범위: [{lo:.4f}, {hi:.4f}]  {'OK' if in_range else '범위 이탈!'}\n")
    print(f"{'#':>4} {'채널':<22}{'min':>8}{'max':>8}{'mean':>8}{'std':>8}{'포화%':>7}   진단")
    weak, dead = [], []
    for i, n in enumerate(names):
        c = a[:, i]
        sat = 100.0 * float(np.mean(np.abs(c) > 0.99))
        note = ("상수 -- 정보 없음" if c.std() < 1e-6 else
                "std 낮음 -- 흐리게 보임" if c.std() < 0.05 else
                "대부분 포화 -- 사실상 이진" if sat > 60.0 else "")
        if note:
            weak.append(n)
        if c.std() < 1e-6 and n not in SCENARIO_CONST:
            dead.append(n)
        print(f"{i:>4} {n:<22}{c.min():8.3f}{c.max():8.3f}{c.mean():8.3f}"
              f"{c.std():8.3f}{sat:7.1f}   {note}")
    if weak:
        print("\n  주의 " + str(len(weak)) + "개: " + ", ".join(weak))
    if dead:
        ok = False
        print("  상수 채널은 정보가 없다 -- 실패: " + ", ".join(dead))
    return ok


def check_geometry_v2(episodes: int, seed0: int = 0, version: int = 2) -> bool:
    """관측 v2 (또는 v3 -- 같은 검사를 v3 모듈로).  기하는 환경 값에, 재구성 각속도는 시뮬의
    진짜 p, q, r 에 대 본다."""
    import my_observation_v2
    import my_observation_v3
    M = my_observation_v3 if version == 3 else my_observation_v2

    env = gym.make("AirCombat/Circular-v0")
    rng = np.random.default_rng(seed0)
    vals, n_nan = [], 0
    geo = {k: [] for k in ("range", "ata", "aa", "range_rate")}
    rate, pqr, gm, nxyz = [], [], [], []
    acc_s, rot_s, seg = [], [], []
    first_bad = 0
    idx0 = list(M.FIRST_ZERO_IDX)
    for ep in range(episodes):
        raw, info = env.reset(seed=seed0 + ep)
        bot = Ace() if ep % 3 == 0 else None
        if bot:
            bot.reset()
        st = M.State(DT)
        k = 0
        while True:
            d = O.unpack(raw)
            v = st(raw)
            vals.append(v)
            n_nan += int(np.count_nonzero(~np.isfinite(v)))
            if k == 0:
                first_bad += int(np.any(v[idx0] != 0.0))
            g = st._geometry(st._plane(d, "own"), st._plane(d, "opp"))
            geo["range"].append((g["r"], info["range"]))
            geo["ata"].append((math.degrees(math.acos(g["ata_c"])),
                               math.degrees(info["ata"])))
            geo["aa"].append((math.degrees(math.acos(g["aa_c"])),
                              math.degrees(info["aa"])))
            geo["range_rate"].append((g["range_rate"], info["range_rate"]))
            if k > 0:
                rate.append(st.rate.copy())
                acc_s.append(st.acc.copy())
                rot_s.append(np.stack([g["n_own"], g["n_opp"]]))
                seg.append(ep)
                pqr.append([[d[f"{w}_{a}"] for a in "pqr"] for w in ("own", "opp")])
                for j, (w, n) in enumerate((("own", g["n_own"]), ("opp", g["n_opp"]))):
                    f = n @ (st.acc[j] - my_observation_v2._G_NED) / M.G_MS2
                    gm.append((f[0], f[1], -f[2]))
                    nxyz.append([d[f"{w}_n{a}"] for a in "xyz"])
            act = (env.unwrapped.encode_action(bot.act(info, raw)) if bot
                   else int(rng.integers(env.action_space.n)))
            st.note_action(act)
            raw, _, term, trunc, info = env.step(act)
            k += 1
            if term or trunc:
                break
    a = np.array(vals)
    print(f"=== 1. 기하 (관측 v{version}) -- {episodes} 에피소드 / {len(a):,} 스텝 ===\n")
    print(f"비유한 값: {n_nan}")
    ok = n_nan == 0
    ok &= _stats(a, M.NAMES)

    print(f"\n  판 첫 관측의 각속도·가속도·행동 이력이 0 이 아닌 판: {first_bad} / "
          f"{episodes}  {'OK' if not first_bad else '불일치!'}")
    ok &= first_bad == 0

    print("\n=== 환경 자체 계산과 대조 ===")
    for name, tol, unit in (("range", 1.0, "m"), ("ata", 0.01, "deg"),
                            ("aa", 0.01, "deg"), ("range_rate", 1.0, "m/s")):
        p = np.array(geo[name])
        e = np.abs(p[:, 0] - p[:, 1])
        good = bool(e.max() < tol)
        ok &= good
        print(f"  {name:<11} 최대오차 {e.max():9.4f} {unit:<4} 평균 {e.mean():8.4f}"
              f"  {'OK' if good else '불일치!'}")

    # 재구성 각속도는 [t-1, t] 의 평균 회전이고 시뮬의 p, q, r 은 t 의 순간값이라 반
    # 스텝 어긋난다 -- 상관과 기울기로 본다 (부호·축·단위가 틀리면 둘 다 무너진다).
    R, P = np.array(rate), np.array(pqr)
    print("\n  재구성 body 각속도 (log-SO3 / dt) vs 시뮬 p, q, r  (두 기체)")
    for i, ax in enumerate("pqr"):
        x, y = R[..., i].ravel(), P[..., i].ravel()
        c = float(np.corrcoef(x, y)[0, 1])
        slope = float((x @ y) / max(float(y @ y), 1e-12))
        good = c > 0.97 and 0.9 < slope < 1.1
        ok &= good
        print(f"    {ax}  상관 {c:+.4f}   기울기 {slope:.3f}   rms 오차 "
              f"{np.sqrt(((x - y) ** 2).mean()):.4f} / rms {np.sqrt((y ** 2).mean()):.4f}"
              f" rad/s  {'OK' if good else '불일치!'}")

    # G 미터: 속도 차분에서 낸 비력을 body 로 본 하중배수 vs 시뮬 nx, ny, nz.  옆 성분은
    # 작고(중앙 0.16 g) 반 스텝 어긋남이 그대로 남아 상관이 낮다 -- 부호만 본다.
    Gm, Nm = np.array(gm), np.array(nxyz)
    print("\n  재구성 G 미터 (비력 / g, body) vs 시뮬 nx, ny, nz  (두 기체)")
    for i, ax in enumerate("xyz"):
        x, y = Gm[:, i], Nm[:, i]
        c = float(np.corrcoef(x, y)[0, 1])
        slope = float((x @ y) / max(float(y @ y), 1e-12))
        good = (c > 0.95 and 0.9 < slope < 1.1) if ax != "y" else c > 0.2
        ok &= good
        print(f"    n{ax}  상관 {c:+.4f}   기울기 {slope:.3f}   rms 오차 "
              f"{np.sqrt(((x - y) ** 2).mean()):.4f} / rms {np.sqrt((y ** 2).mean()):.4f} g"
              f"  {'OK' if good else '불일치!'}")
    _smoothing_table(np.array(rate), np.array(pqr), np.array(acc_s), np.array(rot_s),
                     np.array(nxyz).reshape(-1, 2, 3), np.array(seg), my_observation_v2)
    return ok


def _smoothing_table(R, P, A, ROT, NN, seg, M) -> None:
    """0.2 s 창 스무딩판 후보를 한 스텝판과 같은 진짜 값(p, q, r / nx, ny, nz)에 대 본다.

    **채택 규칙: 한 스텝판보다 상관이 높아야 넣는다.**  2026-09-23 실측으로는 어느 후보도
    못 넘었다 -- 한 스텝 차분은 잡음이 아니라 **반 스텝 늦음**이 오차의 전부라
    (반 스텝 평균한 진짜 값과는 상관 0.9998), 창을 넓히면 늦음만 는다.  그래서 관측에
    스무딩판을 안 넣었다 (`docs/관측_구현.md` " 대비 보완").  이 표가 그 근거다.
    """
    def filt(X, kind):
        out = np.zeros_like(X)
        hist, ema = [], np.zeros_like(X[0])
        for i in range(len(X)):
            if i == 0 or seg[i] != seg[i - 1]:
                hist, ema = [], np.zeros_like(X[i])
            hist = (hist + [X[i]])[-4:]
            if kind == "한 스텝":
                out[i] = X[i]
            elif kind == "4 스텝 평균":
                out[i] = np.mean(hist, axis=0)
            elif kind == "최소제곱 5 점":
                w = np.array([0.2, 0.3, 0.3, 0.2])[-len(hist):]
                out[i] = np.tensordot(w / w.sum(), np.array(hist), axes=1)
            else:                                        # EMA tau 0.05 s
                ema = ema + (1.0 - math.exp(-DT / 0.05)) * (X[i] - ema)
                out[i] = ema
        return out

    first = np.r_[True, seg[1:] != seg[:-1]]
    idx = np.arange(len(seg))
    start = np.maximum.accumulate(np.where(first, idx, 0))
    ok = (idx - start) >= 4
    print("\n  0.2 s 스무딩판 후보 vs 진짜 값 (상관, 두 기체) -- 한 스텝판보다 높아야 채택")
    print(f"    {'후보':<12} {'p':>7} {'q':>7} {'r':>7}   {'nx':>7} {'ny':>7} {'nz':>7}")
    for kind in ("한 스텝", "4 스텝 평균", "최소제곱 5 점", "EMA 0.05 s"):
        Rk = filt(R, kind)
        f = np.einsum("nsij,nsj->nsi", ROT, filt(A, kind) - M._G_NED) / M.G_MS2
        f[..., 2] *= -1
        rc = [np.corrcoef(Rk[ok][..., i].ravel(), P[ok][..., i].ravel())[0, 1] for i in range(3)]
        gc = [np.corrcoef(f[ok][..., i].ravel(), NN[ok][..., i].ravel())[0, 1] for i in range(3)]
        print(f"    {kind:<12} " + " ".join(f"{x:7.4f}" for x in rc) + "   "
              + " ".join(f"{x:7.4f}" for x in gc))


def main(episodes: int = 24, obs: int = 1) -> int:
    ok = check_geometry(episodes) if obs == 1 else check_geometry_v2(episodes, version=obs)
    ok &= check_timeout()
    print("\n" + ("전부 통과" if ok else "실패 항목 있음"))
    return 0 if ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--obs", type=int, default=1, choices=(1, 2, 3), help="관측 판")
    ap.add_argument("--episodes", type=int, default=24)
    _a = ap.parse_args()
    raise SystemExit(main(_a.episodes, _a.obs))
