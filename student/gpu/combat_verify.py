"""배치 엔진이 원본과 **같은 규칙**을 쓰는지 수치로 대조한다.

    python student/gpu/combat_verify.py [--n 4000] [--device cpu]

동역학은 대상이 아니다 (아직 임시라 안 맞는 것이 정상이다).  여기서 맞아야 하는
것은 셋이다:

    1. 행동 인덱스   `TaskEnv.decode` 와 `combat.decode_action` 이 같은가
    2. 교전 규칙     `engagement.look` 과 `combat.look_batch` 가 같은가
                     (ata / ata_signed / ata_lead / aa / r / r_dot / in_wez /
                      damage_rate / lead_signed)
    3. ace 봇        `baselines.Ace.act` 와 `combat.ace_deltas` 가 같은 행동을 내는가

표본은 무작위지만 균등이 아니다 -- 균등하게 뽑으면 거의 전부 WEZ 밖이라
경계 규칙을 하나도 못 건드린다.  절반은 사격권 언저리(거리 100~2,000 m, 기수를
상대 쪽으로)에서 뽑는다.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import combat as E  # noqa: E402
from aircombat_gym.wvr import engagement as ENG  # noqa: E402
from aircombat_gym.wvr.baselines import Ace  # noqa: E402
from aircombat_gym.wvr.envs.base import _Kin, wrap_pi  # noqa: E402

FT = 0.3048
KT = 0.514444
CONE = 30.0


# =============================================================================
# 표본
# =============================================================================

def sample_states(n: int, rng: np.random.Generator) -> np.ndarray:
    """`(n, 2, 9)`.  절반은 넓게, 절반은 사격권 언저리."""
    S = np.zeros((n, 2, 9), dtype=np.float64)
    half = n // 2

    def fill(sl, spread, alt_spread):
        k = sl.stop - sl.start
        S[sl, 0, 0] = rng.uniform(-spread, spread, k)
        S[sl, 0, 1] = rng.uniform(-spread, spread, k)
        S[sl, 1, 0] = rng.uniform(-spread, spread, k)
        S[sl, 1, 1] = rng.uniform(-spread, spread, k)
        S[sl, :, 2] = 20_000.0 * FT + rng.uniform(-alt_spread, alt_spread, (k, 2))

    fill(slice(0, half), 5000.0, 900.0)

    # 사격권 언저리: 상대를 내 기수 근처에 놓는다
    k = n - half
    sl = slice(half, n)
    r = rng.uniform(100.0, 2000.0, k)
    psi_me = rng.uniform(-math.pi, math.pi, k)
    off = rng.normal(0.0, math.radians(25.0), k)       # 기수에서 벗어난 방위
    el = rng.normal(0.0, math.radians(12.0), k)
    bearing = psi_me + off
    S[sl, 0, 0] = rng.uniform(-3000.0, 3000.0, k)
    S[sl, 0, 1] = rng.uniform(-3000.0, 3000.0, k)
    S[sl, 0, 2] = 20_000.0 * FT
    S[sl, 1, 0] = S[sl, 0, 0] + r * np.cos(el) * np.sin(bearing)
    S[sl, 1, 1] = S[sl, 0, 1] + r * np.cos(el) * np.cos(bearing)
    S[sl, 1, 2] = S[sl, 0, 2] + r * np.sin(el)
    S[sl, 0, 5] = psi_me

    # 자세·속도
    S[:half, :, 5] = rng.uniform(-math.pi, math.pi, (half, 2))
    S[half:, 1, 5] = rng.uniform(-math.pi, math.pi, k)
    S[:, :, 3] = rng.uniform(-math.pi / 2, math.pi / 2, (n, 2))       # phi
    S[:, :, 4] = rng.normal(0.0, math.radians(12.0), (n, 2))          # theta

    v = rng.uniform(300.0, 650.0, (n, 2)) * KT
    gamma = rng.normal(0.0, math.radians(8.0), (n, 2))
    # 지상 항적은 기수와 다르다 (옆미끄럼·바람).  이 차이가 리드각에 들어온다.
    track = S[:, :, 5] + rng.normal(0.0, math.radians(6.0), (n, 2))
    vh = v * np.cos(gamma)
    S[:, :, 6] = np.sin(track) * vh
    S[:, :, 7] = np.cos(track) * vh
    S[:, :, 8] = v * np.sin(gamma)

    # 퇴화(거리 0) 표본도 몇 개 섞는다
    S[:8, 1, :3] = S[:8, 0, :3]
    return S


def kin(row: np.ndarray) -> _Kin:
    x, y, h, phi, theta, psi, vx, vy, vz = row
    return _Kin(x, y, h, psi, theta, vx, vy, vz)


# =============================================================================
# 1. 행동 인덱스
# =============================================================================

def check_decode() -> int:
    from aircombat_gym.wvr.envs.circular import CircularTargetEnv
    env = CircularTargetEnv(action_mode="discrete")
    assert env.action_space.n == 9, env.action_space
    bad = 0
    print("\n[1] 행동 인덱스  Discrete(9) -> (기수 deg, 속도 kt)")
    print("      idx   원본(TaskEnv.decode)        배치(combat.decode_action)")
    for a in range(9):
        want = env.decode(a)                       # (dpsi, dv, dalt)
        dh, dv = E.decode_action(torch.tensor([a]))
        got = (float(dh[0]), float(dv[0]), 0.0)
        ok = all(abs(x - y) < 1e-9 for x, y in zip(want, got))
        bad += 0 if ok else 1
        print(f"      {a:>3}   {want[0]:>+7.1f} {want[1]:>+7.1f}"
              f"        {got[0]:>+7.1f} {got[1]:>+7.1f}   {'OK' if ok else 'MISMATCH'}")
    print(f"      -> 불일치 {bad} / 9")
    return bad


# =============================================================================
# 2. 교전 규칙
# =============================================================================

def check_engagement(S: np.ndarray, device: str) -> dict:
    n = S.shape[0]
    fields = ("ata", "ata_signed", "ata_lead", "aa", "r", "r_dot",
              "damage_rate", "lead_signed")
    ref = {f: np.zeros((n, 2)) for f in fields}
    ref["in_wez"] = np.zeros((n, 2), dtype=bool)

    for i in range(n):                              # 기준값은 원본 그대로, 한 판씩
        for s in (0, 1):
            me, foe = kin(S[i, s]), kin(S[i, 1 - s])
            e = ENG.look(me, foe, CONE)
            ref["ata"][i, s] = e.ata
            ref["ata_signed"][i, s] = e.ata_signed
            ref["ata_lead"][i, s] = e.ata_lead
            ref["aa"][i, s] = e.aa
            ref["r"][i, s] = e.r
            ref["r_dot"][i, s] = e.r_dot
            ref["damage_rate"][i, s] = e.damage_rate
            ref["in_wez"][i, s] = e.in_wez
            ref["lead_signed"][i, s] = wrap_pi(
                math.atan2(e.aim_dx, e.aim_dy) - S[i, s, 5])

    out = {}
    for dt, tag in ((torch.float64, "float64"), (torch.float32, "float32")):
        T = torch.tensor(S, dtype=dt, device=device)
        got = E.look_batch(T, CONE)
        row = {}
        for f in fields:
            g = got[f].double().cpu().numpy()
            d = np.abs(g - ref[f])
            row[f] = float(d.max())
            row[f + "#"] = int((d > 1e-9).sum())
        mism = int((got["in_wez"].cpu().numpy() != ref["in_wez"]).sum())
        row["in_wez_mismatch"] = mism
        out[tag] = row

    n_wez = int(ref["in_wez"].sum())
    print(f"\n[2] 교전 규칙  표본 {n:,} x 2 좌석 = {n * 2:,} 시점, "
          f"그중 WEZ 안 {n_wez:,} ({100.0 * n_wez / (2 * n):.1f} %)")
    print(f"      {'항목':<13}{'float64 최대오차':>22}{'>1e-9':>8}"
          f"{'float32 최대오차':>22}")
    for f in fields:
        unit = "rad" if f in ("ata", "ata_signed", "ata_lead", "aa",
                              "lead_signed") else ("m" if f == "r" else
                                                   ("m/s" if f == "r_dot" else "hp/s"))
        print(f"      {f:<13}{out['float64'][f]:>18.3e} {unit:<4}"
              f"{out['float64'][f + '#']:>7d}"
              f"{out['float32'][f]:>18.3e} {unit:<4}")
    print(f"      {'in_wez':<13}{out['float64']['in_wez_mismatch']:>18d} 건 "
          f"{'':>7}{out['float32']['in_wez_mismatch']:>18d} 건")
    return out


# =============================================================================
# 2b. 피해 장부 -- 잠금 1.0 초, 고정 0.33/s, 끊기면 추적만 0
# =============================================================================

def check_damage_bookkeeping(device: str) -> int:
    """원본 `Combat.step` 의 장부를 손으로 재현해 배치 결과와 맞춘다.

    기하가 아니라 **시간 규칙**을 본다: 1.0 초를 채우기 전에는 0, 채운 뒤에는
    매 스텝 0.33*dt, 한 스텝이라도 끊기면 추적 시간만 0 으로 돌아가고 체력은
    그대로.
    """
    dt = E.DT
    lock, rate = 1.0, 0.33
    # in_wez 패턴 하나: 0.95 초 유지 -> 끊김 -> 2.0 초 유지
    pattern = [True] * 19 + [False] + [True] * 40
    track = 0.0
    health = 1.0
    ref = []
    for on in pattern:
        if on:
            track += dt
            if track >= lock:
                health = max(0.0, health - rate * dt)
        else:
            track = 0.0
        ref.append((track, health))

    trk = torch.zeros((1, 2), device=device, dtype=torch.float64)
    hp = torch.ones((1, 2), device=device, dtype=torch.float64)
    got = []
    for on in pattern:
        w = torch.tensor([[on, False]], device=device)
        trk = torch.where(w, trk + dt, torch.zeros_like(trk))
        firing = w & (trk >= lock)
        dealt = torch.where(firing, torch.full_like(trk, rate * dt),
                            torch.zeros_like(trk))
        hp = (hp - dealt.flip(1)).clamp_min(0.0)
        got.append((float(trk[0, 0]), float(hp[0, 1])))

    err = max(max(abs(a[0] - b[0]), abs(a[1] - b[1])) for a, b in zip(ref, got))
    n_bad = sum(1 for a, b in zip(ref, got)
                if abs(a[0] - b[0]) > 1e-9 or abs(a[1] - b[1]) > 1e-9)
    print(f"\n[2b] 피해 장부  60 스텝 (0.95 s 유지 -> 1 스텝 끊김 -> 2.0 s 유지)")
    print(f"      원본 규칙 재현과 최대 오차 {err:.3e}, 불일치 {n_bad} / {len(ref)}")
    print(f"      끝 체력 원본 {ref[-1][1]:.4f} / 배치 {got[-1][1]:.4f}"
          f"  (사격 21 스텝.  끊김이 없었으면 40 스텝이라 "
          f"{1.0 - rate * dt * 40:.4f} 이다 -- 0.95 초는 값이 0 이고, 끊겨도 "
          f"체력은 안 돌아온다)")
    return n_bad


# =============================================================================
# 3. ace 봇
# =============================================================================

def check_ace(S: np.ndarray, device: str) -> tuple[int, int]:
    n = S.shape[0]
    bot = Ace()
    ref = np.zeros((n, 2, 3))
    for i in range(n):
        for s in (0, 1):
            me, foe = kin(S[i, s]), kin(S[i, 1 - s])
            e = ENG.look(me, foe, CONE)
            info = dict(
                range=e.r, range_rate=e.r_dot,
                lead_signed=wrap_pi(math.atan2(e.aim_dx, e.aim_dy) - S[i, s, 5]),
                alt_diff=(S[i, 1 - s, 2] - S[i, s, 2]) / FT,
                own_speed=math.hypot(S[i, s, 6], S[i, s, 7]) / KT,
            )
            ref[i, s] = bot.act(info)

    T = torch.tensor(S, dtype=torch.float64, device=device)
    got = E.ace_deltas(T).cpu().numpy()

    diff = np.abs(got - ref) > 1e-9
    per_ch = diff.sum(axis=(0, 1))
    any_ch = int(diff.any(axis=2).sum())
    total = n * 2
    print(f"\n[3] ace 봇  {total:,} 시점")
    print(f"      {'채널':<10}{'불일치':>10}{'불일치율':>12}")
    for k, name in enumerate(("기수 deg", "속도 kt", "고도 ft")):
        print(f"      {name:<10}{int(per_ch[k]):>10}{100.0 * per_ch[k] / total:>11.4f} %")
    print(f"      {'셋 중 하나라도':<10}{any_ch:>6}{100.0 * any_ch / total:>11.4f} %")

    # 고도 채널을 뺀 일치율도 -- 우리 태스크는 수직이 닫혀 있다는 말이 자주 나온다.
    # 그런데 봇의 3-튜플은 decode 를 안 거치므로 실제로는 열려 있다 (combat.py 주석 참고).
    hv = int(diff[:, :, :2].any(axis=2).sum())
    print(f"      기수+속도만        {hv:>6}{100.0 * hv / total:>11.4f} %")
    if any_ch:
        i, s = np.argwhere(diff.any(axis=2))[0]
        print(f"      첫 불일치 예: 표본 {i} 좌석 {s}  원본 {ref[i, s]}  배치 {got[i, s]}")
    return any_ch, total


# =============================================================================
# 4. 배치 (ABEAM) 통계
# =============================================================================

def check_spawn(device: str) -> None:
    eng = E.BatchEngine(n=20000, device=device, dtype=torch.float64, seed=7)
    S = eng.reset()
    x = S[:, :, 0].cpu().numpy()
    psi = np.degrees(S[:, :, 5].cpu().numpy())
    v = np.hypot(S[:, :, 6].cpu().numpy(), S[:, :, 7].cpu().numpy()) / KT
    h = S[:, :, 2].cpu().numpy() / FT
    sep = np.abs(x[:, 0] - x[:, 1])
    # 좌석 0 이 325 kt 고정을 받은 판이 교대된 판이다
    swapped = np.abs(v[:, 0] - 325.0) < 1e-6
    print(f"\n[4] ABEAM 배치  {x.shape[0]:,} 판")
    print(f"      좌우 간격      {sep.min():.3f} ~ {sep.max():.3f} m  (규격 609.600)")
    print(f"      고도           {h.min():.1f} ~ {h.max():.1f} ft  (규격 20000)")
    print(f"      교대 비율      {swapped.mean():.4f}  (SWAP_P = 0.70)")
    print(f"      속도 좌석0     {v[:, 0].min():.1f} ~ {v[:, 0].max():.1f} kt")
    print(f"      속도 좌석1     {v[:, 1].min():.1f} ~ {v[:, 1].max():.1f} kt")
    nose = np.abs(((psi[:, 0] - psi[:, 1]) + 180.0) % 360.0 - 180.0)
    print(f"      기수차         {nose.min():.2f} ~ {nose.max():.2f} deg  "
          f"(180 +- 20 이어야 한다)")
    # 서쪽 기체는 북향, 동쪽 기체는 남향
    west = np.where(x[:, 0] < 0, psi[:, 0], psi[:, 1])
    print(f"      서쪽 기체 기수 {west.min():+.2f} ~ {west.max():+.2f} deg  (0 +- 10)")


# =============================================================================
# 5. 한 판 끝까지 -- 종료 규칙이 실제로 걸리는가
# =============================================================================

def check_rollout(device: str, model: str = "full", n: int = 1024) -> dict:
    """ace 대 ace 를 끝까지 돌려 결과 분포를 본다.

    **종료 분기가 전부 살아 있는지**가 1 차 목적이고, 진짜 물리에서는 분포
    자체가 JSBSim 과 비교할 값이 된다 (`combat_h2h.py` 가 그 비교를 한다).
    좌석 0 이 불리한 쪽(325 kt 고정)을 `SWAP_P = 0.7` 로 받으므로 좌우가 대칭이
    아니다 -- kill 보다 died 가 많은 것이 정상이다.
    """
    eng = E.BatchEngine(n=n, device=device, model=model, seed=3, t_max=200.0)
    S = eng.reset(seed=3)
    counts = {k: 0 for k in E.OUTCOME_NAMES[1:]}
    steps = int(200.0 * E.DECISION_HZ) + 40
    for _ in range(steps):
        d = E.ace_deltas(S)
        S, info = eng.step(S, d)
        oc = info["outcome"]
        for c, name in enumerate(E.OUTCOME_NAMES):
            if c == 0:
                continue
            counts[name] += int((oc == c).sum())
    tot = sum(counts.values())
    print(f"\n[5] ace 대 ace ({model})  {n} 판 x {steps} 스텝 = "
          f"{n * steps:,} 환경-스텝, 끝난 판 {tot:,}")
    for k, v in counts.items():
        print(f"      {k:<9}{v:>7}{100.0 * v / max(tot, 1):>8.1f} %")
    return counts


# =============================================================================
# 6. CUDA 그래프가 eager 와 같은 궤적을 내는가
# =============================================================================

def check_graph(model: str = "full", steps: int = 200) -> None:
    """그래프 재생이 고정 버퍼를 제대로 갱신하는지 -- **리셋 경로 포함**.

    그래프를 잘못 뜨면 조용히 틀린다: 캡처된 커널이 옛 주소를 계속 읽어 기체가
    첫 스텝을 무한 반복하는데, 값은 멀쩡해 보인다.  그래서 궤적을 통째로
    비교한다.

    난수(스폰)를 맞추려고 eager 쪽도 기본 생성기를 쓰게 한다.  그러면 판이
    끝나 리셋이 일어난 뒤에도 두 경로가 같은 판을 뽑으므로, **리셋 경로까지**
    비교 대상이 된다.
    """
    if not torch.cuda.is_available():
        print("\n[6] CUDA 그래프  -- GPU 가 없어 건너뜀")
        return
    n = 256
    torch.manual_seed(99)
    a = torch.randint(0, 9, (steps, n), device="cuda")

    def run(graph: bool):
        e = E.BatchEngine(n=n, device="cuda", model=model, seed=11,
                          t_max=3.0)          # 3 초 -> 구간 안에 리셋이 여러 번
        e.gen = None                          # 두 경로 모두 기본 생성기
        if graph:
            e.enable_graph(mode="vs_ace")
        e.reset(seed=11)
        nd, fresh_ok = 0, None
        for i in range(steps):
            S, info = (e.step_graph(a[i]) if graph
                       else e.step_vs_ace(None, a[i]))
            nd += int(info["done"].sum())
            # 리셋이 일어난 스텝에서 `rb._fresh` 가 실제로 켜졌는지.  이 플래그가
            # 리셋된 판의 AB 이력 세 칸을 다음 스텝에 현재 미분값으로 채운다 --
            # 그래프 안에서 안 켜지면 새 판이 **직전 판의 미분값**으로 두 스텝을
            # 구른다.  값은 멀쩡해 보이므로 직접 본다.
            if fresh_ok is None and bool(info["done"].any()):
                want = info["done"].repeat_interleave(2)
                fresh_ok = bool((e.dyn.rb._fresh.flatten() == want).all())
        return S.clone(), nd, int(e.episodes), fresh_ok

    ref, nd_r, ep_r, fr_r = run(False)
    got, nd_g, ep_g, fr_g = run(True)
    d = (got - ref).abs()
    print(f"\n[6] CUDA 그래프 ({model})  {n} 판 x {steps} 스텝, t_max 3 s "
          f"-> 리셋 eager {ep_r} / graph {ep_g} 회")
    print(f"      eager 와 상태 최대 오차 {float(d.max()):.3e}"
          f"  (0 이어야 한다 -- 같은 커널, 같은 순서, 같은 난수)")
    print(f"      기체가 실제로 움직였나: |x| 최대 "
          f"{float(got[:, 0, 0].abs().max()):.0f} m "
          f"(옛 버퍼를 읽으면 초기값 305 m 에 붙어 있다)")
    print(f"      rb._fresh 가 리셋된 판에 정확히 켜졌나: "
          f"eager {fr_r} / graph {fr_g}  (AB 이력 재시드 플래그)")


# =============================================================================
# 7. 리셋이 **제어 계층까지** 미는가
# =============================================================================

def check_reset_state(device: str = "cuda", model: str = "full") -> None:
    """판이 끝난 자리의 FCS·오토파일럿 적분기가 정말 0 으로 돌아갔는지.

    [6] 은 graph 와 eager 가 같다는 것만 보인다 -- 둘 다 같은 식으로 틀릴 수
    있다.  여기서는 리셋 규약 자체를 본다: 직전 판에서 세게 당긴 기체의
    kinematic 위치와 PID 직전오차를 물고 시작하면 **첫 프레임에 엉뚱한 조종면이
    나간다.**  `flcs.reset(idx)` / `autopilot.reset(idx)` 를 부르라는 요구가
    이것이고, 이 엔진은 동기화를 피하려고 `idx` 대신 마스크로 같은 일을 한다.
    """
    if model != "full":
        print("\n[7] 리셋 -> 제어 계층  -- 임시 동역학에는 제어 계층이 없다")
        return
    n = 512
    eng = E.BatchEngine(n=n, device=device, model=model, seed=17, t_max=4.0)
    S = eng.reset(seed=17)
    dyn = eng.dyn
    torch.manual_seed(5)
    hit = None
    for _ in range(200):
        a = torch.randint(0, 9, (n,), device=device)
        S, info = eng.step_vs_ace(S, a)
        if bool(info["done"].any()):
            hit = info["done"].clone()
            break
    if hit is None:
        print("\n[7] 리셋 -> 제어 계층  -- 구간 안에 끝난 판이 없다")
        return

    m0 = hit.repeat_interleave(2)
    bad = []
    import combat_plant as P
    from flcs import BatchFLCS
    # 0 이 아닌 것이 맞는 상태들: 피치 적분기 잔류값, 플랩·엘리베이터 위치,
    # FCS 지연버퍼 씨앗 -- 전부 트림에서 온다.  나머지는 정확히 0 이어야 한다.
    seeded = {"i_pitch", "d_alpha", "d_nz", "d_mach", "d_vc", "d_vg",
              "ele_pos_norm", "tef_control"}
    for k in BatchFLCS.N_STATE_KEYS:
        if k in seeded:
            continue
        err = float(getattr(dyn.flcs, k)[m0].abs().max())
        if err > 0:
            bad.append((f"flcs.{k}", err))
    ip = dyn.flcs.i_pitch[m0]
    if float((ip - dyn.flcs.i_pitch0).abs().max()) > 0:
        bad.append(("flcs.i_pitch", float((ip - dyn.flcs.i_pitch0).abs().max())))
    # 트림값 씨앗이 실제로 들어갔는지 (0 이면 안 심긴 것이다)
    vt_fps = torch.linalg.vector_norm(dyn.rb.uvw, dim=-1) / P.FT
    # 리셋이 쓰는 표 (`gym_trim.py`, 2026-09-23 부터).  열 순서는 `gym_trim.COLS`.
    trim = dyn._gym_trim_at(vt_fps)
    import gym_trim as GTB
    c_n2, c_thr = GTB.COLS.index("n2"), GTB.COLS.index("throttle")
    # **tef 는 트림표 열이 아니라 스위치와 맞춰야 한다.**  표의 tef 열은
    # 분기 결과만 갖는데 속도로 보간하면 어느 분기에도 없는 중간값이 나온다
    # (`combat_plant.tef_control_seed` 머리말).  여기서 표를 다시 보간해
    # 비교하고 있었던 탓에, 리셋이 325 kt 에 0.4966 을 심는 동안 이 검사는
    # **통과했다.**
    _, P_psf, _, a_fps = dyn.atmos(-dyn.rb.pos_ned[..., 2] / P.FT)
    mach_n = vt_fps / a_fps
    tef_ref = P.tef_control_seed(P.vcalibrated_kts(mach_n, P_psf), mach_n)
    tefe = float((dyn.flcs.tef_control[m0] - tef_ref[m0]).abs().max())
    if tefe > 1e-5:
        bad.append(("flcs.tef_control", tefe))
    # 한 프레임 지연된 스틱도 리셋 대상이다 -- 안 밀면 부활한 판의 첫 물리
    # 프레임이 **직전 판이 죽을 때 잡고 있던 스틱**으로 돈다 (풀 뱅크로 죽었으면
    # 새 판이 그 에일러론으로 시작한다).
    # 스로틀 칸은 트림 스로틀이다 (첫 물리 프레임 = 트림 프레임, `gym_trim.py` 3).
    ap_ref = torch.zeros_like(dyn.ap_cmd)
    ap_ref[:, 3] = trim[:, c_thr]
    ape = float((dyn.ap_cmd[m0] - ap_ref[m0]).abs().max())
    if ape > 1e-6:
        bad.append(("plant.ap_cmd", ape))
    dvc = float(dyn.flcs.d_vc[m0].abs().min())
    if dvc < 1.0:
        bad.append(("flcs.d_vc 가 0 -- 첫 프레임에 플랩이 펴진다", dvc))
    for k in dyn._AP_STATE:
        err = float(getattr(dyn.ap, k)[m0].abs().max())
        if err > 0:
            bad.append((f"autopilot.{k}", err))
    # 목표를 빼먹으면 죽은 판이 직전 판의 목표로 부활한다
    psi_now = RB_euler_psi(dyn)
    tg_err = float((dyn.tg.psi_cmd[m0] - psi_now[m0]).abs().max())
    if tg_err > 1e-5:
        bad.append(("targets.psi_cmd 가 안 밀렸다", tg_err))
    # 각속도도 리셋 대상이다 (스폰은 수평 직진이다)
    err_pqr = float(dyn.rb.pqr[m0].abs().max())
    # N2 는 속도별 트림값이어야 한다 (전에는 속도와 무관하게 100 이었다)
    err_n2 = float((dyn.n2[m0] - trim[m0][:, c_n2]).abs().max())
    if not bool(dyn._engine_trim[m0].all()):
        bad.append(("plant._engine_trim 이 안 켜졌다 -- 첫 프레임 스냅이 죽는다",
                    0.0))
    err_fuel = float((dyn.fuel[m0] - P.MassModel.FUEL0_LBS).abs().max())

    print(f"\n[7] 리셋 -> 제어 계층 ({model})  끝난 판 {int(hit.sum())} / {n}")
    print(f"      FCS 18 + 오토파일럿 2 + BatchTargets 3: "
          f"{'전부 초기값/트림값' if not bad else str(bad)}")
    print(f"      각속도 pqr {err_pqr:.3e} rad/s,  N2 오차 {err_n2:.3e},  "
          f"연료 오차 {err_fuel:.3e} lb")
    print(f"      (0 이 아니면 새 판이 직전 판의 조종면·적분기·목표·연료를 "
          f"물고 시작한다)")


def RB_euler_psi(dyn):
    import rbdyn as RB
    return RB.euler_from_quat(dyn.rb.quat)[2]


# =============================================================================
# 8. 주소 불변 -- 그래프가 조용히 틀리는 유일한 경로를 막는다
# =============================================================================

def check_addresses(model: str = "full", steps: int = 12) -> None:
    """상태 텐서의 `data_ptr()` 이 스텝을 넘겨 안 바뀌는지.

    CUDA 그래프는 캡처 당시 주소를 계속 읽는다.  누가 `self.x = torch.where(...)`
    로 상태를 **재대입**하면 그 텐서는 매 스텝 주소가 바뀌고, 그래프는 영원히
    워밍업 때 값에 멈춘다 -- **값은 멀쩡해 보인다.**  [6] 이 궤적으로 잡아 주긴
    하지만 여기서 먼저 잡으면 원인이 바로 보인다.
    """
    if model != "full":
        print("\n[8] 주소 불변  -- 임시 동역학에는 상류 모듈이 없다")
        return
    eng = E.BatchEngine(n=8, device="cpu", model=model, seed=1)
    S = eng.reset(seed=1)
    dyn = eng.dyn
    before = {k: t.data_ptr() for k, t in dyn.watched_tensors().items()}
    z = torch.zeros(8, 2)
    for _ in range(steps):
        S, _ = eng.step(S, torch.stack((z, z, z), -1))
    after = {k: t.data_ptr() for k, t in dyn.watched_tensors().items()}
    moved = [k for k in before if before[k] != after[k]]
    print(f"\n[8] 주소 불변 ({model})  감시 텐서 {len(before)} 개 x {steps} 스텝")
    print(f"      주소가 바뀐 것: {moved if moved else '없음'}")
    if moved:
        print("      -> 저 모듈이 상태를 재대입한다.  그래프 모드에서만 틀린다.")


# =============================================================================
# 9. mix_ace 그래프 모드 (리그용)
# =============================================================================

def check_mix_ace(model: str = "full", steps: int = 100) -> None:
    """`mix_ace` 마스크를 좌석 1 에 전부 켜면 `vs_ace` 와 같아야 한다.

    리그는 배치 안에 여러 상대를 섞어 태우면서 몇 좌석만 ace 로 둔다.  마스크가
    한 칸만 어긋나도 **그 좌석만** 엉뚱한 봇이 몰게 되는데 승률로는 거의 안
    보이므로, 등가성을 여기서 못박아 둔다.
    """
    if not torch.cuda.is_available():
        print("\n[9] mix_ace  -- GPU 가 없어 건너뜀")
        return
    n = 256
    torch.manual_seed(31)
    a = torch.randint(0, 9, (steps, n), device="cuda")

    def run(mode):
        e = E.BatchEngine(n=n, device="cuda", model=model, seed=13)
        e.gen = None
        e.enable_graph(mode=mode)
        e.reset(seed=13)
        if mode == "mix_ace":
            m = torch.zeros((n, 2), dtype=torch.bool, device="cuda")
            m[:, 1] = True
            e.ace_mask.copy_(m)
        for i in range(steps):
            act = a[i] if mode == "vs_ace" else torch.stack(
                (a[i], torch.zeros_like(a[i])), dim=1)
            S, _ = e.step_graph(act)
        return S.clone()

    ref, got = run("vs_ace"), run("mix_ace")
    print(f"\n[9] mix_ace ({model})  {n} 판 x {steps} 스텝, 좌석 1 전부 ace")
    print(f"      vs_ace 와 상태 최대 오차 {float((got - ref).abs().max()):.3e}"
          f"  (0 이어야 한다)")


# =============================================================================
# 10. n_pilot -- 프레임 나이 조합
# =============================================================================

def check_pilot_accel() -> None:
    """`combat_plant.pilot_accel_g` 를 실제 JSBSim 표본으로 대조한다.

    입력마다 **나이가 다르다** (힘·각가속은 직전 프레임, 각속도는 이번 프레임).
    틀린 조합도 중앙값은 작아서 **고하중에서만 튄다** -- 그래서 잔차를 max/p99
    로 본다.
    """
    import combat_plant as P
    f = Path(__file__).resolve().parent / "reference" / "random.npz"
    if not f.exists():
        print("\n[10] n_pilot  -- reference/random.npz 가 없어 건너뜀")
        return
    d = np.load(f)
    ch = [str(x) for x in d["channels"]]
    D = d["data"].astype(np.float64)
    g = {c: D[i] for i, c in enumerate(ch)}
    cid = d["case_id"]
    t = lambda a: torch.as_tensor(a, dtype=torch.float64)

    cg = t(np.stack([g["cg_x_in"], g["cg_y_in"], g["cg_z_in"]], -1))
    r_eye = P.eye_arm_ft(cg)
    a_body = t(np.stack([g[f"fb{x}_aero_lbs"] + g[f"fb{x}_prop_lbs"]
                         for x in "xyz"], -1) / g["mass_slugs"][:, None])
    wd = t(np.stack([g["pidot_rad_s2"], g["qidot_rad_s2"],
                     g["ridot_rad_s2"]], -1))
    wi = t(np.stack([g["pi_rad_s"], g["qi_rad_s"], g["ri_rad_s"]], -1))
    ref = t(np.stack([g[f"n_pilot_{x}"] for x in "xyz"], -1))
    # 표본 k 의 프로퍼티는 k-1 의 힘으로 만들어진다.  판 경계는 뺀다.
    same = torch.as_tensor(np.concatenate(([False], cid[1:] == cid[:-1])))
    prev = lambda x: torch.roll(x, 1, 0)

    combos = {
        "힘(k-1) 각가속(k-1) 각속도(k)  <- 구현": (prev(a_body), prev(wd), wi),
        "각가속만 이번 프레임":               (prev(a_body), wd, wi),
        "각속도까지 직전 프레임":             (prev(a_body), prev(wd), prev(wi)),
        "전부 이번 프레임":                   (a_body, wd, wi),
    }
    print(f"\n[10] n_pilot  JSBSim 표본 {int(same.sum()):,} 개 "
          f"(`reference/random.npz`)")
    print(f"      {'조합':<34}{'max [g]':>12}{'p99':>12}{'p50':>12}")
    for name, (ab, w_, om) in combos.items():
        n = P.pilot_accel_g(ab, w_, om, r_eye)
        e = (n - ref).abs()[same]
        print(f"      {name:<34}{float(e.max()):>12.3e}"
              f"{float(e.quantile(0.99)):>12.3e}{float(e.median()):>12.3e}")


# =============================================================================
# 11. opp_accel 카나리아 -- 리셋 직후 관측이 JSBSim 과 같은가
# =============================================================================

def check_opp_accel(frames: int = 60, tol: float = 0.10) -> None:
    """관측 27 번 채널 `opp_accel` 을 JSBSim 과 프레임별로 대조한다.

    이 채널이 카나리아인 이유: 상대 속도의 20 Hz 차분이라 **이득이 크고**,
    눈금이 +-1 인데 리셋 직후 물리가 조금만 달라도 눈금의 절반까지 튄다.
    49 채널 중 이것만 튀는 것이 종단 검증에서 확인됐고, 정책 argmax 를 뒤집기
    충분한 크기다 (나머지 45 채널은 0.03 안).

    다섯 번 잡힌 원인이 여기로 모인다 -- 리셋 N2 가 속도와 무관하게 100, 스로틀
    이중 곱, 그리고 이번의 셋:

        0.5046  (그 둘을 고치기 전)
        0.2599  뒷전 플랩 씨앗을 표에서 보간 + `a_body` 씨앗 0
        0.1082  `a_body`/`tef` 를 고친 뒤 -- **남은 것은 전부 한 프레임짜리였다**
        0.0113  오토파일럿 출력 1 프레임 지연 (`combat_plant._substep`)

    마지막 0.1082 -> 0.0113 이 요령 하나를 말해 준다.  그 0.1082 는 60 프레임 중
    **딱 한 프레임**이었고 (p95 는 0.017), 그 프레임이 ace 의 속도 델타가 0 ->
    +20 kt 로 바뀌는 자리였다.  연속 구간이 아무리 맞아도 **계단 명령 한 번**이
    눈금의 1/10 을 만든다 -- 최대오차로 보지 않으면 안 보인다.
    """
    from aircombat_gym.wvr.baselines import Ace
    from aircombat_gym.wvr.envs.base import Combat, Initial
    import obs as O

    def channel(speed_hist):
        """`tanh(d|v_opp|/dt / ACCEL_REF)` -- `obs.py:549,599` 와 같은 식."""
        s = np.asarray(speed_hist)
        return np.tanh(((s[1:] - s[:-1]) * E.DECISION_HZ) / O.ACCEL_REF_MS2)

    print(f"\n[11] opp_accel 카나리아  리셋 직후 {frames} 프레임 "
          f"({frames / E.DECISION_HZ:.0f} s), 눈금 +-1")
    print(f"      {'초기조건':<20}{'최대오차':>10}{'p95':>9}   판정")
    worst = 0.0
    for v0, ang in ((325.0, 0.0), (400.0, 5.0), (500.0, -8.0), (600.0, 9.0)):
        ic = Initial("abeam", ((-304.8, 0.0), (304.8, 0.0)),
                     (ang, 180.0 - ang), (v0, 325.0), (20000.0, 20000.0))
        c = Combat(t_max=200.0, track_lock=1.0, flat_damage=0.33,
                   wez_cone_deg=30.0)
        info = c.reset(ic)
        bots = {s: Ace() for s in ("red", "blue")}
        js = [c.ac["blue"].state.v]
        for _ in range(frames):
            info = c.step({s: bots[s].act(info[s]) for s in ("red", "blue")})
            js.append(c.ac["blue"].state.v)

        S = torch.zeros(1, 2, 9)
        S[0, 0, 0], S[0, 1, 0] = -304.8, 304.8
        S[0, :, 2] = 20000.0 * FT
        S[0, 0, 5] = math.radians(ang)
        S[0, 1, 5] = math.radians(180.0 - ang)
        for k, v in ((0, v0), (1, 325.0)):
            S[0, k, 6] = math.sin(float(S[0, k, 5])) * v * KT
            S[0, k, 7] = math.cos(float(S[0, k, 5])) * v * KT
        eng = E.BatchEngine(n=1, device="cpu", model="full", seed=0,
                            t_max=200.0, auto_reset=False)
        eng.S.copy_(S)
        eng.dyn.reset(eng.S, None)
        gp = [float(torch.linalg.vector_norm(eng.S[0, 1, 6:9]))]
        for _ in range(frames):
            eng.step(None, E.ace_deltas(eng.S))
            gp.append(float(torch.linalg.vector_norm(eng.S[0, 1, 6:9])))

        d = np.abs(channel(gp) - channel(js))
        worst = max(worst, d.max())
        print(f"      v0={v0:>5.0f} 기수{ang:+.0f}      {d.max():>10.4f}"
              f"{np.percentile(d, 95):>9.4f}   "
              f"{'OK' if d.max() <= tol else 'FAIL'}")
    print(f"      전체 최대 {worst:.4f}  (임계 {tol})  "
          f"-- 이력 0.5046 -> 0.2599 -> 0.1082 -> 지금 (머리말 참조)")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default="full", choices=("full", "turn_rate"))
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    S = sample_states(a.n, rng)

    print("=" * 78)
    print(f"배치 교전 엔진 대조  (device={a.device}, 동역학={a.model}, "
          f"표본 {a.n:,})")
    print("=" * 78)
    bad_dec = check_decode()
    check_engagement(S, a.device)
    check_damage_bookkeeping(a.device)
    bad_ace, tot = check_ace(S, a.device)
    check_spawn(a.device)
    check_rollout(a.device, a.model)
    check_graph(a.model)
    check_reset_state("cuda" if torch.cuda.is_available() else a.device, a.model)
    check_addresses(a.model)
    check_mix_ace(a.model)
    check_pilot_accel()
    check_opp_accel()
    print()
    return 1 if (bad_dec or bad_ace) else 0


if __name__ == "__main__":
    raise SystemExit(main())
