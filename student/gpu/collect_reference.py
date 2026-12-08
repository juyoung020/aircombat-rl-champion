"""JSBSim F-16 조종면 수준 기준 궤적 수집 -- torch 재구현 대조용.

    python student/gpu/collect_reference.py            # 전부
    python student/gpu/collect_reference.py -d trim step   # 일부만
    python student/gpu/collect_reference.py --quick     # 스모크 (짧게)

**오토파일럿을 거치지 않는다.**  `JSBSimF16.set_controls(ail, ele, rud, thr)` 를
직접 때리고 1/120 s 마다 상태 200 채널을 전부 저장한다.  저장 대상은
`jsb_channels.py` 참조.

행 하나의 의미 (이게 제일 중요하다):

    set_controls(u_k) -> fdm.run() -> 읽기 = 행 k

JSBSim 은 한 프레임 안에서 `propagate`(이전 프레임 가속도로 적분) 를 **먼저** 돌리고
그 다음 FCS -> 공력 -> 가속도 순으로 계산한다.  그래서 행 k 의 위치·자세·속도는 이번
프레임에서 적분이 끝난 값이고, 같은 행의 힘·계수·가속도는 **그 상태에서** 계산된
값이다.  결과적으로

    행 k 의 (상태, 조종면) --공력--> 행 k 의 (힘, 가속도) --적분--> 행 k+1 의 상태

가 되어 한 행만 보면 정적 검증(공력 모델), 두 행을 보면 동적 검증(적분기) 이 된다.

주의: `u_k` 는 `fcs/*-cmd-norm` 이고 조종면 각도가 아니다.  그 사이에 f16.xml 의
FLCS(<flight_control>, 롤 레이트 명령 / g 명령 / 요 댐퍼 + PID 3 개) 가 들어 있고
이것도 포팅 대상이다.  중간 신호를 전부 같이 저장해 두는 이유가 그것이다.
"""
from __future__ import annotations

import sys as _sys
try:      # Windows 콘솔이 cp949 라 한글 출력이 깨진다
    _sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE.parent))

import jsb_channels as C  # noqa: E402

OUT = HERE.parent / "reference"
HZ = 120.0
DT = 1.0 / HZ


# =============================================================================
# 러너
# =============================================================================
def _make_backend():
    from aircombat_gym.core.backends.jsbsim_f16 import JSBSimF16
    return JSBSimF16(dt_physics=DT)


def run_case(backend, case: dict, channels) -> tuple[np.ndarray, int]:
    """한 케이스를 돌려 (n_rows, n_ch) float32 를 돌려준다.

    case:
      v0_kt, h0_ft, psi0_deg, seconds, ctrl -> (t, k, state) -> (a, e, r, thr)
    """
    backend._h0_ft = case["h0_ft"]
    backend.reset(x=0.0, y=0.0, psi=math.radians(case.get("psi0_deg", 0.0)),
                  v_kt=case["v0_kt"], h_ft=case["h0_ft"])
    fdm = backend._fdm
    props = [p for _, p in channels]
    n = int(round(case["seconds"] * HZ))
    buf = np.empty((n, len(props)), dtype=np.float32)
    ctrl = case["ctrl"]
    written = 0
    for k in range(n):
        t = k * DT
        a, e, r, thr = ctrl(t, k, fdm)
        backend.set_controls(a, e, r, thr)
        fdm.run()
        row = [fdm[p] for p in props]
        buf[k] = row
        written = k + 1
        # 지면 충돌/발산 -- JSBSim 은 여기서 NaN 을 뱉기 시작한다
        h = fdm["position/h-sl-ft"]
        if not math.isfinite(h) or h <= 100.0 or h > 120000.0:
            break
    return buf[:written], written


# =============================================================================
# 조종 입력 스케줄
# =============================================================================
def const(a=0.0, e=0.0, r=0.0, thr=0.5):
    return lambda t, k, fdm: (a, e, r, thr)


def step(axis: str, amp: float, t_step: float = 1.0, base_thr: float = 0.5):
    """t_step 까지 중립, 그 다음 한 축만 amp 로 고정."""
    idx = {"aileron": 0, "elevator": 1, "rudder": 2, "throttle": 3}[axis]

    def f(t, k, fdm):
        u = [0.0, 0.0, 0.0, base_thr]
        if t >= t_step:
            u[idx] = amp
        return tuple(u)
    return f


def doublet(axis: str, amp: float, t0: float = 1.0, width: float = 0.5,
            base_thr: float = 0.5):
    idx = {"aileron": 0, "elevator": 1, "rudder": 2}[axis]

    def f(t, k, fdm):
        u = [0.0, 0.0, 0.0, base_thr]
        if t0 <= t < t0 + width:
            u[idx] = amp
        elif t0 + width <= t < t0 + 2 * width:
            u[idx] = -amp
        return tuple(u)
    return f


def random_multi(seed: int, lo_s=1.0, hi_s=3.0, ail=1.0, ele=1.0, rud=0.5,
                 thr_lo=0.0, thr_hi=1.0, seconds=60.0):
    """1~3 초마다 네 축을 전부 새로 뽑는다.  값은 결정적(시드 고정)."""
    rng = np.random.default_rng(seed)
    hold, cur, tnext = [], None, 0.0
    t = 0.0
    while t < seconds + 5.0:
        u = (float(rng.uniform(-ail, ail)), float(rng.uniform(-ele, ele)),
             float(rng.uniform(-rud, rud)), float(rng.uniform(thr_lo, thr_hi)))
        d = float(rng.uniform(lo_s, hi_s))
        hold.append((t, t + d, u))
        t += d
    segs = hold

    def f(tt, k, fdm):
        for t0, t1, u in segs:
            if t0 <= tt < t1:
                return u
        return segs[-1][2]
    return f


def pull_and_hold(ele=-1.0, thr=1.0, t0=1.0):
    """최대 후퇴 스틱 유지 -- 받음각 제한기와 실속을 본다.

    부호: 이 저장소의 `set_controls` 규약은 "+ = pull" 이고 백엔드가 JSBSim 으로
    넘기면서 뒤집는다.  여기서는 규약대로 + 가 당김이다.
    """
    def f(t, k, fdm):
        return (0.0, ele if t >= t0 else 0.0, 0.0, thr)
    return f


# =============================================================================
# 데이터셋 정의
# =============================================================================
SPEEDS_TRIM = [250, 300, 350, 400, 450, 500, 550, 600, 650, 700]
SPEEDS_STEP = [300, 450, 600]


def ds_trim(quick: bool) -> list[dict]:
    """1. 트림/정상 직진 -- 중립 스틱 + 스로틀 고정.  추력-항력 균형의 기준선."""
    sec = 4.0 if quick else 10.0
    out = []
    for v in SPEEDS_TRIM:
        for thr in (0.5, 0.9):
            out.append(dict(tag=f"trim_v{v}_thr{thr:g}", v0_kt=float(v),
                            h0_ft=20000.0, seconds=sec, ctrl=const(thr=thr),
                            note="중립 스틱, 스로틀 고정, 20k ft"))
    return out


def ds_step(quick: bool) -> list[dict]:
    """2. 단축 계단 입력 -- 각 축의 조종 미분항과 모드를 분리해서 본다."""
    sec = 4.0 if quick else 8.0
    out = []
    plan = ([("aileron", a) for a in (0.2, 0.5, 1.0, -0.2, -0.5, -1.0)]
            + [("elevator", a) for a in (0.2, 0.5, 1.0, -0.2, -0.5, -1.0)]
            + [("rudder", a) for a in (0.5, 1.0, -0.5, -1.0)]
            + [("throttle", a) for a in (0.0, 0.25, 0.75, 1.0)])
    for v in SPEEDS_STEP:
        for axis, amp in plan:
            out.append(dict(tag=f"step_{axis}{amp:+g}_v{v}", v0_kt=float(v),
                            h0_ft=20000.0, seconds=sec,
                            ctrl=step(axis, amp, t_step=1.0),
                            note=f"1 s 까지 중립, 이후 {axis}={amp:+g} 유지"))
    return out


def ds_doublet(quick: bool) -> list[dict]:
    """2b. 더블릿 -- 계단은 발산하는 축(롤)에서 궤적이 금방 포화한다.  짧은 자극으로
    고유 모드(더치롤·단주기)를 깨끗하게 본다."""
    sec = 4.0 if quick else 10.0
    out = []
    for v in SPEEDS_STEP:
        for axis, amp, w in (("aileron", 0.5, 0.3), ("elevator", 0.5, 0.3),
                             ("rudder", 0.5, 0.5), ("elevator", 1.0, 0.2)):
            out.append(dict(tag=f"doublet_{axis}{amp:g}_w{w:g}_v{v}",
                            v0_kt=float(v), h0_ft=20000.0, seconds=sec,
                            ctrl=doublet(axis, amp, 1.0, w),
                            note=f"{axis} 더블릿 ±{amp:g}, 반폭 {w:g}s"))
    return out


def ds_random(quick: bool) -> list[dict]:
    """3. 복합 기동 -- 네 축 동시, 1~3 초마다 무작위, 60 초.  적분 누적 오차 검증용."""
    sec = 6.0 if quick else 60.0
    out = []
    for i, v in enumerate([300, 350, 400, 450, 500, 600]):
        out.append(dict(tag=f"rand_s{i}_v{v}", v0_kt=float(v), h0_ft=20000.0,
                        seconds=sec, ctrl=random_multi(1000 + i, seconds=sec),
                        note=f"시드 {1000+i}, 4 축 무작위, 1~3 s 유지"))
    # 조종면만 흔들고 스로틀은 고정 -- 추력 항을 분리하고 싶을 때
    for i, v in enumerate([350, 500]):
        out.append(dict(tag=f"rand_fixthr_s{i}_v{v}", v0_kt=float(v),
                        h0_ft=20000.0, seconds=sec,
                        ctrl=random_multi(2000 + i, thr_lo=0.8, thr_hi=0.8,
                                          seconds=sec),
                        note=f"시드 {2000+i}, 스로틀 0.8 고정"))
    # 순한 버전.  위 두 묶음은 엘리베이터 ±1 을 3 초씩 물려서 30~40 초에 지면에
    # 닿는 경우가 절반이다 -- 그건 그것대로 쓸모 있지만(이탈·충돌 재현), 적분
    # 누적오차를 60 초 끝까지 보려면 끝까지 나는 궤적이 따로 있어야 한다.
    for i, (v, h) in enumerate([(350, 25000.0), (450, 25000.0),
                                (550, 25000.0), (400, 20000.0)]):
        out.append(dict(tag=f"rand_mild_s{i}_v{v}_h{int(h)}", v0_kt=float(v),
                        h0_ft=h, seconds=sec,
                        ctrl=random_multi(3000 + i, ail=1.0, ele=0.4, rud=0.3,
                                          thr_lo=0.3, thr_hi=1.0, seconds=sec),
                        note=f"시드 {3000+i}, 엘리베이터 ±0.4 로 제한, 끝까지 비행"))
    return out


def ds_edge(quick: bool) -> list[dict]:
    """4. 포락선 가장자리 -- 고받음각·고하중·저속·고고도.  모델이 깨지는 자리."""
    sec = 6.0 if quick else 20.0
    out = []
    # 최대 후퇴 스틱 유지: 받음각 제한기가 걸리는 지점
    for v in (200, 250, 300, 450, 600):
        out.append(dict(tag=f"edge_fullpull_v{v}", v0_kt=float(v), h0_ft=20000.0,
                        seconds=sec, ctrl=pull_and_hold(1.0, 1.0),
                        note="1 s 후 최대 후퇴 스틱 + 풀 AB 유지"))
    # 최대 전방 스틱 (음의 하중배수)
    for v in (300, 500):
        out.append(dict(tag=f"edge_fullpush_v{v}", v0_kt=float(v), h0_ft=20000.0,
                        seconds=sec, ctrl=pull_and_hold(-1.0, 0.5),
                        note="1 s 후 최대 전방 스틱"))
    # 고받음각에서 롤·요 동시 -- 이탈(departure) 를 노린다
    for v in (220, 280):
        out.append(dict(tag=f"edge_departure_v{v}", v0_kt=float(v), h0_ft=20000.0,
                        seconds=sec,
                        ctrl=lambda t, k, fdm: (
                            (1.0, 1.0, 1.0, 1.0) if t >= 2.0
                            else (0.0, 1.0 if t >= 0.5 else 0.0, 0.0, 1.0)),
                        note="당김으로 받음각 세운 뒤 2 s 에 에일러론+러더 최대"))
    # 고도 끝
    for h in (5000.0, 30000.0):
        for v in (300, 550):
            out.append(dict(tag=f"edge_alt{int(h)}_v{v}", v0_kt=float(v),
                            h0_ft=h, seconds=sec, ctrl=pull_and_hold(1.0, 1.0),
                            note=f"{h:.0f} ft 에서 최대 후퇴 스틱"))
    # 아주 느린 속도에서 중립 -- 트림이 안 잡히는 구역
    for v in (160, 200):
        out.append(dict(tag=f"edge_slow_v{v}", v0_kt=float(v), h0_ft=20000.0,
                        seconds=sec, ctrl=const(thr=1.0),
                        note="중립 스틱 + 풀 AB, 트림 실패 구간"))
    return out


DATASETS = {
    "trim": ds_trim, "step": ds_step, "doublet": ds_doublet,
    "random": ds_random, "edge": ds_edge,
}


# =============================================================================
# 저장
# =============================================================================
def collect(names: list[str], quick: bool) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    backend = _make_backend()
    backend.reset(0.0, 0.0, 0.0, 450.0)
    fdm = backend._fdm
    channels, bad = C.probe(fdm)
    consts = {}
    for n, p in C.CONSTANTS:
        try:
            consts[n] = float(fdm[p])
        except Exception:
            consts[n] = None
    import jsbsim
    header = dict(
        jsbsim_version=jsbsim.__version__,
        python=sys.version.split()[0],
        dt_physics=DT, hz=HZ,
        row_semantics="set_controls(u_k) -> run() -> read = row k; "
                      "row k 의 힘/가속도는 row k 의 상태에서 계산된 값이고, "
                      "row k+1 의 상태를 만든다",
        unreadable=[p for _, p in bad],
        constants=consts,
    )

    for name in names:
        cases = DATASETS[name](quick)
        t0 = time.time()
        blocks, metas, cid = [], [], []
        for i, case in enumerate(cases):
            buf, n = run_case(backend, case, channels)
            blocks.append(buf)
            cid.append(np.full(n, i, dtype=np.int32))
            metas.append(dict(case_id=i, tag=case["tag"], v0_kt=case["v0_kt"],
                              h0_ft=case["h0_ft"], seconds=case["seconds"],
                              rows=int(n),
                              truncated=bool(n < int(round(case["seconds"] * HZ))),
                              note=case.get("note", "")))
        data = np.concatenate(blocks, axis=0)
        path = OUT / f"{name}.npz"
        # 전치해서 저장한다: 채널별로 연속 배치하면 시계열이 매끄러워 deflate 가
        # 훨씬 잘 먹는다 (측정: 행우선 16.3 MB -> 열우선 10.7 MB).
        # 읽을 때는 data.T 로 (n_rows, n_ch) 로 돌린다.
        np.savez_compressed(
            path,
            data=np.ascontiguousarray(data.T),
            case_id=np.concatenate(cid),
            channels=np.array([c for c, _ in channels]),
            props=np.array([p for _, p in channels]),
            meta=json.dumps(dict(header, dataset=name, cases=metas),
                            ensure_ascii=False),
        )
        mb = path.stat().st_size / 1e6
        trunc = sum(m["truncated"] for m in metas)
        print(f"{name:8s} cases={len(cases):3d} rows={len(data):7d} "
              f"ch={data.shape[1]} {mb:6.1f} MB  {time.time()-t0:5.1f}s  "
              f"truncated={trunc}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("-d", "--datasets", nargs="*", default=list(DATASETS))
    ap.add_argument("--quick", action="store_true", help="짧게 (스모크 테스트)")
    a = ap.parse_args()
    for n in a.datasets:
        if n not in DATASETS:
            raise SystemExit(f"모르는 데이터셋 {n}; 가능: {list(DATASETS)}")
    collect(a.datasets, a.quick)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
