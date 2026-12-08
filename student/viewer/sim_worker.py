"""실험 탭의 시뮬 일꾼 -- 뷰어 서버가 띄워 두고 한 줄 JSON 요청 / 한 줄 JSON 응답으로 부린다 (12-01 사용자 "모델 골라 배치하고 시작하면 바로 전투, 다 기록").

엔진 둘 (`engine`):
  cpu (기본)  교수님 환경 그대로 (JSBSim F-16, `my_env_config.Task` -- `my_h2h` 와 같은 길).  120 초 한 판 약 5 초.
              빨강 · 파랑 아무 모델이나: 정책 zip (관측 판 무관, `my_network.load`) · "team:<폴더>" (policy.py 제출 폴더) · 봇
              (ace · pursuit · lead · circler · evader · bt · bt2 · bt3 · bt4 · `my_weird_bots` 의 봇들).
  gpu         학습과 같은 GPU 시뮬 (`gpu/vec.GpuVec`, 검증 `gpu/val_gpu` 의 상대 장치).  한 판 약 15 초 (학습과 GPU 를 나눠 쓸 때).
              좌석 0 은 이산 정책 zip 이어야 한다 -- 빨강이 zip 이 아니면 파랑을 좌석 0 에 앉히고 결과를 빨강 기준으로 되돌린다.

요청  {"engine", "red": {"spec", "label", "x", "y", "hdg", "kt", "health"}, "blue": {...}, "t_max", "seed", "name", "out_dir"}
응답  (실시간, 한 줄씩)  {"type": "start", "meta"} -> {"type": "frames", "k0", "frames"} 여러 번 (판 시간 1 초마다) ->
      {"type": "done", "meta"}  /  {"type": "error", "error"}.  CPU 는 계산하면서 보내고 (화면이 바로 시작), GPU 는 끝에 한 번에.

저장 (out_dir) -- 판 번호 (1, 2, 3, ...) 로:  0012.json  화면용 (메타 + 프레임)
                 0012.npz   학습 데이터용 -- 스텝마다 (빨강 · 파랑 순):
                   S (T, 2, 9)      스텝 전 상태 (x, y, 고도 m, phi, theta, psi, vx, vy, vz)
                   act (T, 2, 2)    그 상태에서 낸 기수 · 속도 델타 (도 · kt)
                   health (T, 2)    스텝 뒤 체력 · wez (T, 2) 스텝 전 사격 구역
                   raw (T, 2, 39)   cpu: 두 좌석이 받은 교수님 원시 관측 39 칸 (어느 관측 판이든 여기서 다시 만든다)
                   obs (T, D)       gpu: 좌석 0 정책 입력
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

_STUDENT = Path(__file__).resolve().parent.parent
# Main (s68) 과 같은 행동 격자 -- 기수 0.5 도 x 121 · 속도 0.5 kt x 81, 분리 머리 (hunt/s68/train.sh 와 같다)
_H = ",".join(f"{-30 + 0.5 * i:g}" for i in range(121))
_V = ",".join(f"{-20 + 0.5 * i:g}" for i in range(81))
os.environ.setdefault("AIRCOMBAT_ACTION_GRID", f"h={_H};v={_V}")
os.environ.setdefault("AIRCOMBAT_ACTION_FACTOR", "1")
os.environ.setdefault("AIRCOMBAT_ACE_ALT_HOLD", "1")
for _p in (str(_STUDENT), str(_STUDENT / "gpu"), str(_STUDENT.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import torch  # noqa: E402

KT = 0.514444
FT = 0.3048
DT = 0.05


# ============================================================================= 공통

def _result(oc: str, hr: float, hb: float, alt_end: tuple, t_end: float, t_max: float | None = None) -> dict:
    """빨강 기준 결과 (oc = win | loss | mutual | timeout) -- 교수님 규칙: 시간이 다 돼 둘 다 살아 끝난 판은 체력 차 0.02 이하면 무승부.
    둘 다 살아 있는데 시간 전에 끝난 판은 고도 실격뿐이다 (진 쪽이 실격, 둘 다면 동시 실격) -- GPU 기록은 스텝 앞 상태라
    마지막 프레임 고도가 실격선 바로 안쪽 (19,000.x ft) 으로 남아 `alt_end` 만으로는 못 가린다 (12-01 #16 실격 26 판이 판정 · 무로 찍혔다)."""
    alive = hr > 0 and hb > 0
    early = t_max is not None and t_end < float(t_max) - 0.5 * DT
    dq = alive and (early or any(abs(a - 20000.0) > 1000.0 for a in alt_end))
    # 12-02 새 대회 규칙: 시간 전에 둘 다 살아 끝나는 판에 도주 (학습 엔진은 좌석 0 이 30 초 도주하면 그 순간 패, `combat._flee`) 도 생겼다.
    # 마지막 프레임 (스텝 앞 상태) 고도가 둘 다 띠 안쪽 (+-950 ft) 이고 우리 (좌석 0) 가 졌으면 도주로 본다
    fled = dq and early and all(abs(a - 20000.0) < 950.0 for a in alt_end)
    w0, how = oc, "격추"
    if fled and w0 in ("win", "loss"):
        how = "도주 30 초"
    elif dq and w0 in ("win", "loss"):
        how = "고도 실격"
    elif dq and w0 == "mutual":
        w0, how = "draw", "동시 고도 실격"
    elif alive and w0 in ("win", "loss"):
        how = "판정"
        if abs(hr - hb) <= 0.02:
            w0, how = "draw", "판정 0.02 이하"
    if w0 == "timeout":
        w0, how = "draw", "시간초과 동점"
    if w0 == "mutual":
        w0, how = "draw", "동시 격추"
    return dict(red=w0, how=how, t=round(t_end, 2), health=[round(hr, 3), round(hb, 3)])


def _frames(S_, H_, A_, W_, k0: int = 0) -> dict:
    """화면용 프레임 -- `sim_report.frames_of` (뷰어 서버도 같은 함수로 격자 판을 연다)."""
    import sim_report
    return sim_report.frames_of(S_, H_, A_, W_, k0)


def _next_no(od: Path) -> int:
    """판 번호 -- 폴더의 0001.json ... 중 가장 큰 수 + 1 (요청은 한 번에 하나라 겹치지 않는다)."""
    got = [int(f.stem) for f in od.glob("[0-9][0-9][0-9][0-9].json")]
    return max(got, default=0) + 1


def _meta0(req, engine) -> dict:
    return dict(name=str(req.get("name") or ""), engine=engine, red=dict(req["red"]), blue=dict(req["blue"]),
                t_max=float(req.get("t_max", 120.0)), seed=int(req.get("seed", 0)))


def _save(req, engine, S_, H_, A_, W_, result, sim_s, extra: dict, info: dict) -> dict:
    n = S_.shape[0]
    od = Path(req["out_dir"])
    od.mkdir(parents=True, exist_ok=True)
    no = _next_no(od)
    eid = f"{no:04d}"
    fr = _frames(S_, H_, A_, W_)
    try:
        import sim_report
        report = sim_report.analyze(fr)
    except Exception as e:                                    # noqa: BLE001 -- 리포트가 안 돼도 판은 남긴다
        report = dict(error=f"{type(e).__name__}: {e}", items=[])
    meta = dict(id=eid, no=no, when=time.strftime("%m-%d %H:%M:%S"), **_meta0(req, engine),
                result=result, sim_s=round(sim_s, 2), steps=n, report=report, **info)
    rec = dict(meta=meta, frames=fr)
    (od / f"{eid}.json").write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
    np.savez_compressed(od / f"{eid}.npz", S=S_.astype(np.float32), health=H_.astype(np.float32),
                        act=A_.astype(np.float32), wez=W_, meta=json.dumps(meta, ensure_ascii=False), **extra)
    return rec


# ============================================================================= cpu -- 교수님 환경 (JSBSim)

_SIDE: dict = {}


def _cpu_side(spec: str):
    """화면 스펙 -> 봇 이름 (str) · ("team", act, decode, 모드) · SB3 정책.  같은 파일은 한 번만 읽는다."""
    import my_h2h
    import my_network
    import my_weird_bots  # noqa: F401  -- bt · bt2 · bt3 · bt4 와 이상한 봇들을 BY_NAME 에 더한다
    from aircombat_gym.wvr.baselines import BY_NAME
    if spec in BY_NAME or spec == "ace_hold":
        return spec
    p = spec[5:] if spec.startswith("team:") else spec
    key = (spec, os.path.getmtime(p) if os.path.exists(p) else 0)
    if key not in _SIDE:
        if spec.startswith("team:") or Path(p).is_dir():
            _SIDE[key] = my_h2h._team(p)
        else:
            # 우리 zip 은 제출 형식으로 내보내 그 폴더로 돈다 (실제 제출과 같은 길) -- 12-01: zip 을 바로 읽는 옛 길
            # (`my_selfplay.Driver`) 은 기수 · 속도 분리 머리 Main 을 다르게 풀어 결과가 달랐다 (teamB_turnfight 1.5 km 뒤:
            # 제출 폴더 · GPU 무승부, 옛 길 44 초 격추패).  내보내기가 안 되는 옛 모델만 옛 길로
            d = _export(p)
            if d is not None:
                _SIDE[key] = my_h2h._team(str(d))
            else:
                pol = my_network.load(p, "cpu").policy
                pol.set_training_mode(False)
                _SIDE[key] = pol
    return _SIDE[key]


#: 제출 형식 내보내기 보관 (out_dir/_export/<이름>_<mtime>) -- 요청마다 out_dir 로 정한다
EXPORT_DIR: Path | None = None


def _export(zp: str) -> Path | None:
    """zip -> 제출 폴더 (policy.py · wrappers.py · policy_net.zip).  같은 파일 · 같은 수정 시각이면 다시 안 만든다."""
    import subprocess
    if EXPORT_DIR is None:
        return None
    z = Path(zp)
    d = EXPORT_DIR / f"{z.stem}_{int(z.stat().st_mtime)}"
    if (d / "policy.py").is_file():
        return d
    if (d.parent / (d.name + ".fail")).is_file():
        return None
    d.parent.mkdir(parents=True, exist_ok=True)
    r = subprocess.run([sys.executable, str(_STUDENT / "my_submit.py"), str(z), str(d)], cwd=str(_STUDENT),
                       capture_output=True, text=True, encoding="utf-8", errors="replace",
                       env=dict(os.environ, PYTHONUTF8="1", CUDA_VISIBLE_DEVICES=""), timeout=300)
    if r.returncode != 0 or not (d / "policy.py").is_file():
        (d.parent / (d.name + ".fail")).write_text((r.stdout + r.stderr)[-3000:], encoding="utf-8")
        return None
    return d


class _AceHold:
    """교수님 ace 그대로, 고도 명령만 0 (학습 ace 와 같은 AIRCOMBAT_ACE_ALT_HOLD -- 원본은 고도를 따라가다 실격)."""
    name = "ace_hold"

    def __init__(self):
        from aircombat_gym.wvr.baselines import BY_NAME
        self.a = BY_NAME["ace"]()

    def reset(self):
        self.a.reset()

    def act(self, info=None, obs=None):
        h, v, _ = self.a.act(info, obs)
        return (h, v, 0.0)


class _Rec:
    """파랑 조종사를 감싸 받은 원시 관측 · 낸 델타를 남긴다."""

    def __init__(self, inner):
        self.inner = inner
        self.name = getattr(inner, "name", "pilot")
        self.obs = self.d = None

    def reset(self):
        if hasattr(self.inner, "reset"):
            self.inner.reset()

    def act(self, info=None, obs=None):
        d = self.inner.act(info, obs)
        self.obs = None if obs is None else np.asarray(obs, dtype=np.float32).copy()
        self.d = (float(d[0]), float(d[1]))
        return d


def _cpu_pilot(side, slot: str, env, det: bool):
    import my_h2h
    import my_selfplay
    from aircombat_gym.wvr.baselines import BY_NAME
    if side == "ace_hold":
        return _AceHold()
    if isinstance(side, str):
        b = BY_NAME[side]()
        b.name = side
        return b
    if isinstance(side, tuple) and side[0] == "team":
        return my_h2h._TeamPilot(side[1], side[2])
    return my_selfplay.Driver(my_selfplay._Slot(slot, side), env, deterministic=det)


def _s9(st) -> list:
    g = float(getattr(st, "gamma", 0.0) or 0.0)
    v = float(st.v)
    return [float(st.x), float(st.y), float(st.h_ft) * FT, float(st.phi), float(st.theta), float(st.psi),
            v * math.cos(g) * math.sin(st.psi), v * math.cos(g) * math.cos(st.psi), v * math.sin(g)]


CHUNK = 20          # 판 시간 1 초마다 화면으로


@torch.no_grad()
def run_cpu(req: dict, emit) -> dict:
    import my_network
    from my_env_config import Task
    from aircombat_gym.wvr.envs.base import Initial
    global EXPORT_DIR
    torch.set_num_threads(1)
    EXPORT_DIR = Path(req["out_dir"]) / "_export"
    red, blue = req["red"], req["blue"]
    t_max = float(req.get("t_max", 120.0))
    seed = int(req.get("seed", 0))
    torch.manual_seed(seed)
    rs, bs = _cpu_side(str(red["spec"])), _cpu_side(str(blue["spec"]))
    ic = Initial("lab", ((float(red["x"]), float(red["y"])), (float(blue["x"]), float(blue["y"]))),
                 (float(red["hdg"]), float(blue["hdg"])), (float(red["kt"]), float(blue["kt"])), (20000.0, 20000.0))
    holder = {}

    class Lab(Task):
        swap_seats = False

        def sample(self, rng):
            holder["blue"] = _Rec(_cpu_pilot(bs, "blue", self, True))
            return ic, holder["blue"]

    # 빨강이 이산 SB3 정책이면 이산 환경, 그 밖 (연속 · 잘게 자른 격자 · 제출 폴더 연속 · 봇) 은 연속 환경 -- 봇 델타가 격자로 깎이지 않게
    red_sb3 = not isinstance(rs, (str, tuple))
    red_disc = ((red_sb3 and not (my_network.is_continuous(rs) or my_network.is_quant(rs)))
                or (isinstance(rs, tuple) and rs[3] == "discrete"))
    env = Lab(action_mode="discrete" if red_disc else "continuous", seed=seed, selfplay=True, t_max=t_max)
    rp = _cpu_pilot(rs, "red", env, True)
    obs, info = env.reset(seed=seed)
    if hasattr(rp, "reset"):
        rp.reset()
    c = env._combat
    c.health["red"] = float(red.get("health", 1.0))
    c.health["blue"] = float(blue.get("health", 1.0))
    # 시계를 앞으로 돌려 시작 (시간을 외웠는지 보는 실험 -- 같은 배치를 "판이 이미 N 초 지난 것" 으로).  판은 그만큼 짧다
    c.t = float(req.get("start_t", 0.0) or 0.0)
    bp = holder["blue"]
    S, H, A, W, RAW = [], [], [], [], []
    emit(dict(type="start", meta=_meta0(req, "cpu")))
    sent = 0
    t0 = time.perf_counter()
    while True:
        last = env._last["red"]                      # 빨강 자리의 지금 판 자료 (봇이 읽는 것과 같다)
        S.append([_s9(c.ac["red"].state), _s9(c.ac["blue"].state)])
        W.append([bool(last.get("in_wez", False)), bool(last.get("opp_in_wez", False))])
        ro = np.asarray(obs, dtype=np.float32).copy()
        if red_sb3:
            rp.act(None, obs)
            a = rp.last[0]
        else:
            a = env.encode_action(rp.act(last, obs))
        dr = env.decode(a)
        obs, _r, term, trunc, info = env.step(a)
        bo = bp.obs if bp.obs is not None else np.zeros_like(ro)
        RAW.append([ro, bo if bo.shape == ro.shape else np.resize(bo, ro.shape)])
        A.append([[float(dr[0]), float(dr[1])], list(bp.d or (0.0, 0.0))])
        H.append([float(c.health["red"]), float(c.health["blue"])])
        if len(S) - sent >= CHUNK or term or trunc:
            emit(dict(type="frames", k0=sent, frames=_frames(S[sent:], H[sent:], A[sent:], W[sent:], sent)))
            sent = len(S)
        if term or trunc:
            break
    sim_s = time.perf_counter() - t0
    S_, H_, A_, W_ = (np.asarray(S, np.float32), np.asarray(H, np.float32), np.asarray(A, np.float32), np.asarray(W, bool))
    out = info.get("outcome", "timeout")
    oc = {"kill": "win", "died": "loss", "mutual": "mutual"}.get(out, "timeout")
    alt_end = (c.ac["red"].state.h_ft, c.ac["blue"].state.h_ft)
    result = _result(oc, float(H_[-1, 0]), float(H_[-1, 1]), alt_end, len(S) * DT, t_max - float(req.get("start_t", 0.0) or 0.0))
    return _save(req, "cpu", S_, H_, A_, W_, result, sim_s, dict(raw=np.asarray(RAW, np.float32)),
                 dict(red_mode="discrete" if red_disc else "continuous"))


# ============================================================================= gpu -- 학습 시뮬 (한 판 · 격자 여러 판)

_SD: dict = {}


def _st9(sd_) -> list:
    """{x, y, hdg, kt} -> (x, y, 고도 m, phi, theta, psi, vx, vy, vz)."""
    psi = math.radians(float(sd_.get("hdg", 0.0)))
    vv = float(sd_.get("kt", 450.0)) * KT
    return [float(sd_.get("x", 0.0)), float(sd_.get("y", 0.0)), 20000.0 * FT, 0.0, 0.0,
            math.atan2(math.sin(psi), math.cos(psi)), math.sin(psi) * vv, math.cos(psi) * vv, 0.0]


def _seat0(red, blue):
    """GPU 좌석 0 (관측을 만드는 쪽) = 정책 zip 인 쪽 -> ("red" | "blue")."""
    z = lambda s: str(s.get("spec", "")).lower().endswith(".zip")   # noqa: E731
    if z(red):
        return "red"
    if z(blue):
        return "blue"
    raise ValueError("GPU 엔진은 한쪽이 학습 모델 (zip) 이어야 한다 -- CPU 엔진은 아무 조합이나 된다")


@torch.no_grad()
def _gpu_batch(me_spec: str, foe_spec: str, S0: list, hp0: list, t_max: float, seed: int = 0, record_obs: bool = True,
               force: dict | None = None, full_obs_steps: int = 0) -> dict:
    """좌석 0 = `me_spec` (이산 zip), 좌석 1 = `foe_spec` 으로 판 N 개를 한 번에 (CUDA 그래프).  판마다 첫 판만 쓴다.
    S0 = [[좌석0 9 칸, 좌석1 9 칸], ...], hp0 = [[좌석0 체력, 좌석1 체력], ...].
    돌려주는 것 (좌석 순서): S (N, T, 2, 9) · H (N, T, 2) 스텝 뒤 체력 · A (N, T, 2, 2) · W (N, T, 2) · X (N, T, D) 좌석 0 정책 입력 ·
    L (N,) 판 길이 (스텝) · OC (N,) 결과 코드 (1 좌석 0 승 · 2 패 · 3 동시 · 4 시간초과) · v 관측 판 · sim_s.
    `force` = {n_pre (N,), red_d (Tp, N, 2) 좌석 0 (기수, 속도) 델타, foe_del (Tp, N, 2) 좌석 1 델타} 면 판마다 앞 `n_pre` 스텝은
    두 좌석 행동을 그 값으로 덮는다 (갈라 치기 -- 기록된 판을 처음부터 그대로 다시 밟아 중간 상태 · 관측 기억까지 똑같이 만든 뒤 놓아 준다)."""
    from gpu import val_gpu as VG  # (환경 변수 기본값을 여기서 깐다)
    from gpu import combat as C
    from gpu.vec import GpuVec
    import my_network as N
    dev = torch.device(os.environ.get("AIRCOMBAT_SIM_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu"))
    m = os.path.getmtime(me_spec)
    if _SD.get(me_spec, (None,))[0] != m:
        _SD[me_spec] = (m,) + tuple(VG._load_sd(me_spec))
    _m, sd, v = _SD[me_spec]
    bv = N.base_version(v)
    fs = "ace" if foe_spec == "ace_hold" else str(foe_spec)
    if fs not in VG.BOTS and not fs.lower().endswith(".zip") and not fs.startswith("team:") and not Path(fs).is_dir():
        raise ValueError(f"GPU 엔진에 없는 봇: {fs} -- CPU 엔진으로")
    fs = fs if (fs in VG.BOTS or fs.startswith("team:")) else ("team:" + fs if Path(fs).is_dir() else fs)
    n = len(S0)
    lg = VG.ValLeague([("foe", fs)], n, dev, bv)
    vec = GpuVec(lg.n, device=str(dev), t_max=t_max, seed=seed, league=lg, log_envs=0, bootstrap=False,
                 replay_env=None, obs_version=bv, obs_stack=N.frame_stack(v) if v == 10 else 1, obs_gap=N.frame_gap(v))
    g = VG._Group([sd], 0, n, dev, own=True)
    if g.cont:
        raise ValueError("GPU 엔진 좌석 0 은 이산 정책이어야 한다 -- 연속 모델은 CPU 엔진으로")
    eng = vec.eng
    S0t = torch.tensor(S0, device=eng.S.device, dtype=eng.S.dtype)
    orig = eng._spawn
    eng._spawn = lambda k: S0t.clone() if k == n else orig(k)
    vec.reset(seed=seed)
    eng._spawn = orig
    eng.health.copy_(torch.tensor(hp0, device=eng.health.device, dtype=eng.health.dtype))
    T = int(t_max / C.DT) + 2
    x0 = vec.pstack
    D = (x0[:, :g.d] if g.cols is None else x0.index_select(1, g.cols)).shape[1]
    rS = torch.zeros(T, n, 2, 9, device=dev)
    rH = torch.zeros(T, n, 2, device=dev)
    rA = torch.zeros(T, n, 2, 2, device=dev)
    rW = torch.zeros(T, n, 2, dtype=torch.bool, device=dev)
    rX = torch.zeros(T if record_obs else 1, n, D, dtype=torch.float16, device=dev)     # 바둑판 실험은 관측을 안 남긴다 (메모리)
    # 가치망 (크리틱) 입력 = 정책 입력 + 특권 칸 전부 -- 앞 `full_obs_steps` 스텝만 (12-01 크리틱이 승패를 맞히나)
    FS = max(1, int(full_obs_steps))
    rXF = torch.zeros(FS, n, x0.shape[1], dtype=torch.float16, device=dev)
    rDone = torch.zeros(T, n, dtype=torch.bool, device=dev)
    rOc = torch.zeros(T, n, dtype=torch.int8, device=dev)
    kk = torch.zeros(1, dtype=torch.long, device=dev)          # 기록 칸 (그래프 안에서 늘린다)
    act = torch.zeros(n, dtype=torch.int64, device=dev)
    force_err = None
    if force is not None:
        rd = np.asarray(force["red_d"], dtype=np.float32)
        Tp = max(1, rd.shape[0])
        ridx = _act_index_fn(g, dev)(rd[..., 0], rd[..., 1]).reshape(rd.shape[:2])
        dp_, dv_, _ = g.decode(torch.as_tensor(ridx.ravel(), device=dev))
        back = np.stack([dp_.float().cpu().numpy(), dv_.float().cpu().numpy()], -1).reshape(rd.shape)
        pre = np.arange(Tp)[:, None] < np.asarray(force["n_pre"])[None, :]
        force_err = float(np.abs(back - rd)[pre].max()) if pre.any() else 0.0     # 칸으로 되돌린 행동이 기록과 다른 정도 (0 이어야 한다)
        f_pre = torch.as_tensor(np.asarray(force["n_pre"], dtype=np.int64), device=dev)
        f_red = torch.as_tensor(ridx, device=dev)
        f_foe = torch.as_tensor(np.asarray(force["foe_del"], dtype=np.float32), device=dev).to(vec._foe_del_in.dtype)

    def step():
        # 한 스텝 전부 -- 고정 주소만 읽고 쓴다 (CUDA 그래프로 뜬다, `val_gpu.run` 과 같은 순서)
        S = eng.S
        rS.index_copy_(0, kk, S.float().unsqueeze(0))
        rW.index_copy_(0, kk, C.look_batch(S)["in_wez"].unsqueeze(0))
        x = vec.pstack
        xs = x[:, :g.d] if g.cols is None else x.index_select(1, g.cols)
        if record_obs:
            rX.index_copy_(0, kk, xs.half().unsqueeze(0))
        if full_obs_steps:
            rXF.index_copy_(0, kk.clamp(max=FS - 1), x.half().unsqueeze(0))
        act.copy_(g.act(x))
        if force is not None:
            kc = kk.clamp(max=Tp - 1)
            fm = kk < f_pre                                            # (n,) 아직 기록을 밟는 판
            act.copy_(torch.where(fm, f_red.index_select(0, kc).squeeze(0), act))
        dpsi, dv, _ix = g.decode(act)
        vec._act_in.copy_(act)
        vec._acts = vec._act_in
        vec._step_foe()
        if force is not None:
            fd = vec._foe_del_in
            fd[:, :2].copy_(torch.where(fm[:, None], f_foe.index_select(0, kc).squeeze(0), fd[:, :2]))
            vec._foe_act_in.copy_(vec._deltas_to_index(fd))
        a2 = torch.stack([torch.stack([dpsi.float(), dv.float()], -1), vec._foe_del_in[:, :2].float()], 1)   # (n, 2, 2)
        rA.index_copy_(0, kk, a2.unsqueeze(0))
        out = vec._body()
        vec._step_post(out)
        rH.index_copy_(0, kk, out["info"]["health"].float().unsqueeze(0))
        rDone.index_copy_(0, kk, out["done"].unsqueeze(0))
        rOc.index_copy_(0, kk, out["outcome"].to(torch.int8).unsqueeze(0))
        kk.add_(1).clamp_(max=T - 1)

    t0 = time.perf_counter()
    use_graph = dev.type == "cuda"
    cg = None
    for k in range(T - 1):
        if cg is not None:
            cg.replay()
        else:
            step()
            if use_graph and k >= 2:
                torch.cuda.synchronize()
                cg = torch.cuda.CUDAGraph()
                with torch.cuda.graph(cg):
                    step()                 # 녹화만 -- 실행은 다음 replay 부터
    if dev.type == "cuda":
        torch.cuda.synchronize()
    sim_s = time.perf_counter() - t0
    Tn = T - 1
    done = rDone[:Tn].cpu().numpy()                                # (T, n)
    has = done.any(0)
    L = np.where(has, done.argmax(0) + 1, Tn)
    ocs = rOc[:Tn].cpu().numpy()
    OC = np.where(has, ocs[np.clip(L - 1, 0, Tn - 1), np.arange(n)], 4)
    tr = lambda x: np.ascontiguousarray(np.swapaxes(x[:Tn].cpu().numpy(), 0, 1))   # noqa: E731  (T, n, ...) -> (n, T, ...)
    out = dict(S=tr(rS), H=tr(rH), A=tr(rA), W=tr(rW), X=tr(rX) if record_obs else None, L=L.astype(np.int32), OC=OC.astype(np.int8),
               v=int(v), sim_s=sim_s, t_max=float(t_max))
    out["force_err"] = force_err
    if full_obs_steps:
        out["XF"] = np.ascontiguousarray(np.swapaxes(rXF.cpu().numpy(), 0, 1))     # (n, FS, 122) -- 판 길이보다 길면 끝 칸에 마지막 값
    return out


def _act_index_fn(g, dev):
    """좌석 0 (기수, 속도) 델타 -> 그 정책의 칸 번호 (갈라 치기에서 기록된 행동을 칸으로 되돌린다).  기록 값이 격자 값이라 정확하다."""
    from gpu import combat as C
    if g.tab is not None:
        tab = g.tab.float().cpu().numpy()

        def f(dpsi, dv):
            dpsi, dv = np.asarray(dpsi, np.float32).ravel(), np.asarray(dv, np.float32).ravel()
            out = np.empty(len(dpsi), np.int64)
            for a in range(0, len(dpsi), 4096):
                d = (tab[None, :, 0] - dpsi[a:a + 4096, None]) ** 2 + (tab[None, :, 1] - dv[a:a + 4096, None]) ** 2
                out[a:a + 4096] = d.argmin(1)
            return out
        return f
    h, v = (x.float().cpu().numpy() for x in C._delta_grids(dev))

    def f(dpsi, dv):
        dpsi, dv = np.asarray(dpsi, np.float32).ravel(), np.asarray(dv, np.float32).ravel()
        ih = np.abs(h[None, :] - dpsi[:, None]).argmin(1)
        iv = np.abs(v[None, :] - dv[:, None]).argmin(1)
        return (ih * int(C.N_SPEED) + iv).astype(np.int64)
    return f


def _game(B: dict, i: int, seat0: str):
    """_gpu_batch 결과의 판 i -> 빨강 · 파랑 순 (S, H, A, W, 결과)."""
    L = int(B["L"][i])
    S_, H_, A_, W_ = B["S"][i, :L], B["H"][i, :L], B["A"][i, :L], B["W"][i, :L]
    oc = {1: "win", 2: "loss", 3: "mutual", 4: "timeout"}.get(int(B["OC"][i]), "timeout")
    if seat0 == "blue":
        S_, H_, A_, W_ = S_[:, ::-1].copy(), H_[:, ::-1].copy(), A_[:, ::-1].copy(), W_[:, ::-1].copy()
        oc = {"win": "loss", "loss": "win"}.get(oc, oc)
    res = _result(oc, float(H_[-1, 0]), float(H_[-1, 1]), (S_[-1, 0, 2] / FT, S_[-1, 1, 2] / FT), L * DT, B.get("t_max"))
    return S_, H_, A_, W_, res


@torch.no_grad()
def run_gpu(req: dict, emit) -> dict:
    red, blue = req["red"], req["blue"]
    seat0 = _seat0(red, blue)
    me, foe = (red, blue) if seat0 == "red" else (blue, red)
    B = _gpu_batch(str(me["spec"]), str(foe["spec"]), [[_st9(me), _st9(foe)]],
                   [[float(me.get("health", 1.0)), float(foe.get("health", 1.0))]],
                   float(req.get("t_max", 120.0)), int(req.get("seed", 0)))
    S_, H_, A_, W_, result = _game(B, 0, seat0)
    emit(dict(type="start", meta=_meta0(req, "gpu")))
    emit(dict(type="frames", k0=0, frames=_frames(S_, H_, A_, W_)))
    return _save(req, "gpu", S_, H_, A_, W_, result, B["sim_s"],
                 dict(obs=B["X"][0, :int(B["L"][0])], seat0=np.int8(0 if seat0 == "red" else 1), obs_version=np.int16(B["v"])),
                 dict(seat0=seat0, obs_version=B["v"]))


# ----------------------------------------------------------------------------- 격자 실험 (GPU)

def board_pos(center: dict, i: int, j: int, step: float) -> tuple:
    """빨강 (가운데) 기준 바둑판 교차점 (i = 오른쪽, j = 앞) -> 세계 좌표 (x, y)."""
    ch = math.radians(float(center["hdg"]))
    u, v = i * step, j * step
    return (float(center["x"]) + v * math.sin(ch) + u * math.cos(ch),
            float(center["y"]) + v * math.cos(ch) - u * math.sin(ch))


#: 같은 출발 반복의 흔들기 -- 위치 [m] · 기수 [도] (교차점 기체만)
REP_JIT_M, REP_JIT_DEG = 20.0, 0.5


def grid_spawns(req: dict) -> list:
    """바둑판 전체 스폰 -- 빨강 배치가 가운데, 파랑을 반폭 `half` · 간격 `step` 의 모든 교차점 (빨강 300 m 안은 뺀다) 에
    기수 `hstep` 간격 모든 방향 (빨강 기수 기준 상대 각) 으로.  swap 이면 같은 자리에 두 모델을 맞바꿔 한 번 더.
    `reps` 면 같은 출발을 그만큼 -- 두 번째부터 움직이는 쪽 (교차점 기체) 에 아주 작은 흔들기 (위치 +-`REP_JIT_M` · 기수 +-`REP_JIT_DEG`).
    교전은 작은 차이가 판 전체로 커져서 한 판짜리 결과는 잡음이 크다 (12-01 #16: 같은 기하를 다시 돌려도 43 % 가 뒤집힘) -- 반복해 평균한다.
    돌려주는 칸: {k, i, j, hrel, swap, rep, jx, jy, jh}  (i = 오른쪽 칸, j = 앞 칸, hrel = 파랑 기수 - 빨강 기수, j* = 흔들기 m · m · 도)."""
    half, step, hstep = float(req.get("half", 5000)), float(req.get("step", 1000)), float(req.get("hstep", 45))
    reps = max(1, int(req.get("reps", 1) or 1))
    N = int(round(half / step))
    hdgs = [round(h * hstep, 1) for h in range(max(1, int(round(360.0 / hstep))))]
    out = []
    rng = np.random.default_rng(int(req.get("seed", 0)) + 1201)
    for j in range(N, -N - 1, -1):
        for i in range(-N, N + 1):
            if math.hypot(i * step, j * step) < 300.0:
                continue
            for hr in hdgs:
                for sw in ((False, True) if req.get("swap", True) else (False,)):
                    for rp in range(reps):
                        jx, jy, jh = (0.0, 0.0, 0.0) if rp == 0 else (
                            round(float(rng.uniform(-REP_JIT_M, REP_JIT_M)), 1), round(float(rng.uniform(-REP_JIT_M, REP_JIT_M)), 1),
                            round(float(rng.uniform(-REP_JIT_DEG, REP_JIT_DEG)), 2))
                        out.append(dict(k=len(out), i=i, j=j, hrel=hr, swap=sw, rep=rp, jx=jx, jy=jy, jh=jh))
    return out


def cell_spawn(meta: dict, c: dict) -> tuple:
    """칸 -> (빨강 모델 자리, 파랑 모델 자리) {x, y, hdg}.  swap 이면 맞바꾼 자리."""
    cen = meta["center"]
    bx, by = board_pos(cen, c["i"], c["j"], float(meta["step"]))
    P1 = dict(x=float(cen["x"]), y=float(cen["y"]), hdg=float(cen["hdg"]) % 360.0)
    P2 = dict(x=round(bx + float(c.get("jx", 0.0)), 1), y=round(by + float(c.get("jy", 0.0)), 1),
              hdg=round((float(cen["hdg"]) + float(c["hrel"]) + float(c.get("jh", 0.0))) % 360.0, 2))
    return (P2, P1) if c["swap"] else (P1, P2)


GRID_CHUNK = int(os.environ.get("AIRCOMBAT_GRID_CHUNK", "600"))   # GPU 한 번에 도는 판 수 (600 판 기록 버퍼 약 100 MB) -- 병렬로 여러 프로세스면 줄인다


def arena_spawns(req: dict) -> list:
    """대회 출발 `n_arena` 판 -- 12-01 밤 교수님 대회 한 대진 5 판 (`templates/project_wvr/config.yaml` scenarios) 을 대진째로 되풀이.
    나란히 · 나란히 바꿈 · 추격 (빨강이 2 km 뒤) · 추격 바꿈 (파랑이 쫓음) · 정면.  출발은 교수님 `arena.initial` 을 그대로 불러
    `match.py` 와 같은 씨앗 (대진 i 의 j 번째 배치 = `match_seed0 + 3 i + j`, 기본 1,000,000 = 대회 공식 출발) 로 뽑는다 -- 공식 대진 1 번이면
    대회와 같은 다섯 출발.  빨강 = 우리 (교수님 `red`), 바꿈 판은 출발만 맞바꾼다.  돌려주는 칸: {k, rep, swap, scen, match, red, blue}."""
    import sys as _sys
    _d = str(_STUDENT.parent / "templates" / "project_wvr")
    if _d not in _sys.path:
        _sys.path.insert(0, _d)
    import arena as _AR
    cfg = _AR.load_config()
    n = max(1, int(req.get("n_arena", 128)))
    s0 = int(req.get("match_seed0", 1_000_000))
    plan = []
    for j, sc in enumerate(cfg["scenarios"]):
        plan.append((j, sc, False))
        if sc["swap"]:
            plan.append((j, sc, True))
    out = []
    k = 0
    i = 0
    while k < n:
        for j, sc, sw in plan:
            if k >= n:
                break
            ic = _AR.initial(sc, np.random.default_rng(s0 + i * len(cfg["scenarios"]) + j))
            xy, psi, v = (ic.xy[::-1], ic.psi_deg[::-1], ic.v_kt[::-1]) if sw else (ic.xy, ic.psi_deg, ic.v_kt)
            R = dict(x=float(xy[0][0]), y=float(xy[0][1]), hdg=round(float(psi[0]) % 360.0, 3), kt=round(float(v[0]), 2))
            B = dict(x=float(xy[1][0]), y=float(xy[1][1]), hdg=round(float(psi[1]) % 360.0, 3), kt=round(float(v[1]), 2))
            out.append(dict(k=k, rep=0, swap=sw, scen=sc["name"] + (" swapped" if sw else ""), match=i, red=R, blue=B))
            k += 1
        i += 1
    return out


def _simulate(req: dict, emit, cells: list, S0: list, hp0: list, force: list | None = None, post: list | None = None,
              acc: dict | None = None, tag: str = "") -> dict:
    """칸들을 GPU 로 `GRID_CHUNK` 판씩 돌려 칸마다 결과 · 리포트 코드를 채우고 궤적을 `acc` 에 쌓는다.
    `force` = 판마다 (n_pre, red_d (n_pre, 2), foe_del (n_pre, 2)) 면 앞부분을 기록대로 밟는다 (갈라 치기), `post` = 판마다 리포트를 볼 첫 스텝."""
    import sim_report
    red, blue = req["red"], req["blue"]
    seat0 = _seat0(red, blue)
    if seat0 != "red" and force is not None:
        raise ValueError("갈라 치기는 빨강이 학습 모델 (zip) 이어야 한다")
    me, foe = (red, blue) if seat0 == "red" else (blue, red)
    t_max = float(req.get("t_max", 120.0))
    if acc is None:
        acc = dict(segS=[], segH=[], segA=[], segW=[], lens=[], code_n={}, code_ev={}, red_w=0, blue_w=0, draws=0, sim_s=0.0, v=None,
                   ferr=None, seat0=seat0)
    n = len(cells)
    for a in range(0, n, GRID_CHUNK):
        b = min(n, a + GRID_CHUNK)
        emit(dict(type="progress", text=f"{tag}GPU {a + 1:,} ~ {b:,} / {n:,} 판 도는 중"))
        fz = None
        if force is not None:
            Tp = max(1, max(f[0] for f in force[a:b]))
            rd = np.zeros((Tp, b - a, 2), np.float32)
            fd = np.zeros((Tp, b - a, 2), np.float32)
            for ii, (npre, r_, f_) in enumerate(force[a:b]):
                rd[:npre, ii] = r_
                fd[:npre, ii] = f_
            fz = dict(n_pre=[f[0] for f in force[a:b]], red_d=rd, foe_del=fd)
        B = _gpu_batch(str(me["spec"]), str(foe["spec"]), S0[a:b], hp0[a:b], t_max, int(req.get("seed", 0)), record_obs=False, force=fz)
        acc["sim_s"] += B["sim_s"]
        acc["v"] = B["v"]
        if B.get("force_err") is not None:
            acc["ferr"] = max(acc["ferr"] or 0.0, B["force_err"])
        emit(dict(type="progress", text=f"{tag}{b:,} / {n:,} 판 끝 (GPU 누적 {acc['sim_s']:.0f} 초) -- 리포트"))
        for ii in range(b - a):
            c = cells[a + ii]
            S_, H_, A_, W_, res = _game(B, ii, seat0)
            c["result"] = dict(red=res["red"], how=res["how"], t=res["t"])
            p0 = min(int(post[a + ii]), len(S_) - 1) if post is not None else 0
            rep = sim_report.analyze(sim_report.frames_np(S_[p0:], H_[p0:], A_[p0:], W_[p0:]))
            c["codes"] = [[it["side"], it["code"], it["sev"]] for it in rep["items"]]
            seen = set()
            for it in rep["items"]:
                key = f"{it['side']}:{it['code']}"
                acc["code_ev"][key] = acc["code_ev"].get(key, 0) + 1
                seen.add(key)
            for key in seen:                    # 요약은 코드가 뜬 판 수 (한 판에 여러 번 떠도 한 번) -- 이벤트 수는 `codes_ev`
                acc["code_n"][key] = acc["code_n"].get(key, 0) + 1
            acc["red_w"] += res["red"] == "win"; acc["blue_w"] += res["red"] == "loss"; acc["draws"] += res["red"] == "draw"
            acc["segS"].append(S_.astype(np.float32)); acc["segH"].append(H_.astype(np.float32))
            acc["segA"].append(A_.astype(np.float32)); acc["segW"].append(W_.astype(bool)); acc["lens"].append(len(S_))
        del B
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return acc


def _save_grid(req: dict, cells: list, acc: dict, extra: dict) -> dict:
    """`_simulate` 로 돈 칸들 -> 기록 하나 (meta.kind = "grid", npz = 판들을 이어 붙인 S · health · act · wez, off)."""
    od = Path(req["out_dir"])
    od.mkdir(parents=True, exist_ok=True)
    while True:                         # 번호 예약 -- 병렬 프로세스가 같은 폴더에 써도 겹치지 않게 (json 을 배타적으로 먼저 만든다)
        no = _next_no(od)
        eid = f"{no:04d}"
        try:
            with open(od / f"{eid}.json", "x", encoding="utf-8") as f_:
                f_.write("{}")
            break
        except FileExistsError:
            continue
    t_max = float(req.get("t_max", 120.0))
    n = len(cells)
    summary = dict(n=n, red_win=int(acc["red_w"]), blue_win=int(acc["blue_w"]), draw=int(acc["draws"]), codes=acc["code_n"],
                   codes_ev=acc["code_ev"])
    if acc.get("ferr") is not None:
        summary["force_err"] = round(acc["ferr"], 6)
    if extra.get("layout") == "fork":
        summary["fork"] = fork_stats(cells)
    seat0, v = acc["seat0"], acc["v"]
    meta = dict(id=eid, no=no, kind="grid", when=time.strftime("%m-%d %H:%M:%S"), **_meta0(req, "gpu"),
                cells=cells, seat0=seat0, obs_version=v, sim_s=round(acc["sim_s"], 2),
                result=dict(red="grid", how=f"{extra.get('layout', 'board')} {n} 판", t=t_max, health=[0, 0]), summary=summary, **extra)
    (od / f"{eid}.json").write_text(json.dumps(dict(meta=meta), ensure_ascii=False), encoding="utf-8")
    off = np.concatenate([[0], np.cumsum(acc["lens"])]).astype(np.int64)
    np.savez_compressed(od / f"{eid}.npz", S=np.concatenate(acc["segS"]), health=np.concatenate(acc["segH"]),
                        act=np.concatenate(acc["segA"]), wez=np.concatenate(acc["segW"]), off=off,
                        seat0=np.int8(0 if seat0 == "red" else 1), obs_version=np.int16(v or 0),
                        meta=json.dumps(dict(meta, cells=None), ensure_ascii=False))
    return meta


def _run_cells(req: dict, emit, cells: list, S0: list, hp0: list, extra: dict, force: list | None = None,
               post: list | None = None) -> dict:
    return _save_grid(req, cells, _simulate(req, emit, cells, S0, hp0, force=force, post=post), extra)


#: 극좌표 바둑판 (12-01 사용자 "뽑기 알고리즘 개선 + 우리 모델이 내는 속도 범위 안에서 속도 랜덤") --
#: 거리는 가까울수록 촘촘 (옛 1 km 격자는 2 km 안 거리가 셋, 300 ~ 999 m 0 판, 판의 33 % 가 5 km 넘는 모서리)
POLAR_RNG_KM = (0.4, 0.6, 0.8, 1.0, 1.3, 1.7, 2.2, 3.0, 4.0, 5.0)
#: 빨강 (우리) 속도 띠 [kt] -- 기록 #15 · #16 의 우리 속도 (최저 280 ~ 295, 1 % 400, 99 % 650) 안.  느림 = 에너지 · 양력을 잃은 상태
SPEED_BANDS = ((300.0, 420.0), (420.0, 540.0), (540.0, 650.0))
BAND_KO = ("느림", "보통", "빠름")


def polar_geoms(req: dict, rng) -> list:
    """극좌표 배치 -- 거리 `POLAR_RNG_KM` x 방위 `bstep` 도 x 상대 기수 `hstep` 도.  칸 안에서 살짝 흩는다 (거리 +-8 % · 방위 +-bstep/3 · 기수 +-hstep/3,
    층화 무작위 -- 격자 점만 보지 않게).  빨강 절대 자리 · 기수도 판마다 무작위 (원점 0 이면 경기장 중심 방향 칸이 늘 대체값 (1, 0) 이다)."""
    bstep, hstep = float(req.get("bstep", 30)), float(req.get("hstep", 45))
    out = []
    for ri, rk in enumerate(req.get("ranges") or POLAR_RNG_KM):
        for bi in range(int(round(360.0 / bstep))):
            for hi in range(int(round(360.0 / hstep))):
                brg, hrel = bi * bstep, hi * hstep
                out.append(dict(geo=len(out), rng=float(rk), brg=brg, hrel=hrel,
                                r_m=round(float(rk) * 1000.0 * float(rng.uniform(0.92, 1.08)), 1),
                                b_d=round(brg + float(rng.uniform(-bstep / 3, bstep / 3)), 2),
                                h_d=round(hrel + float(rng.uniform(-hstep / 3, hstep / 3)), 2),
                                cx=round(float(rng.uniform(-8000, 8000)), 1), cy=round(float(rng.uniform(-8000, 8000)), 1),
                                ch=round(float(rng.uniform(0, 360)), 2)))
    return out


def polar_spawn(g: dict, rkt: float, bkt: float, jit: tuple = (0.0, 0.0, 0.0)) -> tuple:
    """배치 + 속도 -> (빨강 자리, 파랑 자리) {x, y, hdg, kt}.  `jit` = (위치 m, 위치 m, 기수 도) 흔들기 (파랑만)."""
    ch = math.radians(g["ch"])
    b = math.radians(g["ch"] + g["b_d"])
    R = dict(x=g["cx"], y=g["cy"], hdg=round(g["ch"] % 360.0, 2), kt=round(rkt, 1))
    B = dict(x=round(g["cx"] + g["r_m"] * math.sin(b) + jit[0], 1), y=round(g["cy"] + g["r_m"] * math.cos(b) + jit[1], 1),
             hdg=round((math.degrees(ch) + g["h_d"] + jit[2]) % 360.0, 2), kt=round(bkt, 1))
    return R, B


@torch.no_grad()
def run_polar(req: dict, emit) -> dict:
    """극좌표 바둑판 + 속도 띠 + 확인 단계 -- 기록 하나 (meta.layout = "polar").
    1 단계: 배치 (`polar_geoms`) 마다 빨강 속도를 띠 셋 (`SPEED_BANDS`) 에서 하나씩 무작위 -- 같은 배치를 느림 · 보통 · 빠름으로 짝지어 본다.  파랑은 `blue.kt` (450).
    2 단계 (`confirm` 개, 기본 120): 1 단계에서 많이 진 배치를 띠마다 `confirm_reps` 번 (기본 3) 흔들어 (위치 +-20 m · 기수 +-0.5 도 · 속도 +-5 kt) 다시 --
    한 판짜리 잡음 (#16 같은 출발 43 % 뒤집힘) 을 걸러 "반복해도 지는" 약점만 남긴다."""
    red, blue = req["red"], req["blue"]
    seat0 = _seat0(red, blue)
    if seat0 != "red":
        raise ValueError("극좌표 바둑판은 빨강이 학습 모델 (zip) 이어야 한다")
    rng = np.random.default_rng(int(req.get("seed", 0)) + 2026)
    # 속도 뽑기 -- `speed_q` (우리 모델이 학습 때 낸 속도의 0 ~ 100 % 분위 값, 0.5 % 간격 201 개) 를 주면 띠 = 분위 구간 `band_q`
    # (기본 0.5 ~ 10 · 10 ~ 90 · 90 ~ 99.5 %) 이고 띠 안에서도 학습 분포대로 (분위를 고르게 뽑아 속도로).  없으면 `SPEED_BANDS` 고르게
    sq = req.get("speed_q")
    band_q = [tuple(x) for x in (req.get("band_q") or ((0.5, 10.0), (10.0, 90.0), (90.0, 99.5)))]
    if sq:
        qgrid = np.linspace(0.0, 100.0, len(sq))
        sq = np.asarray(sq, dtype=float)
        bands = [(round(float(np.interp(a, qgrid, sq)), 1), round(float(np.interp(b, qgrid, sq)), 1)) for a, b in band_q]

        def draw(bi):
            return float(np.interp(rng.uniform(*band_q[bi]), qgrid, sq))
    else:
        bands = [tuple(x) for x in (req.get("bands") or SPEED_BANDS)]

        def draw(bi):
            return float(rng.uniform(*bands[bi]))
    bkt = float(blue.get("kt", 450.0))
    hp = [float(red.get("health", 1.0)), float(blue.get("health", 1.0))]
    geos = polar_geoms(req, rng)
    cells, S0, hp0 = [], [], []

    def add(g, band, rkt, stage, rep_, jit=(0.0, 0.0, 0.0)):
        R, B = polar_spawn(g, rkt, bkt, jit)
        cells.append(dict(k=len(cells), stage=stage, rep=rep_, geo=g["geo"], rng=g["rng"], brg=g["brg"], hrel=g["hrel"], band=band,
                          rkt=round(rkt, 1), red=R, blue=B, swap=False))
        S0.append([_st9(R), _st9(B)])
        hp0.append(list(hp))
    for g in geos:
        for bi in range(len(bands)):
            add(g, bi, draw(bi), 1, 0)
    if len(cells) > 6000:
        raise ValueError(f"1 단계 판이 너무 많다 ({len(cells)}) -- 방위 · 기수 간격을 키워라")
    acc = _simulate(req, emit, cells, S0, hp0, tag="[1 단계] ")
    # 2 단계 -- 많이 진 배치 (띠 셋 중 진 수, 같으면 가까운 것) 를 흔들어 다시
    K, R_ = int(req.get("confirm", 120)), int(req.get("confirm_reps", 3))
    lost = {}
    for c in cells:
        lost.setdefault(c["geo"], [0, c["rng"]])
        lost[c["geo"]][0] += c["result"]["red"] == "loss"
    pick = sorted((g for g, (nl, _) in lost.items() if nl > 0), key=lambda g: (-lost[g][0], lost[g][1]))[:K]
    n1 = len(cells)
    if pick and R_ > 0:
        cap = 6000 - n1
        pick = pick[:max(0, cap // (len(bands) * R_))]
        first = {(c["geo"], c["band"]): c for c in cells}
        for gi in pick:
            g = geos[gi]
            for bi in range(len(bands)):
                rkt0 = first[(gi, bi)]["rkt"]
                for rp in range(1, R_ + 1):
                    jit = (float(rng.uniform(-20, 20)), float(rng.uniform(-20, 20)), float(rng.uniform(-0.5, 0.5)))
                    add(g, bi, float(np.clip(rkt0 + rng.uniform(-5, 5), 250.0, 700.0)), 2, rp, jit)
        acc = _simulate(req, emit, cells[n1:], S0[n1:], hp0[n1:], acc=acc, tag="[2 단계 확인] ")
    extra = dict(layout="polar", ranges=list(req.get("ranges") or POLAR_RNG_KM), bstep=float(req.get("bstep", 30)),
                 speed_src=("학습 분포 분위 " + " · ".join(f"{a:g}~{b:g} %" for a, b in band_q)) if sq is not None else "고르게",
                 hstep=float(req.get("hstep", 45)), bands=[list(b) for b in bands], band_ko=list(BAND_KO), blue_kt=bkt,
                 n_geo=len(geos), confirm=len(pick), confirm_reps=R_)
    meta = _save_grid(req, cells, acc, extra)
    meta["summary"]["polar"] = polar_stats(cells, len(bands))
    (Path(req["out_dir"]) / f"{meta['id']}.json").write_text(json.dumps(dict(meta=meta), ensure_ascii=False), encoding="utf-8")
    return dict(meta=meta)


def polar_stats(cells: list, nb: int) -> dict:
    """속도 띠마다 승 · 무 · 패 (1 단계) 와 확인 단계 "반복해도 지는" 배치 수 (원판 포함 판의 2/3 이상 패)."""
    out = {}
    for bi in range(nb):
        c1 = [c for c in cells if c["stage"] == 1 and c["band"] == bi]
        n = max(1, len(c1))
        grp = {}
        for c in cells:
            if c["band"] == bi:
                grp.setdefault(c["geo"], []).append(c["result"]["red"])
        conf = [v for v in grp.values() if len(v) > 1]
        robust = sum(1 for v in conf if sum(x == "loss" for x in v) >= 2 * len(v) / 3)
        out[str(bi)] = dict(n=len(c1), win=round(sum(c["result"]["red"] == "win" for c in c1) / n, 3),
                            draw=round(sum(c["result"]["red"] == "draw" for c in c1) / n, 3),
                            loss=round(sum(c["result"]["red"] == "loss" for c in c1) / n, 3),
                            confirmed=len(conf), robust_loss=robust)
    return out


@torch.no_grad()
def run_grid(req: dict, emit) -> dict:
    """바둑판 전체 스폰 (`layout` board, 기본) · 대회 출발 (`layout` arena) · 극좌표 + 속도 띠 (`layout` polar) -- 기록 하나."""
    if req.get("layout") == "polar":
        return run_polar(req, emit)
    red, blue = req["red"], req["blue"]
    seat0 = _seat0(red, blue)
    layout = req.get("layout", "board")
    me, foe = (red, blue) if seat0 == "red" else (blue, red)
    hp = [float(me.get("health", 1.0)), float(foe.get("health", 1.0))]
    S0, hp0 = [], []
    if layout == "arena":
        cells = arena_spawns(req)
        for c in cells:
            s_me, s_foe = (c["red"], c["blue"]) if seat0 == "red" else (c["blue"], c["red"])
            S0.append([_st9(s_me), _st9(s_foe)])
            hp0.append(list(hp))
        extra = dict(layout="arena", n_arena=len(cells), match_seed0=int(req.get("match_seed0", 1_000_000)), rules="match5 1201")
    else:
        cells = grid_spawns(req)
        if not cells:
            raise ValueError("바둑판이 비었다")
        gmeta = dict(center=req["center"], step=float(req.get("step", 1000)))
        for c in cells:
            rp, bp = cell_spawn(gmeta, c)
            r_ = dict(rp, kt=red.get("kt", 450)); b_ = dict(bp, kt=blue.get("kt", 450))
            s_me, s_foe = (r_, b_) if seat0 == "red" else (b_, r_)
            S0.append([_st9(s_me), _st9(s_foe)])
            hp0.append(list(hp))
        half, step, hstep = float(req.get("half", 5000)), float(req.get("step", 1000)), float(req.get("hstep", 45))
        extra = dict(layout="board", half=half, step=step, hstep=hstep, N=int(round(half / step)), swap=bool(req.get("swap", True)),
                     reps=max(1, int(req.get("reps", 1) or 1)), center=req["center"])
    if len(cells) > 6000:
        raise ValueError(f"판이 너무 많다 ({len(cells)}) -- 6,000 판 아래로 (간격 · 기수 간격을 키우거나 반복을 줄여라)")
    return dict(meta=_run_cells(req, emit, cells, S0, hp0, extra))


def _ref_time(H_: np.ndarray, res: dict) -> float:
    """진 판의 기준 시각 [초] -- 격추 · 고도 실격 = 판 끝, 판정패 = 빨강 체력이 마지막으로 준 때."""
    L = len(H_)
    if res.get("how") == "판정":
        d = np.where(np.diff(H_[:, 0]) < -1e-6)[0]
        if len(d):
            return float(d[-1] + 1) * DT
    return L * DT


@torch.no_grad()
def run_fork(req: dict, emit) -> dict:
    """갈라 치기 (12-01 Neon High 자문 2-3 · 2-4) -- 기록 `src` 의 판 (기본 빨강이 진 판) 을 처음부터 기록 그대로 다시 밟아
    기준 시각 (`_ref_time`) `back` 초 전에서 놓아 준다.  놓기 직전 스텝의 빨강 기수 명령에 `perts` 도를 더해 갈래를 만든다 (0 = 그대로 -- 재현 확인).
    관측 기억 · 조종 상태까지 실제 교전 중 상태 그대로라, 지는 판이 "몇 초 전부터 이미 정해졌나" · "작은 차이로 빠져나갈 수 있었나" 를 잰다.
    `foe` 를 주면 놓아 준 뒤를 그 상대가 잇는다 (앞부분은 기록된 상대 행동 그대로)."""
    od = Path(req["out_dir"])
    src_id = f"{int(req['src']):04d}"
    rec = json.loads((od / f"{src_id}.json").read_text(encoding="utf-8"))["meta"]
    z = np.load(od / f"{src_id}.npz")
    if "off" not in z:
        raise ValueError("갈라 치기는 이어 붙인 격자 기록 (바둑판 · 대회 출발) 에서만")
    if rec.get("seat0", "red") != "red":
        raise ValueError("갈라 치기는 빨강이 학습 모델인 기록에서만")
    off, S, H, A = z["off"], z["S"], z["health"], z["act"]
    backs = [float(x) for x in req.get("backs", [5, 10, 20])]
    perts = [float(x) for x in req.get("perts", [0, -2, -1, 1, 2])]
    pick = req.get("pick", "loss")
    src_cells = [c for c in rec["cells"] if pick == "all" or c["result"]["red"] == pick]
    mx = int(req.get("max_src", 120))
    if len(src_cells) > mx:
        idx = np.linspace(0, len(src_cells) - 1, mx).round().astype(int)
        src_cells = [src_cells[i] for i in sorted(set(idx.tolist()))]
    red = dict(rec["red"])
    blue = dict(rec["blue"])
    if req.get("foe"):
        blue = dict(blue, spec=req["foe"], label=Path(str(req["foe"])).stem)
    sub = dict(req, red=red, blue=blue, t_max=float(rec.get("t_max", 120.0)), name=req.get("name") or f"#{rec['no']} 갈라 치기")
    cells, S0, hp0, force, post = [], [], [], [], []
    hp = [float(red.get("health", 1.0)), float(blue.get("health", 1.0))]
    for c in src_cells:
        k = int(c["k"])
        a, b = int(off[k]), int(off[k + 1])
        t_ref = _ref_time(H[a:b], c["result"])
        s0 = S[a]
        sp = [dict(x=round(float(s0[i, 0]), 1), y=round(float(s0[i, 1]), 1), hdg=round(math.degrees(float(s0[i, 5])) % 360.0, 2),
                   kt=round(float(np.sqrt((s0[i, 6:9] ** 2).sum())) / KT, 1)) for i in (0, 1)]
        for bk in backs:
            npre = int(round((t_ref - bk) / DT))
            if npre < 20 or npre >= b - a:
                continue
            for pt in perts:
                rd = A[a:a + npre, 0].copy()
                rd[-1, 0] = float(np.clip(rd[-1, 0] + pt, -30.0, 30.0))
                cells.append(dict(k=len(cells), src=rec["no"], src_k=k, src_result=c["result"], t_ref=round(t_ref, 2), back=bk,
                                  t_fork=round(npre * DT, 2), pert=pt, red=sp[0], blue=sp[1], swap=bool(c.get("swap", False)),
                                  i=c.get("i"), j=c.get("j"), hrel=c.get("hrel")))
                S0.append([[float(x) for x in s0[0]], [float(x) for x in s0[1]]])
                hp0.append(list(hp))
                force.append((npre, rd, A[a:a + npre, 1]))
                post.append(npre)
    if not cells:
        raise ValueError("갈라 칠 판이 없다 (고른 판이 없거나 기준 시각이 너무 이르다)")
    if len(cells) > 6000:
        raise ValueError(f"판이 너무 많다 ({len(cells)}) -- max_src · backs · perts 를 줄여라")
    extra = dict(layout="fork", src=rec["no"], src_name=rec.get("name"), backs=backs, perts=perts, pick=pick)
    return dict(meta=_run_cells(sub, emit, cells, S0, hp0, extra, force=force, post=post))


def fork_stats(cells: list) -> dict:
    """갈라 치기 요약 -- 기준 시각 몇 초 전 (back) 마다: 재현 (흔들기 0 이 원래 결과 그대로) · 흔든 갈래 패배율 · 빠져나감 (흔든 갈래 하나라도 안 짐)."""
    from collections import defaultdict
    g = defaultdict(list)
    for c in cells:
        g[(c["back"], c["src_k"])].append(c)
    out = {}
    for bk in sorted({c["back"] for c in cells}):
        rows = [v for (b_, _), v in g.items() if b_ == bk]
        same = [x for v in rows for x in v if x["pert"] == 0]
        shook = [x for v in rows for x in v if x["pert"] != 0]
        esc = sum(1 for v in rows if any(x["pert"] != 0 and x["result"]["red"] != "loss" for x in v))
        out[str(bk)] = dict(src=len(rows),
                            replay=round(sum(x["result"]["red"] == x["src_result"]["red"] for x in same) / max(1, len(same)), 3),
                            loss=round(sum(x["result"]["red"] == "loss" for x in shook) / max(1, len(shook)), 3),
                            escape=round(esc / max(1, len(rows)), 3))
    return out


# ============================================================================= 신경망 내부 (12-01)

_NN_OBS: dict = {}          # (기록 id, 칸) -> (정책 입력 (T, 108), 모델 spec)


def _nn_obs(od: Path, eid: str, k: int, emit) -> tuple:
    """기록의 판 하나 -> 그 판 프레임마다 우리 (빨강) 정책 입력.  기록된 두 쪽 행동을 처음부터 그대로 다시 밟아 (`_gpu_batch(force=...)`) 관측을 만든다
    (격자 기록은 관측을 안 남긴다).  한 번 만들면 기억해 둔다."""
    key = (eid, int(k))
    if key in _NN_OBS:
        return _NN_OBS[key]
    rec = json.loads((od / f"{eid}.json").read_text(encoding="utf-8"))["meta"]
    z = np.load(od / f"{eid}.npz")
    if rec.get("seat0", "red") != "red" or not str(rec["red"].get("spec", "")).lower().endswith(".zip"):
        raise ValueError("빨강이 학습 모델 (zip) 인 기록만 -- 신경망을 볼 모델이 빨강이다")
    if "off" in z:
        a, b = int(z["off"][int(k)]), int(z["off"][int(k) + 1])
    else:
        a, b = 0, int(z["S"].shape[0])
        if "obs" in z and int(z["obs"].shape[0]) == b:            # GPU 보통 기록 -- 정책 입력을 남겼다
            v = (np.asarray(z["obs"], np.float32), rec["red"]["spec"], 0.0, z["act"][:, 0, 0])
            _NN_OBS[key] = v
            return v
        if "raw" in z:                                             # CPU (대회 환경) 기록 -- 원시 39 칸에서 조종사와 같은 판 11 · 13 변환을 차례로
            import interp_net as _IN
            if _IN.load_policy(str(rec["red"]["spec"])).n_obs >= 129:
                import my_observation_v13 as O11                   # 판 13 (출발 7 칸, 12-02)
            else:
                import my_observation_v11 as O11
            st_ = O11.State()
            st_.reset()
            rows_ = []
            for t in range(b):                                     # 제출 정책 (`my_submit` policy.py) 과 같은 순서: 관측 -> 행동 -> note_action
                rows_.append(st_(z["raw"][t, 0]))
                st_.note_action(np.array([z["act"][t, 0, 0] / 30.0, z["act"][t, 0, 1] / 20.0], dtype=np.float32))
            X = np.stack(rows_).astype(np.float32)
            v = (X, rec["red"]["spec"], 0.0, z["act"][:, 0, 0])
            _NN_OBS[key] = v
            return v
    S, A = z["S"][a:b], z["act"][a:b]
    L = b - a
    blue = rec["blue"]
    if rec.get("cells") is not None and rec.get("layout") == "fork":
        blue = dict(blue)
    emit(dict(type="progress", text=f"#{rec['no']}-{k} 판 {L * DT:.0f} 초를 기록대로 다시 밟아 정책 입력을 만드는 중"))
    hp = [float(rec["red"].get("health", 1.0)), float(rec["blue"].get("health", 1.0))]
    B = _gpu_batch(str(rec["red"]["spec"]), str(blue["spec"]), [S[0].tolist()], [hp], float(rec.get("t_max", 120.0)), 0, record_obs=True,
                   force=dict(n_pre=[L], red_d=A[:, 0][:, None, :], foe_del=A[:, 1][:, None, :]))
    X = np.asarray(B["X"][0, :L], np.float32)
    drift = float(np.abs(B["S"][0, :L, :, :2] - S[:, :, :2]).max())
    v = (X, rec["red"]["spec"], drift, A[:, 0, 0])
    if len(_NN_OBS) > 16:
        _NN_OBS.pop(next(iter(_NN_OBS)))
    _NN_OBS[key] = v
    return v


@torch.no_grad()
def run_nn(req: dict, emit) -> dict:
    """실험 탭 "신경망" -- 기록 `id` 의 판 `k` (보통 기록은 0) 프레임 `f` 에서 우리 정책망 안: 출력 분포 · 고른 기수 · 속도,
    입력 기여 (Captum Integrated Gradients, 평균 상태 기준), 1 · 2 층 활성, 고른 기수를 민 · 막은 뉴런, SAE 특징 (있으면)."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools_v11"))
    import interp_net as IN
    od = Path(req["out_dir"])
    eid = f"{int(req['id']):04d}"
    got = _nn_obs(od, eid, int(req.get("k", 0)), emit)
    X, spec = got[0], got[1]
    f = max(0, min(int(req.get("f", 0)), len(X) - 1))
    net, wsrc = None, Path(spec).stem
    rec = json.loads((od / f"{eid}.json").read_text(encoding="utf-8"))["meta"]
    if rec.get("engine") == "cpu":
        # CPU 기록은 그때 제출 형식으로 내보낸 가중치로 돌았다 (`_export/<이름>_<zip 수정 시각>`) -- 기록 시각 앞의 가장 최근 것
        t_rec = (od / f"{eid}.json").stat().st_mtime
        cands = []
        for d_ in (od / "_export").glob(f"{Path(spec).stem}_*"):
            try:
                mt = int(d_.name.rsplit("_", 1)[1])
            except ValueError:
                continue
            if mt <= t_rec + 1 and (d_ / "policy_net.zip").is_file():
                cands.append((mt, d_))
        if cands:
            d_ = max(cands)[1]
            net, wsrc = IN.load_policy_export(str(d_ / "policy_net.zip")), d_.name
    if net is None:
        net = IN.load_policy(spec)
    if net.n_obs >= 129:                            # 판 13 -- 판 11 108 칸 + 출발 7 칸 (12-02)
        import my_observation_v13 as O11
    else:
        import my_observation_v11 as O11
    if req.get("all"):                              # 판 전체 -- 화면이 재생하며 스텝마다 그린다
        rep_ = IN.game_report(net, X, list(O11.NAMES)[:X.shape[1]], IN.load_sae(spec))
        hd_all = np.frombuffer(__import__("base64").b64decode(rep_["ch"]), dtype=np.int16)
        hdv = net.hd_grid.numpy()[hd_all]
        recd = np.asarray(got[3], np.float32)[:len(hdv)]
        rep_.update(id=eid, k=int(req.get("k", 0)), model=wsrc, drift=round(got[2], 3),
                    match=round(float(np.mean(np.abs(hdv - recd) < 0.26)), 3), rec_hd=[round(float(v), 1) for v in recd])
        rep_["spawn"] = IN.spawn_reliance(net, X, ig_rows=0)      # 출발 7 칸 참조 (판 13 만, 아니면 None)
        return dict(meta=rep_)
    key = (eid, int(req.get("k", 0)), "match", wsrc)
    if key not in _NN_OBS:                         # 복원 확인: 이 관측으로 망이 고르는 기수 == 기록된 기수 명령 인 프레임 비율
        hd = net.hd_grid[net(torch.tensor(X))[:, :net.nh].argmax(1)].numpy()
        _NN_OBS[key] = float(np.mean(np.abs(hd - np.asarray(got[3], np.float32)[:len(hd)]) < 0.26))
    with torch.enable_grad():
        rep_ = IN.frame_report(net, X[f], list(O11.NAMES)[:X.shape[1]], IN.load_sae(spec))
    rep_.update(id=eid, k=int(req.get("k", 0)), f=f, n=len(X), model=wsrc, drift=round(got[2], 3), match=round(_NN_OBS[key], 3),
                rec_hd=round(float(got[3][f]), 2))
    return dict(meta=rep_)


# ============================================================================= 입출력

#: 검증 상대 6 (대회 상대 team*) -- 바둑판을 상대마다 하나씩 돌릴 때 (`foes: "team6"`).  검증 전용이라 약점 찾기 (평가) 에만 쓴다
TEAM6_DIR = Path("C:/aircombat-ab/comp/results/round3.zips")


def run_grid_foes(req: dict, emit) -> dict:
    """같은 바둑판을 상대 여럿에게 차례로 -- 상대마다 기록 하나 (뷰어 바둑판 · `board_weakness.py` 여러 기록 합치기 그대로).
    `foes` = "team6" 이거나 spec 목록.  돌려주는 meta 는 마지막 기록 것에 `batch` (기록 번호들) 를 붙인다."""
    foes = req["foes"]
    if foes == "team6":
        foes = [str(p).replace("\\", "/") for p in sorted(TEAM6_DIR.glob("*.zip"))]
    metas = []
    for n_, spec in enumerate(foes):
        emit(dict(type="progress", text=f"상대 {n_ + 1} / {len(foes)}: {Path(spec).stem}"))
        sub = dict(req, blue=dict(req["blue"], spec=spec, label=Path(spec).stem), foes=None,
                   name=(f"{req.get('name') or ''} vs {Path(spec).stem}").strip())
        metas.append(run_grid(sub, lambda o, k=n_: emit(dict(o, text=f"[{k + 1}/{len(foes)} {Path(spec).stem}] {o.get('text', '')}"))
                              if o.get("type") == "progress" else emit(o))["meta"])
    last = dict(metas[-1])
    last["batch"] = [dict(id=m["id"], no=m["no"], blue=m["blue"].get("label"), summary=m["summary"]) for m in metas]
    # 앞 상대들의 기록도 목록 (index.jsonl) 에 올라가게 -- 칸은 빼고
    return dict(meta=last, more=[{k: v for k, v in m.items() if k != "cells"} for m in metas[:-1]])


def run(req: dict, emit) -> dict:
    if req.get("kind") == "nn":
        return run_nn(req, emit)
    if req.get("kind") == "fork":
        return run_fork(req, emit)
    if req.get("kind") == "grid":
        return run_grid_foes(req, emit) if req.get("foes") else run_grid(req, emit)
    return run_gpu(req, emit) if str(req.get("engine", "cpu")) == "gpu" else run_cpu(req, emit)


def _emit(o: dict) -> None:
    print(json.dumps(o, ensure_ascii=False), flush=True)


def main() -> None:
    _emit(dict(ready=True))
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            rec = run(json.loads(line), _emit)
            _emit(dict(type="done", ok=True, meta=rec["meta"], more=rec.get("more") or []))
        except Exception as e:                                # noqa: BLE001
            _emit(dict(type="error", ok=False, error=f"{type(e).__name__}: {e}", trace=traceback.format_exc()[-2000:]))


if __name__ == "__main__":
    main()
