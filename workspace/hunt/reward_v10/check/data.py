"""기록 궤적 읽기 -- 세 출처를 같은 꼴 (판 목록) 로.  보상 판별 검증용 (docs/리워드_설계_판10.md 6 절).

자료 지정 (`load_any`):
    <파일>.npz     record_traj.py 가 교수님 엔진 (CPU JSBSim) 에서 적은 판 -- 두 시점 (A · 뒤집은 B, 이름 끝 `~`) 을 다 낸다
    <폴더>         GPU 학습 리플레이 (`<실행>/replays/*.json`).  20 Hz 가 아닌 판 (stride 2) 은 선형 보간이라 근사값이다
    rec            C:/aircombat-ab/obs9/rec 의 39 채널 기록 (66k 시점).  마지막 스텝이 없어 결과 · 끝 상태를 추정한다

판 = dict(src, tag, S (T,2,9) [x y h phi theta psi vx vy vz], hp (T,2), trk (T,2), wez (T,2), outcome str, t_end, exact bool)
  축 1 의 0 = 배우는 쪽 (A), 1 = 상대.  행 k = 엔진 k 번째 스텝 뒤 상태 (행 0 = 출발).
"""
import glob
import json
import os

import numpy as np

KILL, DIED, MUTUAL, TIMEOUT = 1, 2, 3, 4
CODE = dict(kill=KILL, died=DIED, mutual=MUTUAL, timeout=TIMEOUT)
FLIP = dict(kill="died", died="kill", mutual="mutual", timeout="timeout")
REC = r"C:\aircombat-ab\obs9\rec"
FT = 0.3048


def flip(ep):
    e = dict(ep)
    for k in ("S", "hp", "trk", "wez"):
        e[k] = ep[k][:, ::-1].copy()
    e["outcome"] = FLIP[ep["outcome"]]
    e["tag"] = ep["tag"] + "~"
    return e


# ---------------------------------------------------------------- 새로 적은 판 (record_traj.py)
def load_traj(path):
    out = []
    for e in np.load(path, allow_pickle=True)["eps"]:
        r = e["rows"].astype(np.float64)
        red, blue = r[:, 1:10], r[:, 10:19]
        S = np.stack((red, blue), 1)
        hp, trk, wez = r[:, 19:21], r[:, 21:23], r[:, 23:25]
        if not e["a_is_red"]:
            S, hp, trk, wez = S[:, ::-1], hp[:, ::-1], trk[:, ::-1], wez[:, ::-1]
        nm = lambda p: os.path.basename(p).replace(".zip", "")          # noqa: E731
        out.append(dict(src="cpu", tag=f"{nm(e['a'])}|{nm(e['b'])}", S=S.copy(), hp=hp.copy(), trk=trk.copy(),
                        wez=wez.copy(), outcome=str(e["outcome"]), t_end=float(e["t"]), exact=True,
                        seed=int(e["seed"])))
    return out


# ---------------------------------------------------------------- obs9/rec (39 채널, 66k 시점, 마지막 스텝 없음)
def _eps39(a):
    """(N,39) 이어 붙인 것 -> 판 목록.  새 판 = 남은 시간이 늘어난 자리."""
    tr = a[:, 38]
    cut = np.flatnonzero(np.diff(tr) > 1.0) + 1
    return np.split(a, cut)


def _from39(o, tag):
    def side(b):
        x, y, h, vx, vy, vz = (o[:, b + i] for i in range(6))
        phi, th, psi = o[:, b + 9], o[:, b + 10], o[:, b + 11]
        return np.stack((x, y, h, phi, th, psi, vx, vy, vz), 1)
    S = np.stack((side(0), side(15)), 1).astype(np.float64)
    hp = o[:, 30:32].astype(np.float64)
    trk = o[:, 32:34].astype(np.float64)
    wez = o[:, 34:36].astype(np.float64)
    t_rem = float(o[-1, 38])
    alt = S[-1, :, 2] / FT
    vz = S[-1, :, 8] / FT
    out = np.abs(alt + vz * 0.05 - 20000.0) > 990.0
    # 마지막 스텝은 기록에 없다 (정책은 끝난 판의 관측을 안 받는다) -> 결과를 추정한다
    if t_rem <= 0.11:
        d = hp[-1, 0] - hp[-1, 1]
        oc = "kill" if d > 1e-6 else "died" if d < -1e-6 else "timeout"
    else:
        lo = hp[-1] <= 0.0166
        if lo[0] and lo[1]:
            oc = "mutual"
        elif lo[1]:
            oc = "kill" if hp[-1, 0] > 0.02 else "mutual"
        elif lo[0]:
            oc = "died" if hp[-1, 1] > 0.02 else "mutual"
        elif out[0] and out[1]:
            oc = "mutual"
        elif out[0]:
            oc = "died"
        elif out[1]:
            oc = "kill"
        else:
            oc = "?"
    # 끝 스텝을 마지막 줄의 복사로 채운다 (격추면 그 쪽 체력 0, 실격이면 그 쪽 고도를 띠 밖으로)
    S2 = np.concatenate((S, S[-1:]))
    hp2 = np.concatenate((hp, hp[-1:]))
    if t_rem > 0.11:
        if oc in ("kill", "mutual") and hp[-1, 1] <= 0.0166:
            hp2[-1, 1] = 0.0
        if oc in ("died", "mutual") and hp[-1, 0] <= 0.0166:
            hp2[-1, 0] = 0.0
        if hp2[-1].min() > 0:
            for i in (0, 1):
                if out[i]:
                    S2[-1, i, 2] = (20000.0 + np.sign(alt[i] - 20000.0) * 1001.0) * FT
    trk2 = np.concatenate((trk, trk[-1:]))
    wez2 = np.concatenate((wez, wez[-1:]))
    return dict(src="rec", tag=tag, S=S2, hp=hp2, trk=trk2, wez=wez2, outcome=oc,
                t_end=120.0 - t_rem + 0.05, exact=False)


def load_rec(only=None):
    out = []
    for f in sorted(glob.glob(os.path.join(REC, "rec_*.npy"))):
        nm = os.path.basename(f)[4:-4]
        if only and not any(k in nm for k in only):
            continue
        a = np.load(f).astype(np.float64)
        opp = nm.split("_", 1)[1] if "_" in nm else "mix"
        for ep in _eps39(a):
            if nm.endswith("self"):
                # 두 좌석이 한 줄씩 번갈아 적혔다 -- 판마다 첫 줄의 좌석만 (판을 먼저 갈라야 좌석 순서가 안 섞인다)
                ep = ep[0::2]
            if len(ep) < 40:
                continue
            e = _from39(ep, f"66k|{opp}")
            if (np.diff(e["hp"], axis=0) > 1e-6).any():      # 체력이 늘어나는 줄 = 좌석이 섞인 기록
                continue
            out.append(e)
    return out


# ---------------------------------------------------------------- GPU 학습 리플레이 (json, 속도 없음)
def _upsample(fr, c, stride):
    """stride 스텝마다 찍힌 프레임 -> 20 Hz (선형 보간, 각도는 풀어서, 깃발은 다음 프레임 값).  근사값이다."""
    if stride == 1:
        return fr
    t = fr[:, c["t"]]
    tt = np.arange(t[0], t[-1] + 1e-9, 0.05)
    out = np.zeros((len(tt), fr.shape[1]))
    near = np.clip(np.searchsorted(t, tt + 1e-9, side="left"), 0, len(t) - 1)
    for n, i in c.items():
        col = fr[:, i]
        if n.endswith(("_phi", "_theta", "_psi")):
            out[:, i] = np.interp(tt, t, np.unwrap(col))
        elif n in ("in_wez", "opp_in_wez", "own_a", "opp_a"):
            out[:, i] = col[near]
        else:
            out[:, i] = np.interp(tt, t, col)
    return out


def load_replays(folder, src):
    out = []
    for f in sorted(glob.glob(os.path.join(folder, "*.json"))):
        try:
            d = json.load(open(f, encoding="utf-8"))
        except (OSError, ValueError):                         # 학습이 돌려 쓰는 폴더라 읽는 사이에 지워질 수 있다
            continue
        c = {n: i for i, n in enumerate(d["cols"])}
        fr = np.asarray(d["frames"], dtype=np.float64)
        if len(fr) < 40:
            continue
        stride = int(d.get("stride", 1))
        fr = _upsample(fr, c, stride)

        def side(p):
            x, y, h = fr[:, c[p + "_x"]], fr[:, c[p + "_y"]], fr[:, c[p + "_h"]]
            v = np.gradient(np.stack((x, y, h), 1), 0.05, axis=0)                 # 속도는 위치 차분
            return np.stack((x, y, h, fr[:, c[p + "_phi"]], fr[:, c[p + "_theta"]], fr[:, c[p + "_psi"]],
                             v[:, 0], v[:, 1], v[:, 2]), 1)
        S = np.stack((side("own"), side("opp")), 1)
        hp = np.stack((fr[:, c["own_health"]], fr[:, c["opp_health"]]), 1)
        wez = np.stack((fr[:, c["in_wez"]], fr[:, c["opp_in_wez"]]), 1)
        trk = np.zeros_like(wez)
        for s in (0, 1):
            acc = 0.0
            for k in range(len(wez)):
                acc = acc + 0.05 if wez[k, s] > 0.5 else 0.0
                trk[k, s] = acc
        m = d["meta"]
        hp[-1] = (m["own_health"], m["opp_health"])
        if m["outcome"] in ("kill", "died", "mutual") and hp[-1].min() > 0 and float(m["t"]) < 119.9:
            # 격추도 시간초과도 아닌 끝 = 고도 실격.  stride 2 기록은 끝 프레임이 한 스텝 앞이라 띠 안에 찍혀 있다 --
            # 엔진의 끝 상태처럼 실격한 쪽 고도를 띠 밖으로 둔다
            for i in {"kill": (1,), "died": (0,), "mutual": (0, 1)}[m["outcome"]]:
                alt = S[-1, i, 2] / FT
                S[-1, i, 2] = (20000.0 + (1.0 if alt >= 20000.0 else -1.0) * max(1001.0, abs(alt - 20000.0))) * FT
        out.append(dict(src=src, tag=f"{src}|{m['opponent'].split('@')[0]}", S=S, hp=hp, trk=trk, wez=wez,
                        outcome=m["outcome"], t_end=float(m["t"]), exact=(stride == 1), meta=m,
                        file=os.path.basename(f)))
    return out


def load_any(specs):
    """자료 지정 목록 -> 판 목록.  feats.py 와 evalrw.py 가 같은 순서를 쓰게 여기 하나만 둔다."""
    eps = []
    for s in specs:
        if s == "rec":
            eps += load_rec()
        elif s.endswith(".npz"):
            e = load_traj(s)
            eps += e + [flip(x) for x in e]
        elif os.path.isdir(s):
            p = os.path.abspath(s)
            name = os.path.basename(os.path.dirname(p)) if os.path.basename(p) == "replays" else os.path.basename(p)
            eps += load_replays(p, name)
        else:
            raise SystemExit(f"모르는 자료 {s!r} (rec / <파일>.npz / <리플레이 폴더>)")
    return eps
