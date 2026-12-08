"""판 9 `State` 계약 검사 (CPU, 기록한 원시 관측으로).

    python student/tools_obs9/check.py [--rec <rec_*.npy 폴더>]

    1  출력 모양 · float32 · 유한 · 범위
    2  판 경계 (위치 점프) 를 스스로 감지하고, 그 뒤 출력이 새 `State` 로 그 판만 돌린 것과 같다
    3  `reset()` 뒤 출력이 새 `State` 와 같다
    4  장면 전체를 수직축으로 돌리고 평행이동해도 출력이 같다 (절대 방위 · 절대 위치가 새지 않는다)
    5  좌석을 뒤바꾸면 (`obs.mirror`) 나 · 상대 짝 칸이 서로 바뀐다
    6  39 채널의 실제 값으로 만든 칸이 판 8 의 차분 재구성과 같은 양을 가리킨다 (상관)
    7  상대 명령 추정 (연속값) 을 문턱으로 자르면 판 3 추정기의 세 값과 스텝마다 같다
    8  명령 눈금: 오토파일럿 이득이 교수님 값과 같고, 잘게 자른 격자의 값 (1 · 2.5 · 3.5 · 30 도) 이 뱅크 목표
       눈금 (0.25 · 0.625 · 0.875 · 1) 으로 찍힌다.  9 칸 번호와 `[-1, 1]` 두 칸 배열이 같은 관측을 낸다
    9  `docs/관측_판9_설계.md` 4 절 표의 칸 번호 · 이름이 `NAMES` 와 같다
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
STUDENT = os.path.dirname(HERE)
ROOT = os.path.dirname(STUDENT)
sys.path.insert(0, ROOT)
sys.path.insert(0, STUDENT)

import my_observation_v3 as V3  # noqa: E402
import my_observation_v8 as V8  # noqa: E402
import my_observation_v9 as V9  # noqa: E402
from aircombat_gym.wvr import obs as O  # noqa: E402

DEF_REC = os.path.join(os.environ.get("AIRCOMBAT_OBS9_DATA", "C:/aircombat-ab/obs9"), "rec")
I = {n: i for i, n in enumerate(V9.NAMES)}


def run(raw, acts, state=None):
    s = state or V9.State()
    out, new = [], []
    for o, a in zip(raw, acts):
        out.append(s(o))
        new.append(s.new_episode)
        s.note_action(a if np.ndim(a) else int(a))
    return np.array(out), np.array(new)


def transform(raw, ang: float, dx: float, dy: float):
    """장면을 수직축으로 `ang` [rad, 시계방향] 돌리고 (dx, dy) 옮긴다."""
    r = raw.copy()
    c, s = np.cos(ang), np.sin(ang)
    for b in (0, 15):
        x, y = raw[:, b + 0], raw[:, b + 1]
        r[:, b + 0], r[:, b + 1] = c * x + s * y + dx, -s * x + c * y + dy
        vx, vy = raw[:, b + 3], raw[:, b + 4]
        r[:, b + 3], r[:, b + 4] = c * vx + s * vy, -s * vx + c * vy
        r[:, b + 11] = raw[:, b + 11] + ang
    return r


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rec", default=DEF_REC)
    args = ap.parse_args()
    raw = np.load(sorted(glob.glob(os.path.join(args.rec, "rec_*.npy")))[0]).astype(np.float32)
    jump = np.where(np.linalg.norm(np.diff(raw[:, :3], axis=0), axis=1) > 5 * 335 * 0.05)[0] + 1
    raw = raw[:jump[2] if len(jump) > 2 else len(raw)]          # 앞 세 판
    rng = np.random.default_rng(0)
    acts = rng.integers(0, 9, len(raw))
    ok = True

    def report(k, name, cond, extra=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"[{k}] {'통과' if cond else '실패'}  {name}  {extra}")

    X, new = run(raw, acts)
    report(1, "모양 · float32 · 유한 · 범위",
           X.shape == (len(raw), V9.DIM) and X.dtype == np.float32 and np.isfinite(X).all() and np.abs(X).max() <= 1.5,
           f"DIM {V9.DIM}, |값| 최대 {np.abs(X).max():.3f}")

    b = int(jump[0])
    X2, _ = run(raw[b:], acts[b:])
    report(2, "판 경계 감지 + 새 State 와 같음", new[b] and new.sum() == 2 and np.array_equal(X[b:], X2),
           f"감지 {np.where(new)[0].tolist()} (기대 {jump[:2].tolist()})")

    s = V9.State()
    run(raw[:500], acts[:500], s)
    s.reset()
    X3, _ = run(raw[b:b + 500], acts[b:b + 500], s)
    report(3, "reset() 뒤 새 State 와 같음", np.array_equal(X3, X2[:500]))

    Xr, _ = run(transform(raw.astype(np.float64), 1.234, 3000.0, -2000.0).astype(np.float32), acts)
    dmax = np.abs(Xr - X).max(0)
    worst = int(dmax.argmax())
    report(4, "수직축 회전 · 평행이동 불변", dmax.max() < 2e-2,
           f"최대 차 {dmax.max():.4f} ({V9.NAMES[worst]}), 중앙 {np.median(dmax):.5f}")

    Xm, _ = run(np.array([O.mirror(o) for o in raw]), acts)
    pairs = [(n, "opp_" + n[4:]) for n in V9.NAMES if n.startswith("own_") and "opp_" + n[4:] in I]
    pairs += [(n, n[:-3] + "opp") for n in V9.NAMES if n.endswith("_own") and n[:-3] + "opp" in I]
    d = max(max(np.abs(X[:, I[a]] - Xm[:, I[b_]]).max(), np.abs(X[:, I[b_]] - Xm[:, I[a]]).max()) for a, b_ in pairs)
    report(5, f"좌석 뒤바꿈: 나 · 상대 짝 {len(pairs)} 쌍", d < 2e-3, f"최대 차 {d:.5f}")

    # 6 -- 실제 값 칸 대 판 8 의 차분 재구성 (같은 행동, 같은 판).  7 -- 상대 명령 추정을 자르면 판 3 과 같다
    s8, s9 = V8.State(), V9.State()
    X8, snap_ok = [], True
    for o, a in zip(raw, acts):
        X8.append(s8(o))
        s8.note_action(int(a))
        s9(o)
        s9.note_action(int(a))
        c = s9.core
        mine = np.stack([[V3._snap(v, V3.EST_BANK_THR) for v in c.opp_cmd[:, 0]],
                         [V3._snap(v, V3.EST_ACC_THR) for v in c.opp_cmd[:, 1]]], 1)
        snap_ok &= np.array_equal(mine, c.opp_hist) and np.array_equal(c.opp_hist, s8.opp_hist)
    X8 = np.array(X8)
    J = {n: i for i, n in enumerate(V8.NAMES)}
    first = np.zeros(len(raw), dtype=bool)
    first[0] = True
    first[jump[:2]] = True
    m = ~first
    cmp = [("own_turn_rate", "v1_own_turn_rate"), ("opp_turn_rate", "v1_opp_turn_rate"), ("own_nz", "g_own_z"),
           ("opp_nz", "g_opp_z"), ("own_ps", "ps_own"), ("opp_ps", "ps_opp"), ("own_p", "own_rate@own_x"),
           ("own_q", "own_rate@own_y"), ("opp_p", "opp_rate@opp_x"), ("opp_q", "opp_rate@opp_y"),
           ("los_y", "los@hdg_y"), ("me_from_opp_x", "aa_cos")]
    cs = {a: float(np.corrcoef(X[m, I[a]], X8[m, J[b_]])[0, 1]) for a, b_ in cmp}
    # 시선 방위 변화율은 판 8 에 같은 좌표계의 칸이 없다 (판 8 은 내 몸체 기준) -- 시선 방위각의 차분과 댄다
    az = np.arctan2(raw[:, 15] - raw[:, 0], raw[:, 16] - raw[:, 1]).astype(np.float64)
    daz = (np.diff(az, prepend=az[0]) + np.pi) % (2 * np.pi) - np.pi
    cs["los_rate_az(차분)"] = float(np.corrcoef(X[m, I["los_rate_az"]], np.tanh(daz[m] / 0.05 / V9.LOS_RATE_REF))[0, 1])
    lo = min(abs(v) if k == "me_from_opp_x" else v for k, v in cs.items())
    report(6, "실제 값 칸 대 판 8 재구성 상관", lo > 0.85 and cs["me_from_opp_x"] < -0.95,
           " ".join(f"{k} {v:+.3f}" for k, v in cs.items()))
    report(7, "상대 명령 추정을 자르면 판 3 추정기와 같음", snap_ok)

    # 8 -- 명령 눈금
    from aircombat_gym.core.control.autopilot import AutopilotGains
    g = AutopilotGains()
    sync = (g.k_psi == V9.K_PSI and abs(V9.ACT_HDG_REF_DEG * g.k_psi - 80.0) < 1e-9
            and abs((1.0 - g.thr_bias) / g.k_v - V9.ACT_SPD_REF_KT) < 1.0)
    seen = {}
    s = V9.State()
    for k, (o, dh) in enumerate(zip(raw[:8], (1.0, -2.5, 3.5, 30.0, 0.0, -1.0, 2.5, 2.5))):
        x = s(o)
        if k:
            seen[prev] = (float(x[I["act1_hdg"]]), float(x[I["act1_spd"]]), float(x[I["cmd_bank"]]))
        s.note_deltas(dh, 20.0 if dh > 0 else -20.0 if dh < 0 else 0.0)
        prev = dh
    grid = (abs(seen[1.0][0] - 0.25) < 1e-3 and abs(seen[-2.5][0] + 0.625) < 1e-3 and abs(seen[3.5][0] - 0.875) < 1e-3
            and seen[30.0][0] == 1.0 and seen[0.0][0] == 0.0 and seen[1.0][1] == 1.0 and seen[-2.5][1] == -1.0
            and 0.0 < seen[1.0][2] < 0.6 and -1.0 < seen[-2.5][2] < -0.3 and seen[30.0][2] == 1.0)
    unit = np.array([(h, v) for h in (-1.0, 0.0, 1.0) for v in (-1.0, 0.0, 1.0)], dtype=np.float32)
    Xa, _ = run(raw[:600], acts[:600])
    Xb, _ = run(raw[:600], [unit[a] for a in acts[:600]])
    report(8, "명령 눈금 (이득 동기 · 격자 값 · 9 칸 번호 = 두 칸 배열)", sync and grid and np.array_equal(Xa, Xb),
           f"k_psi {g.k_psi:g}, 1 도 -> {seen[1.0][0]:.3f} (뱅크 목표 {seen[1.0][2]:.3f}), "
           f"-2.5 도 -> {seen[-2.5][0]:.3f} ({seen[-2.5][2]:.3f}), 3.5 도 -> {seen[3.5][0]:.3f}")
    # 9 -- 문서 표
    import re
    doc = open(os.path.join(ROOT, "docs", "관측_판9_설계.md"), encoding="utf-8").read()
    doc = doc[doc.index("## 4. 정책 입력"):doc.index("## 5. 가치망")]
    table = {}
    for a, b_, name in re.findall(r"^\| (\d+)(?: / (\d+))? \| `(\w+)`", doc, flags=re.M):
        if b_:
            table[int(a)], table[int(b_)] = "own_" + name, "opp_" + name
        else:
            table[int(a)] = name
    report(9, "문서 4 절 표 = NAMES", [table.get(i) for i in range(V9.DIM)] == list(V9.NAMES) and len(table) == V9.DIM,
           f"표 {len(table)} 칸")
    print("전부 통과" if ok else "실패 있음")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
