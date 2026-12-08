"""에너지 · 무게 관리 (12-02 사용자 "에너지 무게 관리 잘하는지").

GPU 학습 시뮬 (대회 규칙) 로 최신 모델 (last.zip) 을 상대들과 대회 다섯 출발 (match.py 흔들림, 씨앗 4,000,000~) 로 붙이고 스텝마다:
  속도 띠 (<400 · 400-480 · 480-520 코너 · 520-560 · >560 kt) 시간 비율, 교전 중 (3 km 안) 선회율 · 속도, 고도,
  판 앞 (0-40 초) · 중간 (40-80) · 뒤 (80-120) -- 환경이 판 내내 연료를 채워 뒤로 갈수록 무겁다.
우리 · 상대 둘 다, 이긴 판 · 진 판 따로.
"""
import json
import os
import sys

sys.path[:0] = ["C:/aircombat-rl-private/student/viewer", "C:/aircombat-rl-private/student/gpu", "C:/aircombat-rl-private/student",
                "C:/aircombat-rl-private"]
import numpy as np  # noqa: E402
import sim_worker as SW  # noqa: E402

DT, KT = 0.05, 0.514444
ME = sys.argv[1] if len(sys.argv) > 1 else "C:/aircombat-ab/hunt/s68/s68/last.zip"
OPPS = {"제출본": "C:/aircombat-ab/hunt/keep/s68_it24600_submitted.zip", "bt5": "bt5",
        "teamB_turnfight": "C:/aircombat-ab/comp/results/round3.zips/teamB_turnfight.zip",
        "teamC_energy": "C:/aircombat-ab/comp/results/round3.zips/teamC_energy.zip",
        "teamA_aggro": "C:/aircombat-ab/comp/results/round3.zips/teamA_aggro.zip",
        "풀 25,220": "C:/aircombat-ab/hunt/s68/snaps/s68_it25220.zip"}
N_MATCH = int(sys.argv[2]) if len(sys.argv) > 2 else 40
cells = SW.arena_spawns({"n_arena": 5 * N_MATCH, "match_seed0": 4_000_000})
BANDS = ((0, 400), (400, 480), (480, 520), (520, 560), (560, 9999))
PH = ((0, 40), (40, 80), (80, 121))


def per_game(S, L):
    S = S[:L].astype(np.float64)
    v = np.linalg.norm(S[:, :, 6:9], axis=-1) / KT                     # (T, 2) kt
    psi = np.unwrap(S[:, :, 5], axis=0)
    tr = np.degrees(np.abs(np.gradient(psi, axis=0))) / DT              # (T, 2) 도/초
    dx, dy = S[:, 1, 0] - S[:, 0, 0], S[:, 1, 1] - S[:, 0, 1]
    r = np.hypot(dx, dy)
    alt = S[:, :, 2] / 0.3048
    t = np.arange(L) * DT
    return v, tr, r, alt, t


acc = {}
for nm, spec in OPPS.items():
    S0 = [[SW._st9(c["red"]), SW._st9(c["blue"])] for c in cells]
    B = SW._gpu_batch(ME, spec, S0, [[1.0, 1.0]] * len(cells), 120.0, record_obs=False)
    rows = {"all": [], "win": [], "loss": []}
    for i in range(len(cells)):
        L = int(B["L"][i]); oc = int(B["OC"][i])
        v, tr, r, alt, t = per_game(B["S"][i], L)
        res = "win" if oc == 1 else ("loss" if oc == 2 else "draw")
        rows["all"].append((v, tr, r, alt, t))
        if res in rows:
            rows[res].append((v, tr, r, alt, t))
    out = {}
    for key, gs in rows.items():
        if not gs:
            continue
        V = np.concatenate([g[0] for g in gs]); TR = np.concatenate([g[1] for g in gs]); R = np.concatenate([g[2] for g in gs])
        A = np.concatenate([g[3] for g in gs]); T = np.concatenate([g[4] for g in gs])
        d = {"n": len(gs)}
        for s, who in ((0, "우리"), (1, "상대")):
            d[who] = {
                "band": [float(((V[:, s] >= a) & (V[:, s] < b)).mean()) for a, b in BANDS],
                "phase_v": [float(V[(T >= a) & (T < b), s].mean()) if ((T >= a) & (T < b)).any() else None for a, b in PH],
                "fight_v": float(V[R < 3000, s].mean()) if (R < 3000).any() else None,
                "fight_tr": float(TR[R < 3000, s].mean()) if (R < 3000).any() else None,
                "fight_tr_ph": [float(TR[(R < 3000) & (T >= a) & (T < b), s].mean()) if ((R < 3000) & (T >= a) & (T < b)).any() else None for a, b in PH],
                "alt": float(A[:, s].mean()),
            }
        d["fight_frac"] = float((R < 3000).mean())
        out[key] = d
    acc[nm] = out
    w = len(rows["win"]); l = len(rows["loss"])
    print(f"{nm}: {len(cells)} 판 승 {w} 패 {l}", flush=True)
json.dump(acc, open("C:/aircombat-ab/hunt/chase_diag/energy.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
