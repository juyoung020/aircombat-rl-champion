"""추격 출발 (쫓음 · 쫓김) 진단 (12-02 사용자 "쫓길 때 도망치려는 것 같다, 덜 아프게 맞고 바로 꼬리를 잡게").

GPU 학습 시뮬 (대회 규칙: 조준 x 후방 피해 · 학습자 도주 30 초 패) 로 대회 추격 출발 (match.py 와 같은 흔들림, 씨앗 3,000,000~) 을
모델 x 상대마다 돌려 판마다 잰다:
    결과 (격추 승 · 피격 패 · 도주 패 · 고도 실격 · 시간 판정) / 우리가 공격 자리 (상대 뒤 · 기수 안) 를 처음 잡은 시각 /
    처음 20 초 받은 피해 · 그때 상대가 내 어디 (내 ATA: 180 = 정6시, 90 = 3-9 선) 에 있었나 / 도주 꼴 (거리 벌어짐 · 상대가 내 뒤 ·
    상대가 나를 향함) 시간 / 처음 10 초 선회율 · 속도.
"""
import json
import os
import sys

os.environ.setdefault("PYTHONUTF8", "1")
sys.path[:0] = ["C:/aircombat-rl-private/student/viewer", "C:/aircombat-rl-private/student/gpu", "C:/aircombat-rl-private/student",
                "C:/aircombat-rl-private"]
import numpy as np  # noqa: E402
import sim_worker as SW  # noqa: E402

DT, FT = 0.05, 0.3048
MODELS = sys.argv[1].split(",")
OPPS = ["bt5"] + [f"C:/aircombat-ab/comp/results/round3.zips/{t}.zip" for t in
                  ("teamA_aggro", "teamA_turtle", "teamB_hitrun", "teamB_turnfight", "teamC_energy", "teamC_headon")]
N_MATCH = int(sys.argv[2]) if len(sys.argv) > 2 else 60
OUT = sys.argv[3] if len(sys.argv) > 3 else "C:/aircombat-ab/hunt/chase_diag/diag.json"

cells = [c for c in SW.arena_spawns({"n_arena": 5 * N_MATCH, "match_seed0": 3_000_000}) if c["scen"].startswith("chase")]


def geom(S):
    """S (T, 2, 9) -> r, ata0 (우리 기수 대 상대 시선), ata1 (상대 기수 대 우리 시선), rdot."""
    dx, dy = S[:, 1, 0] - S[:, 0, 0], S[:, 1, 1] - S[:, 0, 1]
    r = np.hypot(dx, dy)
    los0 = np.arctan2(dx, dy)
    a0 = np.degrees(np.abs(np.angle(np.exp(1j * (los0 - S[:, 0, 5])))))
    a1 = np.degrees(np.abs(np.angle(np.exp(1j * (los0 + np.pi - S[:, 1, 5])))))
    rdot = np.gradient(r) / DT
    return r, a0, a1, rdot


def one(S, H, L, oc):
    r, a0, a1, rdot = geom(S)
    alt = S[:, :, 2] / FT
    T = len(r)
    full = L >= int(120 / DT) - 1
    if oc == 1:
        how = "격추승" if H[-1, 1] <= 1e-6 else ("판정승" if full else "상대실격")
    elif oc == 2:
        if H[-1, 0] <= 1e-6:
            how = "피격패"
        elif abs(alt[-1, 0] - 20000) > 990:
            how = "고도실격"
        elif full:
            how = "판정패"
        else:
            how = "도주패"
    else:
        how = "무" if oc in (3, 4) else "?"
    off = (a0 < 45) & (a1 > 120) & (r < 3000)              # 우리가 공격 자리 (상대 뒤 반구 · 기수 45 도 안)
    t_off = float(np.argmax(off) * DT) if off.any() else None
    dfn = (a1 < 45) & (a0 > 120) & (r < 3000)              # 상대가 공격 자리
    k20 = min(T, int(20 / DT))
    dH0 = np.maximum(0, -np.diff(np.concatenate([[1.0], H[:, 0]])))
    dH1 = np.maximum(0, -np.diff(np.concatenate([[1.0], H[:, 1]])))
    hit = dH0[:k20] > 0
    fleeish = (rdot > 0) & (a0 > 90) & (a1 < 90)
    psi = np.unwrap(S[:, 0, 5])
    k10 = min(T - 1, int(10 / DT))
    v = np.hypot(S[:, 0, 6], S[:, 0, 7]) / 0.514444
    return dict(how=how, t_off=t_off, off_frac=float(off.mean()), dfn_frac=float(dfn.mean()),
                taken20=float(dH0[:k20].sum()), dealt20=float(dH1[:k20].sum()), taken=float(dH0.sum()), dealt=float(dH1.sum()),
                ata_hit=(float(np.mean(a0[:k20][hit])) if hit.any() else None),
                flee30=float(fleeish[:min(T, int(30 / DT))].mean()), rmax30=float(r[:min(T, int(30 / DT))].max()),
                turn10=float(np.degrees(abs(psi[k10] - psi[0])) / (k10 * DT)), v10=float(v[:k10].mean()), dv10=float(v[k10] - v[0]),
                t=float(L * DT))


res = {}
for m in MODELS:
    for o in OPPS:
        S0 = [[SW._st9(c["red"]), SW._st9(c["blue"])] for c in cells]
        B = SW._gpu_batch(m, o, S0, [[1.0, 1.0]] * len(cells), 120.0, record_obs=False)
        rows = []
        for i, c in enumerate(cells):
            L = int(B["L"][i])
            d = one(B["S"][i, :L].astype(np.float64), B["H"][i, :L].astype(np.float64), L, int(B["OC"][i]))
            d["scen"] = "쫓김" if c["scen"].endswith("swapped") else "쫓음"
            rows.append(d)
        res[f"{os.path.basename(m)}|{os.path.basename(o)}"] = rows
        print(os.path.basename(m), os.path.basename(o), len(rows), flush=True)
json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False)
