"""고도 쓰기 비교 (12-02 사용자 "지금 모델이 고도 배우는 걸 까먹었다").

모델마다 같은 상대 · 같은 대회 출발 (씨앗 4,000,000~) 로 GPU 시뮬:
  고도 폭 (판마다 최고 - 최저 [ft]), 기준 고도에서 300 ft 넘게 벗어난 시간, 상승 · 하강률 (|vz| > 30 ft/s) 시간,
  첫 사거리 진입 (거리 1.5 km 를 처음 넘을 때) 의 고도 차 (우리 - 상대, - 면 우리가 아래), 그때 150 ft 넘게 아래인 판 비율, 승률.
"""
import json
import sys

sys.path[:0] = ["C:/aircombat-rl-private/student/viewer", "C:/aircombat-rl-private/student/gpu", "C:/aircombat-rl-private/student",
                "C:/aircombat-rl-private"]
import numpy as np  # noqa: E402
import sim_worker as SW  # noqa: E402

FT = 0.3048
MODELS = {"최신 30,1xx": "C:/aircombat-ab/hunt/chase_diag/energy_me.zip",
          "제출본 24,600": "C:/aircombat-ab/hunt/keep/s68_it24600_submitted.zip",
          "20,000": "C:/aircombat-ab/hunt/s68/snaps/s68_it20000.zip",
          "8,400 (팀6 99 %)": "C:/aircombat-ab/hunt/keep/s68_it8400_team6_99.zip"}
OPPS = {"teamB_turnfight": "C:/aircombat-ab/comp/results/round3.zips/teamB_turnfight.zip",
        "teamC_energy": "C:/aircombat-ab/comp/results/round3.zips/teamC_energy.zip",
        "bt5": "bt5"}
cells = SW.arena_spawns({"n_arena": 5 * int(sys.argv[1] if len(sys.argv) > 1 else 30), "match_seed0": 4_000_000})
out = {}
for mn, mz in MODELS.items():
    agg = dict(span=[], off=[], vz=[], dz_entry=[], low150=[], win=[])
    for on, oz in OPPS.items():
        S0 = [[SW._st9(c["red"]), SW._st9(c["blue"])] for c in cells]
        B = SW._gpu_batch(mz, oz, S0, [[1.0, 1.0]] * len(cells), 120.0, record_obs=False)
        for i in range(len(cells)):
            L = int(B["L"][i]); S = B["S"][i, :L].astype(np.float64)
            alt = S[:, :, 2] / FT
            vz = S[:, :, 8] / FT
            r = np.linalg.norm(S[:, 1, :3] - S[:, 0, :3], axis=-1)
            agg["span"].append(alt[:, 0].max() - alt[:, 0].min())
            agg["off"].append(float((np.abs(alt[:, 0] - 20000) > 300).mean()))
            agg["vz"].append(float((np.abs(vz[:, 0]) > 30).mean()))
            k = np.argmax(r < 1500) if (r < 1500).any() else None
            if k is not None:
                dz = alt[k, 0] - alt[k, 1]
                agg["dz_entry"].append(dz)
                agg["low150"].append(float(dz < -150))
            agg["win"].append(float(int(B["OC"][i]) == 1))
    out[mn] = {k: (float(np.mean(v)) if v else None) for k, v in agg.items()}
    out[mn]["dz_med"] = float(np.median(agg["dz_entry"])) if agg["dz_entry"] else None
    print(mn, json.dumps(out[mn], ensure_ascii=False), flush=True)
json.dump(out, open("C:/aircombat-ab/hunt/chase_diag/altuse.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
