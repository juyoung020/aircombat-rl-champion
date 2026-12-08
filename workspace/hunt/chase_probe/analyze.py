"""쫓김 판 기록 (probe.py) 요약 -- 판마다 결과 · 처음 맞은 시각 · 상대 사거리 안 시간과 그때 각도 · 우리 선회 · 속도 · 거리,
모델 x 상대 x 결과로 묶어 평균.  python analyze.py [npz ...] (기본: 이 폴더 전부)"""
import glob
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

D = Path(__file__).parent
DT = 1.0 / 20.0   # 결정 주기 (DECISION_HZ 20)


def verdict(outcome, won, oh, fh):
    """probe.py 의 outcome = match.py 집계 결과 (도주 규칙 적용 뒤): kill 승 · died 패 · mutual / timeout 무."""
    return {"kill": "승", "died": "패"}.get(outcome, "무")


def summary(r, c):
    col = {n: r[:, i] for i, n in enumerate(c)}
    psi = np.unwrap(col["own_psi"])
    dpsi = np.degrees(psi - psi[0])
    oh, fh = col["own_health"], col["opp_health"]
    hit = np.nonzero(oh < 0.999)[0]
    owz = col["opp_in_wez"] > 0.5
    mwz = col["in_wez"] > 0.5
    big = np.nonzero(np.abs(dpsi) > 20.0)[0]
    return dict(
        t_end=len(r) * DT,
        t_first_hit=hit[0] * DT if len(hit) else np.nan,
        taken=1.0 - oh[-1], dealt=1.0 - fh[-1],
        t_in_their_wez=owz.sum() * DT, t_in_my_wez=mwz.sum() * DT,
        aa_when_hit=float(np.degrees(np.nanmean(col["aa"][owz]))) if owz.any() else np.nan,
        t_first_turn20=big[0] * DT if len(big) else np.nan,
        max_turn=float(np.abs(dpsi).max()),
        hard_turn_frac=float((np.abs(col["a_hdg"]) > 0.9).mean()),
        v_mean_kt=float(col["own_v"].mean() / 0.514444), v_min_kt=float(col["own_v"].min() / 0.514444),
        opp_v_kt=float(col["opp_v"].mean() / 0.514444),
        r_min=float(col["range"].min()), t_r_lt_1500=float((col["range"] < 1500).sum() * DT),
        spd_cmd_mean=float(col["a_spd"].mean()))


def main():
    files = sys.argv[1:] or sorted(glob.glob(str(D / "*.npz")))
    groups = defaultdict(list)
    per_seed = defaultdict(dict)
    for f in files:
        name = Path(f).stem
        model, opp = name.split("_", 1)[0], name.split("_")[1] + "_" + name.split("_")[2]
        z = np.load(f, allow_pickle=False)
        c = list(z["cols"])
        for k, s in enumerate(z["seeds"]):
            r = z[f"g{k}"]
            col = {n: r[:, i] for i, n in enumerate(c)}
            v = verdict(str(z["outcome"][k]), str(z["won"][k]), col["own_health"][-1], col["opp_health"][-1])
            sm = summary(r, c)
            groups[(model, opp, v)].append(sm)
            groups[(model, opp, "전체")].append(dict(sm, _v=v))
            per_seed[(opp, int(s))][model] = (v, sm)
    keys = ["t_first_hit", "taken", "dealt", "t_in_their_wez", "aa_when_hit", "t_in_my_wez", "t_first_turn20", "max_turn",
            "hard_turn_frac", "v_mean_kt", "v_min_kt", "opp_v_kt", "r_min", "t_r_lt_1500", "spd_cmd_mean"]
    print("모델 상대 결과 판수 | " + " ".join(keys))
    for (m, o, v), lst in sorted(groups.items()):
        if v == "전체":
            cnt = {x: sum(1 for d in lst if d["_v"] == x) for x in "승패무"}
            print(f"{m:4s} {o:16s} 전체 {len(lst):2d}판  승 {cnt['승']} 패 {cnt['패']} 무 {cnt['무']}")
            continue
        avg = {k: np.nanmean([d[k] for d in lst]) for k in keys}
        print(f"{m:4s} {o:16s} {v} {len(lst):2d} | " + " ".join(f"{k}={avg[k]:.2f}" for k in keys))
    # 같은 씨앗에서 제출본 대 파인튜닝 결과가 갈린 판
    print("\n같은 씨앗, 결과가 갈린 판 (상대 씨앗: 제출본 -> 쫓김 1 차)")
    for (o, s), d in sorted(per_seed.items()):
        if "sub" in d and "ca1" in d and d["sub"][0] != d["ca1"][0]:
            a, b = d["sub"][1], d["ca1"][1]
            print(f"  {o} {s}: {d['sub'][0]} -> {d['ca1'][0]} | 첫 선회 {a['t_first_turn20']:.1f}s -> {b['t_first_turn20']:.1f}s, "
                  f"최대 선회 {a['max_turn']:.0f} -> {b['max_turn']:.0f} 도, 평균 속도 {a['v_mean_kt']:.0f} -> {b['v_mean_kt']:.0f} kt, "
                  f"피격 {a['taken']:.2f} -> {b['taken']:.2f}, 타격 {a['dealt']:.2f} -> {b['dealt']:.2f}")


if __name__ == "__main__":
    main()
