"""보상 판별 표 -- evalrw.py 결과 (.npz) 와 feats.py 결과 (.npy, 같은 자료 · 같은 순서) 를 묶어 결과 부류별로.

    python report.py <rw.npz> <feats.npy>                 본학습: 부류별 판 합 · 항별 합, 순서가 결과와 맞는 비율 (AUC)
    python report.py --exp <feats.npy> <rw_{}.npz>        착취자: {} 자리에 자리 이름 (mirror_a ...) 을 넣은 파일 다섯

부류: 판정승은 체력 차 0.02 이하 / 교전 (끝 교전 점수 E > 0.5) / 도주 (E <= 0.5) 로 가른다 (E 는 feats.engage_score).
AUC = 한 부류의 판 합이 다른 부류보다 클 확률 (1 이면 늘 크다).
"""
import sys

import numpy as np

E_FLEE = 0.5

if sys.argv[1] == "--exp":
    F = list(np.load(sys.argv[2], allow_pickle=True))
    res = np.array([{"kill": "W", "died": "L"}.get(f["outcome"], "D") for f in F])
    for p in ("mirror_a", "mirror_b", "cautious", "aggro", "mirror_c"):
        rw = np.load(sys.argv[3].format(p), allow_pickle=True)
        terms = [k[2:] for k in rw.files if k.startswith("t_") and np.abs(rw[k]).sum() > 0]
        print(f"\n{p:10s} " + " ".join(f"{t[:10]:>10}" for t in ["합"] + terms) + "   스타일 항 |합| 95 % / 최대")
        style = sum(rw["t_" + t] for t in terms if t not in ("win_loss", "damage_dealt", "damage_taken", "draw"))
        for r in "WDL":
            m = res == r
            print(f"  {r} n={m.sum():4d} " + " ".join(f"{v:10.3f}" for v in [rw["total"][m].mean()] + [rw["t_" + t][m].mean() for t in terms])
                  + f"   {np.percentile(np.abs(style[m]), 95):.3f} / {np.abs(style[m]).max():.3f}")
    raise SystemExit(0)

rw = np.load(sys.argv[1], allow_pickle=True)
F = list(np.load(sys.argv[2], allow_pickle=True))
assert len(F) == len(rw["total"]), (len(F), len(rw["total"]))
assert all(f["tag"] == t for f, t in zip(F, rw["tag"])), "순서가 다르다 (같은 자료 지정으로 만든 것이어야 한다)"


def cls(f):
    o = f["outcome"]
    if o == "kill":
        if f["judged"]:
            if f["lead"] <= 0.02:
                return "1c 판정승 (차 0.02 이하)"
            return "1b 판정승 · 교전 (E>0.5)" if f["E_me"] > E_FLEE else "1d 판정승 · 도주 (E<=0.5)"
        return "1e 실격승" if f["dq"] else "1a 격추승"
    if o == "died":
        if f["judged"]:
            return "3a 판정패 (차 0.02 이하)" if f["lead"] >= -0.02 else "3b 판정패"
        return "3d 실격패" if f["dq"] else "3c 격추패"
    return "2a 동시 격추" if o == "mutual" else "2b 동점 시간초과" if o == "timeout" else "?"


def auc(a, b):
    if not len(a) or not len(b):
        return float("nan")
    return float((a[:, None] > b[None, :]).mean() + 0.5 * (a[:, None] == b[None, :]).mean())


C = np.array([cls(f) for f in F])
terms = [k[2:] for k in rw.files if k.startswith("t_") and np.abs(rw[k]).sum() > 0]
pterms = [k[2:] for k in rw.files if k.startswith("p_") and not k.startswith("p__")]
print("자료", sys.argv[1], " 판 (시점)", len(F))
print(f"{'부류':30s} {'n':>4} {'합':>7} {'할인합':>7} " + " ".join(f"{t[:9]:>9}" for t in terms) + " | " + " ".join(f"{t[:7]:>7}" for t in pterms))
for c in sorted(set(C)):
    m = C == c
    print(f"{c:30s} {m.sum():4d} {rw['total'][m].mean():7.3f} {rw['disc'][m].mean():7.3f} "
          + " ".join(f"{rw['t_' + t][m].mean():9.3f}" for t in terms) + " | "
          + " ".join(f"{rw['p_' + t][m].mean():7.3f}" for t in pterms))
print("\n플러그인 속 항의 판당 합: 평균 / 평균 |합| / 95 % |합| / 최대 |합|")
for t in pterms:
    v = rw["p_" + t]
    print(f"  {t:8s} {v.mean():+7.3f} / {np.abs(v).mean():7.3f} / {np.percentile(np.abs(v), 95):7.3f} / {np.abs(v).max():7.3f}")
if "pd_phi" in rw.files:
    print("잠재 함수 몫의 할인 합 (판 처음 기준): 평균 %+.5f, 최대 |값| %.5f  -- 교수님 출발 판은 0 이어야 한다 (꼬리 출발 판은 -Phi(첫 스텝))"
          % (rw["pd_phi"].mean(), np.abs(rw["pd_phi"]).max()))

res = np.array([{"kill": "W", "died": "L"}.get(f["outcome"], "D") for f in F])
tot = rw["total"]
print("\n판 합의 순서가 결과와 맞는 비율 (엔진 결과 기준):  승>무 %.3f   무>패 %.3f   승>패 %.3f" % (
    auc(tot[res == "W"], tot[res == "D"]), auc(tot[res == "D"], tot[res == "L"]), auc(tot[res == "W"], tot[res == "L"])))
true = np.array([c[0] for c in C])
true = np.where(np.char.startswith(C, "1c") | np.char.startswith(C, "3a"), "2", true)
print("교수님 match.py 기준 (체력 차 0.02 이하 판정 = 무):   승>무 %.3f   무>패 %.3f" % (
    auc(tot[true == "1"], tot[true == "2"]), auc(tot[true == "2"], tot[true == "3"])))
fl, en, kl = np.char.startswith(C, "1d"), np.char.startswith(C, "1b"), np.char.startswith(C, "1a")
if fl.sum() and (en.sum() or kl.sum()):
    print("도주 판정승 %.3f  대  교전 판정승 %.3f · 격추승 %.3f   (교전 · 격추 > 도주 %.3f)" % (
        tot[fl].mean(), tot[en].mean() if en.sum() else float("nan"), tot[kl].mean() if kl.sum() else float("nan"),
        auc(tot[en | kl], tot[fl])))
extra = tot - (rw["t_win_loss"] + rw["t_damage_dealt"] + rw["t_damage_taken"])
print("승패 · 피해 밖의 몫 |합|: 평균 %.3f, 95 %% %.3f, 최대 %.3f" % (np.abs(extra).mean(), np.percentile(np.abs(extra), 95), np.abs(extra).max()))
