"""기록 궤적에 보상을 판별로 계산한다 -- 학습 코드 경로 그대로 (gpu/reward_t.BatchReward + league.BlendedReward), CPU.

    python evalrw.py --plugin <플러그인.py> --weights <reward.yaml> [--exp <exploiters.yaml> --profile mirror_a] --out X.npz <자료> ...

자료 지정은 data.py 머리말.  결과 (.npz): 판마다 항별 합 (가중치 곱한 값, 할인 없음) `t_<항>`, 플러그인 속 항별 합 `p_<항>`
(할인 합 `pd_<항>`, 판 끝 값 `p__<이름>`), 판 합 `total`, 할인 합 `disc` (gamma, 판 처음 기준).  표는 report.py.
플러그인에 `DEBUG` · `LAST` 가 없으면 (plugin_x.py) 마지막 `return a + b + ...` 줄의 이름들을 `LAST` 에 남기는 사본을 임시 폴더에
만들어 쓴다 (원본은 건드리지 않는다).

GPU 학습 리플레이 260 판으로 대조: 학습이 판마다 적어 둔 보상 합 (meta.reward) 과 여기서 다시 계산한 합의 상관 0.9999,
차이 중앙값 0.007 (리플레이에 속도가 없어 위치 차분으로 만든 몫).
"""
import argparse
import os
import sys
import tempfile

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--plugin", required=True)
ap.add_argument("--weights", required=True)
ap.add_argument("--exp", default=None, help="착취자 가중치 파일 (없으면 본학습 가중치만)")
ap.add_argument("--profile", default=None, help="착취자 자리 이름 (mirror_a ...).  없으면 본학습")
ap.add_argument("--out", required=True)
ap.add_argument("data", nargs="+")
a = ap.parse_args()


def _debug_copy(path):
    """항별 값을 `LAST` 에 남기는 사본."""
    src = open(path, encoding="utf-8").read().rstrip()
    if "LAST" in src and "DEBUG" in src:
        return path
    body, _, last = src.rpartition("\n")
    assert last.startswith("    return ") and " + " in last, "마지막 줄이 `return a + b + ...` 꼴이 아니다"
    names = [n.strip() for n in last[len("    return "):].split("+")]
    stash = ", ".join(f"{n[2:] if n.startswith('r_') else n}={n} + z" for n in names)
    src = (body + f"\n    if DEBUG:\n        LAST.clear()\n        LAST.update({stash})\n" + last
           + "\n\n\nDEBUG = False\nLAST = {}\n")
    f = os.path.join(tempfile.mkdtemp(prefix="rv10_"), os.path.basename(path)[:-3] + "_dbg.py")
    open(f, "w", encoding="utf-8").write(src)
    return f


os.environ["AIRCOMBAT_REWARD_FILE"] = os.path.abspath(a.weights)
os.environ["AIRCOMBAT_REWARD_PLUGIN"] = _debug_copy(os.path.abspath(a.plugin))
os.environ["AIRCOMBAT_EXP_REWARD_FILE"] = os.path.abspath(a.exp) if a.exp else os.path.abspath("no_such_exploiters.yaml")
os.environ["CUDA_VISIBLE_DEVICES"] = ""
STUDENT = r"C:\aircombat-rl-private\student"
sys.path.insert(0, os.path.join(STUDENT, "gpu"))
sys.path.insert(0, STUDENT)

import torch  # noqa: E402

torch.set_num_threads(4)
from gpu import reward_t as GR  # noqa: E402  (vec.py 와 같은 임포트)
import league  # noqa: E402

import data  # noqa: E402

eps = data.load_any(a.data)
B = len(eps)
L = np.array([len(e["S"]) for e in eps])
Tm = int(L.max())
print(f"판 {B}  가장 긴 판 {Tm} 스텝  플러그인 {os.path.basename(a.plugin)}  성향 {a.profile or 'main'}", flush=True)

rw0 = GR.BatchReward(B, device="cpu", dtype=torch.float32)
rw = league.BlendedReward(rw0, [(a.profile, 0, B)] if a.profile else [], B, device="cpu")
P = GR.PLUGIN
if P is not None:
    P.DEBUG = True
names = list(GR.TERM_NAMES)
gamma = float(rw.gamma)
print("  가중치", {k: round(float(v[0]), 6) for k, v in rw.w.items() if float(v[0]) != 0.0}, " gamma", gamma, flush=True)

S_all = np.zeros((B, Tm, 2, 9), np.float32)
H_all = np.zeros((B, Tm, 2), np.float32)
K_all = np.zeros((B, Tm, 2), np.float32)
for i, e in enumerate(eps):
    n = L[i]
    S_all[i, :n], H_all[i, :n], K_all[i, :n] = e["S"], e["hp"], e["trk"]
    S_all[i, n:], H_all[i, n:], K_all[i, n:] = e["S"][-1], e["hp"][-1], e["trk"][-1]
code = np.array([data.CODE.get(e["outcome"], 0) for e in eps])

sums = {k: np.zeros(B) for k in names}
psums, pdisc = {}, {}
tot = np.zeros(B)
disc = np.zeros(B)
rw.reset()
St, Ht, Kt = torch.from_numpy(S_all), torch.from_numpy(H_all), torch.from_numpy(K_all)
for k in range(1, Tm):
    # 학습 (`vec.step`) 과 같은 호출: 이 스텝이 끝난 상태 · 체력, 이 스텝 갱신 전 조준 유지 시간, 결과 코드 (판 끝 스텝에만)
    oc = torch.from_numpy(np.where(k == L - 1, code, 0)).long()
    total, t = rw.step(St[:, k], Ht[:, k], Kt[:, k - 1], oc)
    m = (k < L).astype(np.float64)                     # 끝난 판은 세지 않는다
    tn = total.double().numpy() * m
    tot += tn
    disc += tn * gamma ** (k - 1)
    for nm in names:
        sums[nm] += (rw.w[nm] * t[nm]).double().numpy() * m
    if P is not None and getattr(P, "LAST", None):
        for nm, v in P.LAST.items():
            if nm.startswith("_"):
                psums[nm] = np.where(k == L - 1, v.double().numpy(), psums.get(nm, np.zeros(B)))      # 판 끝 값
            else:
                x = (rw.w["plugin"] * v).double().numpy() * m
                psums[nm] = psums.get(nm, np.zeros(B)) + x
                pdisc[nm] = pdisc.get(nm, np.zeros(B)) + x * gamma ** (k - 1)
np.savez(a.out, total=tot, disc=disc, outcome=np.array([e["outcome"] for e in eps]),
         tag=np.array([e["tag"] for e in eps]), src=np.array([e["src"] for e in eps]),
         dur=np.array([e["t_end"] for e in eps]), hp=np.array([e["hp"][-1] for e in eps]),
         logged=np.array([e.get("meta", {}).get("reward", np.nan) for e in eps], dtype=float),
         **{"t_" + k: v for k, v in sums.items()}, **{"p_" + k: v for k, v in psums.items()},
         **{"pd_" + k: v for k, v in pdisc.items()})
print("저장", a.out, " 판당 합 평균", round(tot.mean(), 4), flush=True)
lg = np.array([e.get("meta", {}).get("reward", np.nan) for e in eps], dtype=float)
if np.isfinite(lg).sum() > 10 and not a.profile:
    ok = np.isfinite(lg)
    print(f"  학습이 적은 보상 합 (meta.reward) 대 다시 계산한 합: 상관 {np.corrcoef(lg[ok], tot[ok])[0, 1]:.4f}, "
          f"|차| 중앙값 {np.median(np.abs(lg[ok] - tot[ok])):.4f}  (같은 플러그인 · 가중치로 돌렸을 때만 뜻이 있다)")
