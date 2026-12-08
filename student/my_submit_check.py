"""제출 폴더 검증 -- (1) 교수님 `match.py` 로 실제 판을 돌리며 우리 쪽 관측 · 행동을 기록 (학생 폴더 없이, 별도 프로세스),
(2) 같은 관측 열을 원본 `policy.Policy` (학습 코드) 에 넣어 행동이 판마다 같은지 비교.

    python my_submit_check.py <제출 폴더> <원본 체크포인트.zip> [상대 ...]      상대 기본: ace, 연습2
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
WVR = REPO / "templates" / "project_wvr"

RUN_MATCH = r'''
import sys, json, numpy as np
sys.path = [p for p in sys.path if "student" not in p.replace("\\", "/").split("/")]
sys.path.insert(0, {wvr!r}); sys.path.insert(1, {repo!r})
from tools import policies as TP
ours = {sub!r}
rec_o, rec_a = [], []
_orig = TP.load
def load(design, weights, device="cpu"):
    act, note, mode = _orig(design, weights, device)
    if str(design).replace("\\", "/").rstrip("/").endswith(ours.replace("\\", "/").rstrip("/")):
        def rec(obs):
            a = act(obs); rec_o.append(np.asarray(obs, dtype=np.float64).copy()); rec_a.append(np.asarray(a, dtype=np.float64).ravel().copy()); return a
        return rec, note, mode
    return act, note, mode
TP.load = load
import os; os.chdir({wvr!r})
import match
match.main(["--red", ours, "--blue", {opp!r}, "--n", {n!r}])
bad = [m for m in sys.modules if m.startswith("my_") and not getattr(sys.modules[m], "_SUBMISSION", False)]
print("학생 모듈 새어 들어옴:", bad)
np.savez({out!r}, obs=np.array(rec_o), act=np.array(rec_a))
'''


def main():
    sub, ckpt = Path(sys.argv[1]).resolve(), sys.argv[2]
    opps = sys.argv[3:] or ["ace", str((WVR / "players" / "policy_02_share").resolve())]
    py = sys.executable
    sys.path.insert(0, str(HERE)); sys.path.insert(0, str(REPO))
    import policy as P0
    for opp in opps:
        out = str(HERE.parent / ".." / "x").replace("\\", "/")
        out = os.path.join(os.environ.get("TEMP", "."), f"subcheck_{abs(hash(opp)) % 10**6}.npz")
        code = RUN_MATCH.format(wvr=str(WVR), repo=str(REPO), sub=str(sub), opp=opp, n="3", out=out)
        env = dict(os.environ, PYTHONPATH="", PYTHONUTF8="1")
        r = subprocess.run([py, "-c", code], cwd=str(WVR), env=env, capture_output=True, text=True, encoding="utf-8")
        lines = [l for l in (r.stdout + r.stderr).splitlines() if l.strip() and "JSBSim" not in l and "[JSB" not in l]
        print(f"== {sub.name} vs {Path(opp).name}  (교수님 match.py, 종료 코드 {r.returncode})")
        print("\n".join("   " + l for l in lines[-14:]))
        if r.returncode != 0 or not os.path.exists(out):
            continue
        z = np.load(out)
        pol = P0.Policy(ckpt)
        got = [np.asarray(pol.act(o), dtype=np.float64).ravel() for o in z["obs"]]
        diff = max(float(np.abs(g - a).max()) for g, a in zip(got, z["act"]))
        same = sum(bool(np.array_equal(g, a)) for g, a in zip(got, z["act"]))
        print(f"   행동 일치 {same:,} / {len(z['act']):,} 스텝 (원본 policy.Policy 와), 최대 차 {diff:.2e}")


if __name__ == "__main__":
    main()
