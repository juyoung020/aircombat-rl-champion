"""출발별 하이브리드 제출 폴더 검증 -- (1) 교수님 `match.py` 로 실제 판을 돌리며 하이브리드의 관측 · 행동을 기록 (학생 폴더 없이,
별도 프로세스), (2) 같은 관측 열을 판 13 관측 `State` 로 다시 가른 출발의 담당 모델 기준 정책에 넣어 행동이 스텝마다 같은지 비교한다.

기준 정책: 보통은 원본 `policy.Policy` (학습 코드, 9 칸 이산 모델은 칸 i -> (i // 3 - 1, i % 3 - 1)).  기수 · 속도 분리 머리
모델은 **단독 제출 폴더** (`my_submit.py` 로 만든다) -- 제출 규칙은 속도를 확률 평균에 가장 가까운 칸으로 고르고 (12-01 사용자),
학습 코드 `predict` 는 argmax 라서 원본과는 원래 다르다.  단독 제출은 담당 판의 관측만 순서대로 별도 프로세스에서 넣는다.

    python my_submit_hybrid_check.py <제출 폴더> [상대 ...]      상대 기본: ace, 연습2

담당 모델 체크포인트는 `<제출 폴더>.json` (`my_submit_hybrid.py` 가 남긴다) 에서 읽는다.
"""
import json
import os
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

from my_submit_check import RUN_MATCH, WVR, REPO   # noqa: E402

ROUTES = ("나란히", "추격 쫓음", "추격 쫓김", "정면")

REPLAY = r'''
import sys, numpy as np
sys.path = [p for p in sys.path if "student" not in p.replace("\\", "/").split("/")]
sys.path.insert(0, {sub!r}); sys.path.insert(1, {repo!r})
import policy as P
pol = P.Policy({sub!r} + "/policy_net.zip")
obs = np.load({inp!r})["obs"]
np.save({out!r}, np.array([np.asarray(pol.act(o), dtype=np.float64).ravel() for o in obs]))
'''


def factored(ckpt: str) -> bool:
    import my_network as N
    return "act_factor" in N.load(ckpt, "cpu").policy.state_dict()


def single_actions(ckpt: str, obs: np.ndarray, tmp: Path) -> np.ndarray:
    """단독 제출 폴더 (`my_submit.py`) 에 관측 열을 넣은 행동 -- 별도 프로세스 (제출 모듈 이름이 하이브리드와 겹친다)."""
    sub = tmp / f"single_{abs(hash(ckpt)) % 10**6}"
    if not (sub / "policy.py").exists():
        from my_submit_hybrid import ckpt_grid     # 그 체크포인트 자기 격자로 (12-03)
        g = ckpt_grid(ckpt)
        ge = dict(AIRCOMBAT_ACTION_GRID=g[0], AIRCOMBAT_ACTION_FACTOR=g[1]) if g else {}
        subprocess.run([sys.executable, str(HERE / "my_submit.py"), ckpt, str(sub)], check=True, capture_output=True,
                       env=dict(os.environ, PYTHONUTF8="1", CUDA_VISIBLE_DEVICES="", **ge))
    inp, out = tmp / "replay_in.npz", tmp / "replay_out.npy"
    np.savez(inp, obs=obs)
    code = REPLAY.format(sub=str(sub), repo=str(REPO), inp=str(inp), out=str(out))
    r = subprocess.run([sys.executable, "-c", code], cwd=str(WVR), env=dict(os.environ, PYTHONPATH="", PYTHONUTF8="1"),
                       capture_output=True, text=True, encoding="utf-8")
    if r.returncode:
        raise SystemExit(r.stderr[-2000:])
    return np.load(out)


def main():
    sub = Path(sys.argv[1]).resolve()
    # 실행마다 따로 임시 폴더 (12-03: 둘을 동시에 돌리면 TEMP 의 hybcheck_* · replay_in/out 이 겹쳐 shape mismatch)
    work = Path(tempfile.mkdtemp(prefix=f"hybcheck_{sub.name}_"))
    opps = sys.argv[2:] or ["ace", str((WVR / "players" / "policy_02_share").resolve())]
    meta = json.loads((sub.parent / f"{sub.name}.json").read_text(encoding="utf-8"))
    ckpts = [meta["routes"][r] for r in ROUTES]
    import policy as P0
    import my_observation_v13 as V13
    py = sys.executable
    for opp in opps:
        out = str(work / f"match_{abs(hash(opp)) % 10**6}.npz")
        code = RUN_MATCH.format(wvr=str(WVR), repo=str(REPO), sub=str(sub), opp=opp, n="5", out=out)
        env = dict(os.environ, PYTHONPATH="", PYTHONUTF8="1")
        r = subprocess.run([py, "-c", code], cwd=str(WVR), env=env, capture_output=True, text=True, encoding="utf-8")
        lines = [l for l in (r.stdout + r.stderr).splitlines() if l.strip() and "JSBSim" not in l and "[JSB" not in l]
        print(f"== {sub.name} vs {Path(opp).name}  (교수님 match.py, 종료 코드 {r.returncode})")
        print("\n".join("   " + l for l in lines[-14:]))
        if r.returncode != 0 or not os.path.exists(out):
            continue
        z = np.load(out)
        obs, act = z["obs"], z["act"]
        # 스텝마다 담당 체크포인트 (판 13 관측 State 로 다시 가른다)
        st = V13.State()
        who, games = [], Counter()
        for t, o in enumerate(obs):
            x = st(o)
            if st.new_episode or t == 0:
                k = 1 if x[110] > 0.5 else 2 if x[111] > 0.5 else 3 if x[112] > 0.5 else 0
                games[ROUTES[k]] += 1
            who.append(ckpts[k])
        who = np.array(who)
        ref = np.zeros_like(act)
        kinds = []
        for c in dict.fromkeys(ckpts):
            idx = np.nonzero(who == c)[0]
            if not len(idx):
                continue
            if factored(c):
                ref[idx] = single_actions(c, obs[idx], work)
                kinds.append(f"{Path(c).name} = 단독 제출")
                continue
            pol = P0.Policy(c)
            for t in idx:
                g = pol.act(obs[t])
                if np.ndim(g) == 0:
                    i = int(g)
                    g = np.array([i // 3 - 1, i % 3 - 1], dtype=np.float64)
                ref[t] = np.asarray(g, dtype=np.float64).ravel()
            kinds.append(f"{Path(c).name} = 원본 policy.Policy")
        same = int((ref == act).all(1).sum())
        print(f"   출발별 판 {dict(games)}")
        print(f"   행동 일치 {same:,} / {len(act):,} 스텝 (기준: {' · '.join(kinds)}), 최대 차 {float(np.abs(ref - act).max()):.2e}")


if __name__ == "__main__":
    main()
