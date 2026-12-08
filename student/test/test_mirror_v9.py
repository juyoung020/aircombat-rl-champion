"""좌우 대칭 검사 (11-30 계획 T0-1) -- 교수님 CPU 환경 그대로.

    python test/test_mirror_v9.py [제출 폴더]        (기본 C:/aircombat-ab/submit_s65_78000)

1) 관측: 제출본 대 상대 4 판을 돌려 원시 관측을 모으고, State 두 벌에 (원본, 좌우 반전 원본) 을 넣는다.
   판 9 의 94 칸이 `my_symmetry.FLIP_NAMES_V9` 대로 그대로 · 부호 반대인지 칸마다 잰다.
2) 물리: 같은 기수 명령을 오른쪽 · 왼쪽으로 눌렀을 때 정상 선회율이 같은지 잰다 (5 % 안이면 통과).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
STUDENT = HERE.parent
REPO = STUDENT.parent
sys.path.insert(0, str(STUDENT))
sys.path.insert(0, str(REPO))

import torch  # noqa: E402

torch.set_num_threads(4)
import my_network  # noqa: E402
import my_selfplay  # noqa: E402
import my_symmetry as S  # noqa: E402
from my_env_config import TRAIN_SPAWN, TRAIN_T_MAX, Task  # noqa: E402
from tools import policies  # noqa: E402
from aircombat_gym.wvr.envs.base import Initial  # noqa: E402

SUB = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(r"C:\aircombat-ab\submit_s65_78000")
OPPS = [r"C:\aircombat-ab\comp\results\round3.zips\teamA_aggro.zip",
        r"C:\aircombat-ab\comp\results\round3.zips\teamB_hitrun.zip",
        r"C:\aircombat-ab\comp\results\round3.zips\teamB_turnfight.zip",
        r"C:\aircombat-ab\hunt\x512\rivals\v2_last.zip"]


def _policy_game(seed, opp):
    act, _note, _mode = policies.load(SUB, SUB / "policy_net.zip")
    pol = my_network.load(opp, "cpu").policy
    pol.set_training_mode(False)

    class Match(Task):
        swap_seats = False

        def _foe_for(self, rng, s):
            rng.uniform(*s.foe_turn_deg_s)
            rng.random()
            return my_selfplay.Driver(my_selfplay._Slot("blue", pol), self, deterministic=True)

    env = Match(action_mode="continuous", seed=seed, spawn=TRAIN_SPAWN, selfplay=True, t_max=TRAIN_T_MAX)
    obs, _ = env.reset(seed=seed)
    rows = []
    while True:
        a = np.asarray(act(obs), dtype=np.float32).ravel()
        rows.append((np.array(obs, dtype=np.float64), a.copy()))
        obs, _, term, trunc, info = env.step(a)
        if term or trunc:
            return rows, info["outcome"]


def check_obs():
    sys.path.insert(0, str(SUB))
    import wrappers as W
    import my_observation_v9 as V9
    sign = S.obs_sign_v9(V9.NAMES)
    worst, n = 0.0, 0
    for k, opp in enumerate(OPPS):
        rows, out = _policy_game(1000 + k, opp)
        sa, sb = W.State(), W.State()
        for o, a in rows:
            xa = np.asarray(sa(o), dtype=np.float64)[:V9.DIM]
            xb = np.asarray(sb(S.mirror_raw(o)), dtype=np.float64)[:V9.DIM]
            sa.note_action(a)
            am = a.copy()
            am[0] = -am[0]
            sb.note_action(am)
            worst = max(worst, float(np.abs(xb - sign * xa).max()))
            n += 1
        print(f"  관측 판 {k} ({Path(opp).stem}, {out}, {len(rows)} 스텝)", flush=True)
    print(f"관측: {n} 스텝, 반전 관측 - 부호 x 원본 관측 최대 차 {worst:.3e}")
    return worst


class _Script:
    """열린 고리 조종사 -- 미리 뽑은 (기수, 속도) 변화열을 그대로 낸다."""

    name = "script"

    def __init__(self, seq, flip):
        self.seq, self.flip, self.k = seq, flip, 0

    def reset(self):
        self.k = 0

    def act(self, info=None, obs=None):
        h, v = self.seq[min(self.k, len(self.seq) - 1)]
        self.k += 1
        return ((-h if self.flip else h), v, 0.0)


def _open_loop(seed, seq_red, seq_blue, mirror):
    class Match(Task):
        swap_seats = False

        def _arena(self, rng, s):
            ic, foe = super()._arena(rng, s)
            if mirror:
                ic = Initial(ic.name, tuple((-x, y) for x, y in ic.xy), tuple(-p for p in ic.psi_deg), ic.v_kt, ic.alt_ft)
            return ic, foe

        def _foe_for(self, rng, s):
            rng.uniform(*s.foe_turn_deg_s)
            rng.random()
            return _Script(seq_blue, mirror)

    env = Match(action_mode="continuous", seed=seed, spawn=TRAIN_SPAWN, selfplay=True, t_max=TRAIN_T_MAX)
    obs, _ = env.reset(seed=seed)
    tr = [np.array(obs, dtype=np.float64)]
    for h, v in seq_red:
        a = np.array([(-h if mirror else h) / 30.0, v / 20.0], dtype=np.float32)
        obs, _, term, trunc, info = env.step(a)
        tr.append(np.array(obs, dtype=np.float64))
        if term or trunc:
            return np.array(tr), info["outcome"]
    return np.array(tr), "open"


def check_physics():
    """같은 기수 명령을 오른쪽 · 왼쪽 (반전) 으로 30 초 누르고 있을 때 10 ~ 30 초 평균 선회율을 견준다.
    궤적 전체를 비트로 대지 않는 이유: 원본 환경의 출발 뱅크가 두 좌석 모두 -0.12 도 (거울상이 아니다) 이고,
    열린 고리라 선회 진입의 작은 차가 그대로 쌓인다 (같은 명령 600 스텝 뒤 위치 수 km 차)."""
    still = [(0.0, 0.0)] * 700
    worst = 0.0
    for hdg in (30.0, 3.5, 2.5, 1.0):
        seq = [(hdg, 0.0)] * 600
        a, _ = _open_loop(2000, seq, still, mirror=False)
        b, _ = _open_loop(2000, seq, still, mirror=True)

        def rate(tr):
            d = np.unwrap(tr[200:600, 11])
            return math.degrees(d[-1] - d[0]) / (400 * 0.05)
        ra, rb = rate(a), rate(b)
        rel = (abs(rb) - abs(ra)) / abs(ra)
        worst = max(worst, abs(rel))
        print(f"  기수 명령 {hdg:4.1f} 도: 오른쪽 {ra:+.2f} 도/초 · 왼쪽 {rb:+.2f} 도/초 ({rel * 100:+.1f} %)", flush=True)
    print(f"물리: 정상 선회율 좌우 차 최대 {worst * 100:.1f} %")
    return worst


if __name__ == "__main__":
    w_obs = check_obs()
    w_phy = check_physics()
    ok = w_obs < 1e-3 and w_phy < 0.05
    print("통과" if ok else "실패 -- 관측 대응표가 맞지 않거나 좌우 선회율 차가 5 % 를 넘는다")
