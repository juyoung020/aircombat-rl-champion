"""교수님 배틀 (`templates/project_wvr/match.py`) 을 돌리며 우리 제출 정책이 받은 원시 39 채널 관측을 적는다 (CPU).

    python student/tools_obs9/record.py <상대> <저장 .npy> <시드 시작> [시드 수]

상대는 스크립트 봇 이름 (ace · pursuit · lead · circler · evader) 이나 정책 폴더 경로.  빨강 = 제출 폴더
(`players/2024130045_JuyoungKim`).  시드마다 자리 맞바꿔 두 판이다.  저장 = 판을 이어 붙인 (N, 39) --
`collect.py` 가 읽는 `rec_*.npy` 와 같은 꼴.  상대도 같은 제출 폴더면 두 좌석이 한 줄씩 번갈아 적힌다.
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
W = os.path.join(ROOT, "templates", "project_wvr")
SUB = os.path.join(W, "players", "2024130045_JuyoungKim")

blue, out, seed0 = sys.argv[1], os.path.abspath(sys.argv[2]), sys.argv[3]
n = sys.argv[4] if len(sys.argv) > 4 else "4"
sys.path = [p for p in sys.path if "student" not in p]
sys.path.insert(0, W)
sys.path.insert(1, ROOT)
os.chdir(W)

import torch  # noqa: E402

torch.set_num_threads(1)
from tools import policies as TP  # noqa: E402

RAW = []
_load = TP.load


def load(d, w, device="cpu"):
    act, note, mode = _load(d, w, device)
    if os.path.normcase(os.path.abspath(str(d))) == os.path.normcase(SUB):
        def rec(obs):
            RAW.append(np.asarray(obs, dtype=np.float32).ravel().copy())
            return act(obs)
        return rec, note, mode
    return act, note, mode


TP.load = load
import match  # noqa: E402

try:
    match.main(["--red", SUB, "--blue", blue, "--n", n, "--seed0", seed0])
finally:
    np.save(out, np.array(RAW))
    print("저장", out, len(RAW), flush=True)
