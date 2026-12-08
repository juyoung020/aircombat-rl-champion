"""기록한 원시 39 채널 판을 판 8 State (제출 정책) 와 판 9 State 둘 다로 돌려 특징을 모은다 (CPU).

    python student/tools_obs9/collect.py [--rec <rec_*.npy 폴더> ...] [--out <npz>] [--jobs 3] [--stride 3]

기록 파일 하나 = 판 여러 개를 이어 붙인 (N, 39) (`record.py` 가 만든다).  두 좌석을 한 줄씩 번갈아 적은 파일
(같은 스텝의 나 · 상대가 뒤바뀐 두 줄) 은 좌석별 두 흐름으로 가른다.  판 경계는 위치 점프 (State 와 같은 기준) 다.

66k 제출 정책을 흐름마다 처음부터 다시 돌린다 -- 판 8 State 의 내 행동 이력 · 오토파일럿 목표가 이 정책의
행동이 되고, 같은 행동을 판 9 State 에도 알린다 (`note_action`).  저장 (자료 폴더의 `obs9_feats.npz`):

    x8      (N, 438)  판 8 정책 입력 (제출 `wrappers.State` 출력), fp16
    keep    (438,)    정책망이 보는 칸
    logit   (N, 9)    66k 정책의 행동 logit (정답)
    x9      (N, K)    판 9 정책 입력 + 후보 칸 (`candidates.NAMES`), fp16
    raw     (N, 39)   원시 관측
    ep      (N,)      판 번호 (전체 통산),  src (N,) 흐름 번호,  stride  저장 간격

자료 폴더는 환경 변수 `AIRCOMBAT_OBS9_DATA` (기본 `C:/aircombat-ab/obs9`), 기록은 그 안의 `rec/`.
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
STUDENT = os.path.dirname(HERE)
ROOT = os.path.dirname(STUDENT)
SUB = os.path.join(ROOT, "templates", "project_wvr", "players", "2024130045_JuyoungKim")
DATA = os.environ.get("AIRCOMBAT_OBS9_DATA", "C:/aircombat-ab/obs9")
DEF_REC = os.path.join(DATA, "rec")
DEF_OUT = os.path.join(DATA, "obs9_feats.npz")


def streams(path: str):
    """기록 파일 -> 좌석별 흐름 목록."""
    a = np.load(path).astype(np.float32)
    if len(a) > 3 and np.abs(a[0, 0:3] - a[1, 15:18]).max() < 1e-3 and np.abs(a[2, 0:3] - a[3, 15:18]).max() < 1e-3:
        return [a[0::2], a[1::2]]
    return [a]


def one(fn: str, stride: int = 1) -> dict:
    """기록 파일 하나 -> 특징 (작업 프로세스 하나가 돈다).  State 는 매 스텝 돌고, 저장만 `stride` 스텝마다 한다."""
    torch.set_num_threads(1)
    # 판 9 는 저장소의 모듈로, 판 8 (정답 정책) 은 제출 폴더 그대로.  제출 `wrappers` 가 `my_observation*` 를
    # sys.modules 에 올리므로 판 9 를 먼저 임포트해 저장소 쪽 판 8 을 잡게 한다 (둘은 같은 소스다).
    for p in (ROOT, STUDENT, HERE):
        if p not in sys.path:
            sys.path.insert(0, p)
    import candidates as C9
    if SUB not in sys.path:
        sys.path.insert(0, SUB)
    import policy as P

    X8, X9, LG, RAW, EP, SRC = [], [], [], [], [], []
    ep = -1
    for src, raw in enumerate(streams(fn)):
        pol = P.Policy(os.path.join(SUB, "policy_net.zip"))
        s9 = C9.State()
        for k, o in enumerate(raw):
            x8 = np.asarray(pol.state(o), dtype=np.float32)
            x = torch.as_tensor(x8).reshape(1, -1)
            z = ((x - pol.shift) * pol.scale).clamp(-pol.clip, pol.clip)
            h = torch.where(pol.keep, z, torch.zeros_like(z))
            with torch.no_grad():
                for w, b in pol.layers:
                    h = torch.tanh(torch.nn.functional.linear(h, w, b))
                lg = torch.nn.functional.linear(h, *pol.head)[0].numpy()
            a = int(lg.argmax())
            x9 = s9(o)
            assert s9.new_episode == pol.state.obs.new_episode
            if s9.new_episode or k == 0:
                ep += 1
            pol.state.note_action(a)
            s9.note_action(a)
            if k % stride == 0:
                X8.append(x8); X9.append(x9); LG.append(lg); RAW.append(o); EP.append(ep); SRC.append(src)
    # 두 State 의 출력은 이미 fp16 으로 반올림한 값이다 -- fp16 으로 들면 잃는 것 없이 절반이다
    return dict(fn=fn, x8=np.array(X8, dtype=np.float16), x9=np.array(X9, dtype=np.float16),
                logit=np.array(LG, dtype=np.float32), raw=np.array(RAW, dtype=np.float32),
                ep=np.array(EP), src=np.array(SRC), keep=pol.keep.numpy().ravel(), names9=np.array(C9.NAMES))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rec", nargs="+", default=[DEF_REC])
    ap.add_argument("--out", default=DEF_OUT)
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--stride", type=int, default=1, help="저장 간격 [스텝] (이웃 스텝은 거의 같은 상태다)")
    args = ap.parse_args()
    files = [f for d in args.rec for f in sorted(glob.glob(os.path.join(d, "rec_*.npy")))]
    t0 = time.time()
    from concurrent.futures import ProcessPoolExecutor
    parts = []
    with ProcessPoolExecutor(max_workers=max(1, min(4, args.jobs))) as ex:
        for r in ex.map(one, files, [args.stride] * len(files)):
            parts.append(r)
            print(f"{os.path.basename(r['fn'])}: {len(r['x9'])} 스텝, 흐름 {r['src'].max() + 1}, 판 {r['ep'].max() + 1}, "
                  f"{time.time() - t0:.0f} s", flush=True)
    ep0, src0, EP, SRC = 0, 0, [], []
    for r in parts:
        EP.append(r["ep"] + ep0)
        SRC.append(r["src"] + src0)
        ep0, src0 = EP[-1].max() + 1, SRC[-1].max() + 1
    cat = lambda k: np.concatenate([r[k] for r in parts])           # noqa: E731
    x9 = cat("x9")
    assert np.isfinite(x9).all()
    np.savez_compressed(args.out, x8=cat("x8"), keep=parts[0]["keep"], logit=cat("logit"), x9=x9, raw=cat("raw"),
                        ep=np.concatenate(EP), src=np.concatenate(SRC), names9=parts[0]["names9"],
                        stride=np.array(args.stride))
    print(f"저장 {args.out}: {len(x9)} 스텝, 판 {ep0}, 흐름 {src0}, 판 9 칸 + 후보 {x9.shape[1]} 칸")


if __name__ == "__main__":
    main()
