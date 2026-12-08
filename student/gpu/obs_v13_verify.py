"""관측 판 13 대조 (12-02) -- CPU `my_observation_v13.State` 대 배치판 `gpu/obs_v13.BatchState` (판 11 대조 `obs_v11_verify` 를 그대로 옮김).

    python gpu/obs_v11_verify.py [--rec <rec_*.npy 폴더>] [--steps 4000] [--device cpu|cuda] [--grid 9|q27]
    python gpu/obs_v11_verify.py --vec          학습 배선 (GpuVec 판 9 의 스택) 대 CPU State

기록한 원시 39 채널 판 (`tools_obs9/record.py`) 을 두 구현에 같은 순서로 먹인다.  행동은 무작위 -- 교수님 9 칸
(`--grid 9`) 또는 잘게 자른 격자의 값 (`--grid q27`, 기수 0 · +-1 · +-2.5 · +-3.5 · +-30 도) 을 도 · kt 로 알린다.
배치판은 판 8 의 389 칸을 torch 로 (`--device cpu`, float64) 또는 융합 커널로 (`--device cuda`, float32) 낸 뒤 94 칸을
모은다.  두 출력을 fp16 으로 반올림해 (학습 버퍼 · 제출 경로와 같다) 칸별 최대 차를 낸다.
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
STUDENT = os.path.dirname(HERE)
for p in (os.path.dirname(STUDENT), STUDENT, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import my_observation_v13 as M9  # noqa: E402  (이름은 판 9 대조 그대로)
from gpu import obs_v13 as G9  # noqa: E402

DEF_REC = os.path.join(os.environ.get("AIRCOMBAT_OBS9_DATA", "C:/aircombat-ab/obs9"), "rec")
Q27_H = (0.0, 1.0, -1.0, 2.5, -2.5, 3.5, -3.5, 30.0, -30.0)


def to_engine(raw: np.ndarray, device, dtype):
    """원시 39 채널 한 줄 -> (S (1, 2, 9), pqr, nv (1, 2, 3), health, track (1, 2), t_rem (1,))."""
    def ac(b):
        return [raw[b + 0], raw[b + 1], raw[b + 2], raw[b + 9], raw[b + 10], raw[b + 11],
                raw[b + 3], raw[b + 4], raw[b + 5]]
    t = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float64), device=device, dtype=dtype)   # noqa: E731
    return (t([[ac(0), ac(15)]]), t([[raw[12:15], raw[27:30]]]), t([[raw[6:9], raw[21:24]]]),
            t([raw[30:32]]), t([raw[32:34]]), t([raw[38]]))


def vec_check(steps: int, tol: float, n: int = 8) -> int:
    """학습 배선 (`gpu/vec.GpuVec(obs_version=13)`, CUDA 그래프 · 융합 커널) 의 스택 대 CPU `State`.

    엔진 상태로 39 채널을 다시 만들어 (학습자 좌석 · 상대 좌석 둘 다) CPU `State` 에 먹이고, 학습자 스택 앞 94 칸 ·
    상대 스택과 댄다.  판을 6 초로 줄여 판 경계 (자동 리셋) 도 지난다."""
    from gpu import vec as V
    v = V.GpuVec(n, device="cuda", opponent="self", t_max=6.0, seed=3, graph="full", log_envs=0,
                 replay_env=None, bootstrap=True, obs_version=13)
    v.reset(seed=3)
    rng = np.random.default_rng(1)
    cpu = [[M9.State(), M9.State()] for _ in range(n)]
    worst = np.zeros((2, M9.DIM))
    new = 0
    cls = np.zeros((2, 6), dtype=np.int64)

    def raw39(i: int, seat: int) -> np.ndarray:
        S = v.eng.S[i].double().cpu().numpy()
        npl = v._v5_npl[i].double().cpu().numpy()
        pqr = v._v5_pqr[i].double().cpu().numpy()
        hp, tr = v.eng.health[i].cpu().numpy(), v.eng.track[i].cpu().numpy()
        out = []
        for k in (seat, 1 - seat):
            x, y, h, phi, th, psi, vx, vy, vz = S[k]
            out += [x, y, h, vx, vy, vz, npl[k, 0], npl[k, 1], -npl[k, 2], phi, th, psi, *pqr[k]]
        out += [hp[seat], hp[1 - seat], tr[seat], tr[1 - seat], 0.0, 0.0, 0.0, 0.0,
                float(v.eng.t_max - v.eng.t[i])]
        return np.asarray(out, dtype=np.float32)

    noop = int(V.C.ACT.NOOP)                               # 상대 좌석은 정책이 없어 변화 0 칸을 낸다 (`_static`)
    for k in range(steps):
        a = torch.as_tensor(rng.integers(0, 9, n))
        for i in range(n):
            for seat in (0, 1):
                ref = cpu[i][seat](raw39(i, seat))
                new += int(cpu[i][seat].new_episode)
                if cpu[i][seat].new_episode:
                    cls[seat][int(np.argmax(ref[108:114]))] += 1
                got = (v.stack[i, :M9.DIM] if seat == 0 else v.foe_stack[i, :M9.DIM]).float().cpu().numpy()
                worst[seat] = np.maximum(worst[seat], np.abs(ref - got))
            cpu[i][0].note_action(int(a[i]))
            cpu[i][1].note_action(noop)
        v.step(a.to(v.device))
    for seat, name in ((0, "학습자 좌석"), (1, "상대 좌석")):
        order = np.argsort(-worst[seat])
        print(f"{name}: 최대 차 {worst[seat].max():.3e}   위 5: "
              + ", ".join(f"{M9.NAMES[i]} {worst[seat][i]:.2e}" for i in order[:5]))
    print(f"출발 7 칸 최대 차 -- 학습자 {worst[0, 108:].max():.3e}  상대 {worst[1, 108:].max():.3e}")
    print("출발 분류 (판 시작마다, 좌석 0 / 1): 나란히서 · 나란히동 · 쫓음 · 쫓김 · 정면 · 그 외", cls.tolist())
    ok = bool(worst.max() <= tol)
    print(f"학습 배선 대 CPU State -- {steps} 스텝 x {n} 환경, 판 경계 {new} 번   {'통과' if ok else '실패'}")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vec", action="store_true", help="학습 배선 (GpuVec 판 9, cuda) 의 스택을 CPU State 와 댄다")
    ap.add_argument("--rec", default=DEF_REC)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--grid", default="q27", choices=("9", "q27"))
    ap.add_argument("--tol", type=float, default=2e-3)
    args = ap.parse_args()
    if args.vec:
        return vec_check(min(args.steps, 400), args.tol)
    dev = torch.device(args.device)
    dtype = torch.float32 if dev.type == "cuda" else torch.float64
    raw = np.load(sorted(glob.glob(os.path.join(args.rec, "rec_*.npy")))[0]).astype(np.float32)[:args.steps]
    rng = np.random.default_rng(0)
    hs = Q27_H if args.grid == "q27" else (0.0, 30.0, -30.0)
    cpu = M9.State()
    bs = G9.BatchState(1, dt=0.05, t_max=cpu.core.t_max, device=dev, dtype=dtype)
    fo = None
    if dev.type == "cuda":
        import fused_obs as FO
        fo = FO.FusedObs(bs)
    worst = np.zeros(M9.DIM)
    new = 0
    hold = (0.0, 0.0)
    for k, o in enumerate(raw):
        a = cpu(o)
        new += int(cpu.new_episode)
        S, pqr, nv, hp, trk, trem = to_engine(o.astype(np.float64), dev, dtype)
        bs.snap()
        x = fo(S) if fo is not None else bs(S)
        bs.post(S)
        b = bs.compose(S, x, pqr, nv, hp, trk, trem)[0].to(torch.float16).float().cpu().numpy()
        worst = np.maximum(worst, np.abs(a - b))
        if k % 7 == 0:                       # 같은 명령을 몇 스텝 누르고 있는다 (뱅크 목표가 자리 잡게)
            hold = (float(rng.choice(hs)), float(rng.choice((0.0, 20.0, -20.0))))
        cpu.note_deltas(*hold)
        dh = torch.tensor([hold[0]], device=dev, dtype=dtype)
        dv = torch.tensor([hold[1]], device=dev, dtype=dtype)
        (fo if fo is not None else bs).note_deltas(dh, dv)
    order = np.argsort(-worst)
    path = "융합 커널 fp32" if fo is not None else "torch fp64"
    print(f"{len(raw)} 스텝, 판 경계 {new} 번, 행동 격자 {args.grid}, 배치판 {dev.type} ({path})")
    print("칸별 최대 차 (fp16 반올림 뒤) 위 8: " + ", ".join(f"{M9.NAMES[i]} {worst[i]:.2e}" for i in order[:8]))
    ok = bool(worst.max() <= args.tol)
    print(f"최대 차 {worst.max():.3e}, 차가 1e-3 넘는 칸 {int((worst > 1e-3).sum())} / {M9.DIM}   {'통과' if ok else '실패'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
