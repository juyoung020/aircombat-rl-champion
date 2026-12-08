"""BT v5 배치판 (`gpu/script_bots.BatchBT5`) 대조 -- CPU 원본 (`my_bt5.RuleBT5`, 대회 환경 `info` 로 조종) 과.

    python gpu/bt5_verify.py record --opp ace --games 16 --out rec_bt5_ace.pkl
        CPU (JSBSim, `my_env_config.Task` 출발) 에서 bt5 를 파랑에 두고 상대(빨강)와 붙인다.  판마다 bt5 가 받은
        관측 39 채널 · 낸 행동 · 가지(mode) 를 적는다.  상대: 봇 이름 (`ace` · `bt4` ...) · `team:<교수님 형식 폴더>`.
    python gpu/bt5_verify.py replay rec_*.pkl [--device cpu]
        기록한 관측을 그대로 배치판에 넣어 매 스텝 행동 · 가지를 비교한다 (열린 고리 -- 같은 입력).
        CPU 는 대회 `info` (JSBSim 배정밀도) 를, GPU 는 관측 float32 에서 다시 만든 기하를 쓰므로 문턱 바로 위
        스텝에서 가지가 드물게 갈릴 수 있다 -- 그 비율을 본다.
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import pickle
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDENT = HERE.parent
for _p in (str(HERE), str(STUDENT), str(STUDENT.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

OBS_TO_S = (0, 1, 2, 9, 10, 11, 3, 4, 5)
_FLIP = {"kill": "died", "died": "kill", "mutual": "mutual", "timeout": "timeout"}


def _rec_job(job):
    seed, opp, swapped = job
    import numpy as np
    import torch
    torch.set_num_threads(1)
    import my_bt4  # noqa: F401 -- BY_NAME 에 bt4
    import my_bt5
    import my_h2h
    from my_env_config import TRAIN_SPAWN, TRAIN_T_MAX, Task
    from aircombat_gym.wvr.baselines import BY_NAME

    rec = dict(obs=[], act=[], mode=[])

    class Rec:
        name = "rec"

        def __init__(self):
            self.bt = my_bt5.RuleBT5()

        def reset(self):
            self.bt.reset()

        def act(self, info=None, obs=None):
            rec["obs"].append(np.asarray(obs, dtype=np.float32).copy())
            dh, dv = self.bt.act(info, obs)
            rec["act"].append((dh, dv))
            rec["mode"].append(self.bt.mode)
            return dh, dv, 0.0

    class Match(Task):
        swap_seats = False

        def _arena(self, rng, s):
            ic, foe = super()._arena(rng, s)
            if swapped:
                sw = lambda pair: (pair[1], pair[0])                # noqa: E731
                ic = type(ic)(ic.name, sw(ic.xy), sw(ic.psi_deg), sw(ic.v_kt), sw(ic.alt_ft))
            return ic, foe

        def _foe_for(self, rng, s):
            rng.uniform(*s.foe_turn_deg_s)
            rng.random()
            return Rec()

    env = Match(action_mode="discrete", seed=seed, spawn=TRAIN_SPAWN, selfplay=True, t_max=TRAIN_T_MAX)
    if opp.startswith("team:"):
        spec = my_h2h._team(opp[5:])
        red = my_h2h._TeamPilot(spec[1], spec[2])
    else:
        red = BY_NAME[opp]()
    obs, info = env.reset(seed=seed)
    red.reset()
    while True:
        a = env.encode_action(red.act(env._last["red"], obs))
        obs, _, term, trunc, info = env.step(a)
        if term or trunc:
            break
    rec["outcome"] = _FLIP[info["outcome"]]
    rec.update(seed=seed, swapped=swapped, opp=opp, t=float(info["t"]))
    rec["obs"] = np.stack(rec["obs"])
    rec["act"] = np.asarray(rec["act"], dtype=np.float64)
    return rec


def cmd_record(a) -> int:
    jobs = [(a.seed0 + g // 2, a.opp, bool(g % 2)) for g in range(a.games)]
    with mp.get_context("spawn").Pool(a.procs) as pool:
        rows = pool.map(_rec_job, jobs)
    pickle.dump(rows, open(a.out, "wb"))
    print(f"[record] {a.out}: 판 {len(rows)}  결과 (bt5 기준) {dict(Counter(r['outcome'] for r in rows))}  "
          f"스텝 {sum(len(r['obs']) for r in rows):,}")
    return 0


def cmd_replay(a) -> int:
    import numpy as np
    import torch
    import my_bt5 as M
    import script_bots as SB
    dev = a.device
    bad = 0
    for path in a.files:
        rows = pickle.load(open(path, "rb"))
        G, L = len(rows), max(len(r["obs"]) for r in rows)
        S = np.zeros((G, L, 2, 9), dtype=np.float32)
        live = np.zeros((G, L), dtype=bool)
        for g, r in enumerate(rows):
            o = r["obs"]
            S[g, :len(o), 1] = o[:, list(OBS_TO_S)]
            S[g, :len(o), 0] = o[:, [15 + i for i in OBS_TO_S]]
            live[g, :len(o)] = True
        St = torch.from_numpy(S).to(dev)
        b = SB.make("bt5", G, dev)
        out = np.zeros((G, L, 2))
        mode = np.zeros((G, L), dtype=np.int64)
        Sb = torch.zeros(G, 2, 9, device=dev)
        for t in range(L):
            k = torch.full((G,), t + 1, dtype=torch.int64, device=dev)
            Sb.copy_(St[:, t])
            out[:, t] = b.act(Sb[:, 1], Sb[:, 0], k).double().cpu().numpy()
            mode[:, t] = b.mode.cpu().numpy()
        ref = np.zeros((G, L, 2))
        mref = np.full((G, L), -1, dtype=np.int64)
        for g, r in enumerate(rows):
            ref[g, :len(r["act"])] = r["act"]
            mref[g, :len(r["mode"])] = r["mode"]
        err = np.abs(out - ref.astype(np.float32).astype(np.float64))
        err[~live] = 0.0
        steps = int(live.sum())
        big = err.max(-1) > 1e-2
        mm = (mode != mref) & live
        first = [int(np.argmax(big[g])) if big[g].any() else -1 for g in range(G)]
        print(f"\n[replay] {Path(path).name}: bt5 vs {rows[0]['opp']}  판 {G}  스텝 {steps:,}  "
              f"결과 {dict(Counter(r['outcome'] for r in rows))}")
        print(f"  행동 오차 최대 기수 {err[..., 0].max():.3g} 도 / 속도 {err[..., 1].max():.3g} kt   "
              f"평균 {err[..., 0][live].mean():.2e} / {err[..., 1][live].mean():.2e}")
        print(f"  0.01 넘게 다른 스텝 {int(big.sum())} / {steps:,} ({big.sum() / max(1, steps):.2e})   "
              f"가지가 다른 스텝 {int(mm.sum())} ({mm.sum() / max(1, steps):.2e})")
        cpu_m = Counter(M.MODE_NAMES[int(x)] for x in mref[live])
        gpu_m = Counter(M.MODE_NAMES[int(x)] for x in mode[live])
        print(f"  가지 분포 CPU {dict(cpu_m)}\n            GPU {dict(gpu_m)}")
        for g in [g for g in range(G) if first[g] >= 0][:a.show]:
            t = first[g]
            print(f"    판 {g} (시드 {rows[g]['seed']}{' 바꿈' if rows[g]['swapped'] else ''}) 스텝 {t + 1}: "
                  f"CPU {ref[g, t].round(4).tolist()} {M.MODE_NAMES[mref[g, t]]}  "
                  f"GPU {out[g, t].round(4).tolist()} {M.MODE_NAMES[mode[g, t]]}")
        bad += int(big.sum() > a.tol * steps)
    print(f"\n{'통과' if bad == 0 else f'{bad} 개 걸림'} (허용 {a.tol:.0e})")
    return int(bad != 0)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record")
    r.add_argument("--opp", default="ace")
    r.add_argument("--games", type=int, default=16)
    r.add_argument("--seed0", type=int, default=7000)
    r.add_argument("--procs", type=int, default=4)
    r.add_argument("--out", required=True)
    p = sub.add_parser("replay")
    p.add_argument("files", nargs="+")
    p.add_argument("--device", default="cpu")
    p.add_argument("--tol", type=float, default=1e-3)
    p.add_argument("--show", type=int, default=4)
    a = ap.parse_args(argv)
    return {"record": cmd_record, "replay": cmd_replay}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
