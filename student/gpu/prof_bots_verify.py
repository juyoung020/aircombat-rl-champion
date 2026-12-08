"""교수님 봇 넷 배치판 (`gpu/script_bots.BatchProf` -- pursuit · lead · circler · evader) 을 교수님 CPU 원본과 대조.

    python gpu/prof_bots_verify.py [--games 20] [--procs 10]
        교수님 `templates/project_wvr/arena.ArenaEnv` (config.yaml 출발 · 고도 띠 · 120 초 · 체력 판정) 에서 봇을 파랑에
        앉혀 판을 돌리고 (빨강 = ace 또는 무작위로 잡은 행동), 봇이 받은 관측 39 채널과 낸 세 델타를 매 스텝 적는다.
        그 관측을 **그대로** 배치판에 넣어 매 스텝 (기수, 속도, 고도) 델타를 비교한다 (열린 고리 -- 같은 입력).
        circler 는 arena 와 같은 4 deg/s 로 고정, evader 는 CPU 가 뽑은 브레이크 길이 · 방향을 그 스텝에 넣는다.
    python gpu/prof_bots_verify.py graph [--n 1024]
        GPU 엔진 닫힌 고리 (봇 좌석 1, 상대 ace) 에서 eager 봇과 CUDA 그래프 재생 봇이 비트로 같은가 (학습은 롤아웃
        그래프 안에서 봇을 돌린다).
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDENT = HERE.parent
ROOT = STUDENT.parent
for _p in (str(HERE), str(STUDENT), str(ROOT), str(ROOT / "templates" / "project_wvr")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

#: 관측 39 채널 중 한 기체 15 칸 -> 엔진 상태 9 칸 (`script_bots_verify.OBS_TO_S` 와 같다)
OBS_TO_S = (0, 1, 2, 9, 10, 11, 3, 4, 5)
BOTS = ("pursuit", "lead", "circler", "evader")


def _rec_job(job):
    seed, bot, red_mode, swapped = job
    import numpy as np
    import arena
    from aircombat_gym.wvr.baselines import BY_NAME, Evader

    cfg = arena.load_config()
    rec = dict(obs=[], act=[], dur=[], side=[])

    class Rec:
        name = "rec"

        def __init__(self, inner):
            self.b = inner

        def reset(self):
            self.b.reset()

        def act(self, info=None, obs=None):
            prev = getattr(self.b, "breaking", 0)
            d = self.b.act(info, obs)
            rec["obs"].append(np.asarray(obs, dtype=np.float32).copy())
            rec["act"].append(tuple(float(x) for x in d))
            started = bot == "evader" and prev == 0 and self.b.breaking > 0
            rec["dur"].append(int(self.b.breaking) if started else 0)
            rec["side"].append(float(self.b.side) if started else 1.0)
            return d

    class RecTeam:
        name = bot
        mode = None

        def pilot(self, env):
            return Rec(Evader(env._rng) if bot == "evader" else BY_NAME[bot]())

    env = arena.ArenaEnv(cfg["start"], RecTeam(), action_mode="discrete",
                         altitude_band_ft=cfg["altitude_band_ft"], time_limit_s=cfg["time_limit_s"],
                         decide_on_health=True)
    obs, _ = env.reset(seed=seed, options={"swapped": swapped})
    red = BY_NAME["ace"]()
    red.reset()
    rng = np.random.default_rng(seed + 7)
    a_hold, left = 0, 0
    while True:
        if red_mode == "ace":
            a = env.encode_action(red.act(env._last["red"], obs))
        else:                                   # 무작위 행동을 0.5 ~ 3 초 잡는다 (봇이 여러 기하를 보게)
            if left <= 0:
                a_hold, left = int(rng.integers(env.action_space.n)), int(rng.integers(10, 60))
            a, left = a_hold, left - 1
        obs, _, term, trunc, info = env.step(a)
        if term or trunc:
            break
    rec.update(seed=seed, bot=bot, red=red_mode, swapped=swapped, outcome=info["outcome"], t=float(info["t"]))
    for k in ("obs", "act"):
        rec[k] = np.asarray(rec[k], dtype=np.float32 if k == "obs" else np.float64)
    rec["dur"] = np.asarray(rec["dur"], dtype=np.int32)
    rec["side"] = np.asarray(rec["side"], dtype=np.float32)
    return rec


def _replay(rows, bot) -> dict:
    import numpy as np
    import torch
    import script_bots as SB
    G = len(rows)
    L = max(len(r["obs"]) for r in rows)
    S = np.zeros((G, L, 2, 9), dtype=np.float32)
    live = np.zeros((G, L), dtype=bool)
    dur = np.zeros((G, L), dtype=np.int32)
    side = np.ones((G, L), dtype=np.float32)
    ref = np.zeros((G, L, 3))
    for g, r in enumerate(rows):
        o, n = r["obs"], len(r["obs"])
        S[g, :n, 1] = o[:, list(OBS_TO_S)]                       # 봇 = 관측의 own
        S[g, :n, 0] = o[:, [15 + i for i in OBS_TO_S]]           # 상대 = opp
        live[g, :n] = True
        dur[g, :n], side[g, :n] = r["dur"], r["side"]
        ref[g, :n] = r["act"]
    b = SB.BatchProf(bot, G, "cpu")
    if bot == "circler":
        b.fixed_rate = 4.0                                       # `arena.Team.pilot` -> `Circler()` 기본값
    out = np.zeros((G, L, 3))
    St = torch.from_numpy(S)
    for t in range(L):
        if bot == "evader":
            b.force = (torch.from_numpy(dur[:, t]), torch.from_numpy(side[:, t]))
        k = torch.full((G,), t + 1, dtype=torch.int64)
        out[:, t] = b.act(St[:, t, 1], St[:, t, 0], k).double().numpy()
    err = np.abs(out - ref)
    err[~live] = 0.0
    bad = err.max(-1) > 1e-6
    steps = int(live.sum())
    first = [int(np.argmax(bad[g])) if bad[g].any() else -1 for g in range(G)]
    return dict(G=G, steps=steps, bad=int(bad.sum()), games_bad=sum(1 for f in first if f >= 0),
                err=err.reshape(-1, 3).max(0).tolist(), first=first, out=out, ref=ref,
                nz=[int((np.abs(ref[..., c]) > 0)[live].sum()) for c in range(3)])


def cmd_check(a) -> int:
    import numpy as np
    from collections import Counter
    jobs = [(a.seed0 + i, bot, mode, sw) for bot in BOTS for i in range(a.games)
            for mode in ("ace", "rand") for sw in (False, True)]
    t0 = time.time()
    with mp.get_context("spawn").Pool(a.procs) as pool:
        rows = pool.map(_rec_job, jobs, chunksize=1)
    print(f"[기록] 교수님 arena 판 {len(rows)} 개 ({time.time() - t0:.0f} s) -- 봇 {len(BOTS)} x 시드 {a.games} x 빨강 "
          f"(ace / 무작위) x 출발 (그대로 / 바꿈)")
    fails = 0
    for bot in BOTS:
        rs = [r for r in rows if r["bot"] == bot]
        res = _replay(rs, bot)
        oc = Counter(r["outcome"] for r in rs)
        print(f"  {bot:8s} 판 {res['G']:3d}  스텝 {res['steps']:7,}  다른 스텝 {res['bad']:4d}  다른 판 {res['games_bad']:3d}   "
              f"최대 오차 (기수 {res['err'][0]:g}, 속도 {res['err'][1]:g}, 고도 {res['err'][2]:g})   "
              f"0 아닌 명령 수 {res['nz']}"
              + (f"  브레이크 시작 {sum(int((r['dur'] > 0).sum()) for r in rs)}" if bot == "evader" else "")
              + f"   판 결과(빨강 기준) {dict(oc)}")
        for g in [g for g in range(res["G"]) if res["first"][g] >= 0][:a.show]:
            t = res["first"][g]
            print(f"      판 {g} (시드 {rs[g]['seed']} 빨강 {rs[g]['red']}{' 바꿈' if rs[g]['swapped'] else ''}) 스텝 {t + 1}: "
                  f"CPU {np.round(res['ref'][g, t], 4).tolist()}  GPU {np.round(res['out'][g, t], 4).tolist()}")
        fails += int(res["bad"] > a.tol * res["steps"])
    print("통과" if fails == 0 else f"{fails} 개 봇이 허용 ({a.tol:g}) 을 넘게 다르다")
    return int(fails != 0)


def cmd_graph(a) -> int:
    import torch
    import combat as C
    import script_bots as SB
    from my_env_config import TRAIN_SPAWN as SP, TRAIN_T_MAX
    dev = "cuda"
    bad = 0
    for name in BOTS:
        eng = C.BatchEngine(a.n, device=dev, seed=a.seed, t_max=TRAIN_T_MAX, auto_reset=True,
                            spawn=SP.layout, swap_p=0.5, arena_x_m=SP.arena_x_m,
                            arena_speed_kt=SP.arena_speed_kt, arena_speed_frac=SP.arena_speed_frac,
                            heading_jitter_deg=SP.heading_jitter_deg, reset_mode="index")
        S = eng.reset(seed=a.seed)
        be, bg = SB.make(name, a.n, dev), SB.make(name, a.n, dev)
        Sbuf = torch.zeros_like(S)
        kbuf = torch.ones(a.n, dtype=torch.int64, device=dev)
        Sbuf.copy_(S)
        out_e = be.act(Sbuf[:, 1], Sbuf[:, 0], kbuf).clone()
        bg.act(Sbuf[:, 1], Sbuf[:, 0], kbuf)          # 데우기 -- 같은 상태 전이 한 번
        torch.cuda.synchronize()
        gr = torch.cuda.CUDAGraph()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            with torch.cuda.graph(gr):                 # 녹화는 실행하지 않는다
                out_g = bg.act(Sbuf[:, 1], Sbuf[:, 0], kbuf)
        torch.cuda.current_stream().wait_stream(s)
        worst, diff, fired = 0.0, 0, 0
        for t in range(1, a.steps):
            d = torch.zeros(a.n, 2, 3, device=dev)
            d[:, 1] = out_e
            d[:, 0] = C.ace_deltas(S)[:, 0]
            S, info = eng.step(S, d)
            Sbuf.copy_(S)
            kbuf.copy_(eng.n_step.to(torch.int64) + 1)
            out_e = be.act(Sbuf[:, 1], Sbuf[:, 0], kbuf).clone()
            gr.replay()
            e = float((out_e - out_g).abs().max())
            worst = max(worst, e)
            diff += int(e > 0)
            fired += int((out_e.abs().sum(-1) > 0).sum())
        print(f"[graph] {name:8s} 배치 {a.n}  {a.steps - 1} 스텝 (판 자동 리셋 포함)  eager 대 그래프 재생 최대 차 {worst:g}  "
              f"다른 스텝 {diff}  0 아닌 명령 {fired:,}")
        bad += int(worst > 0)
    print("통과" if bad == 0 else f"{bad} 개 봇이 다르다")
    return bad


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", nargs="?", default="check", choices=("check", "graph"))
    ap.add_argument("--games", type=int, default=20)
    ap.add_argument("--seed0", type=int, default=1000)
    ap.add_argument("--procs", type=int, default=10)
    ap.add_argument("--show", type=int, default=3)
    ap.add_argument("--tol", type=float, default=1e-3, help="다른 스텝 허용 비율 (float32 대 float64 격자 경계)")
    ap.add_argument("--n", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    return cmd_check(a) if a.cmd == "check" else cmd_graph(a)


if __name__ == "__main__":
    raise SystemExit(main())
