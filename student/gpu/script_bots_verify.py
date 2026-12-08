"""룰베이스 봇 배치판 (`gpu/script_bots.py`) 대조 -- CPU 원본 (`my_bt.RuleBT` · `my_bt2.RuleBT2`) 과.

    python gpu/script_bots_verify.py record --bot bt2 --opp ace --games 20 --out rec_ace.pkl
        CPU (JSBSim, 교수님 배틀 배치 `TRAIN_SPAWN` · `TRAIN_T_MAX`) 에서 봇을 파랑에 두고 상대(빨강)와 붙인다.
        판마다 봇이 받은 관측 39 채널 · 낸 행동 · 전술 · 판 결과를 적는다.  시드마다 출발 자리를 바꿔 두 판
        (my_h2h 와 같은 짝).  상대: 봇 이름 (`ace` ...) · `team:<교수님 형식 폴더>` · 가중치 zip (결정론).
    python gpu/script_bots_verify.py replay rec_*.pkl
        기록한 관측을 **그대로** 배치판에 넣어 매 스텝 행동 · 전술 · 부류를 비교한다 (열린 고리 -- 같은 입력).
    python gpu/script_bots_verify.py closed --bot bt2 --opp ace --n 2048
        GPU 엔진 닫힌 고리 (봇 좌석 0, 상대 좌석 1).  상대: ace · share:<공유 정책 폴더> · bt · bt2.
    python gpu/script_bots_verify.py league --bot bt2 --model <zip> --n 1024
        실제 배선 -- `GpuVec` + `League(script_seats=...)` 로 고정 정책(결정론)과 봇을 붙인다 (`foe_deltas` 경로).
    python gpu/script_bots_verify.py graph       CUDA 그래프 녹화 재생과 eager 가 같은 행동을 내는가
    python gpu/script_bots_verify.py bench       배치 크기별 봇 한 스텝 비용
"""
from __future__ import annotations

import argparse
import math
import multiprocessing as mp
import pickle
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDENT = HERE.parent
for _p in (str(HERE), str(STUDENT), str(STUDENT.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

#: 관측 39 채널 중 한 기체 15 칸 -> 엔진 상태 9 칸 [x, y, h, phi, theta, psi, vx, vy, vz]
OBS_TO_S = (0, 1, 2, 9, 10, 11, 3, 4, 5)
_FLIP = {"kill": "died", "died": "kill", "mutual": "mutual", "timeout": "timeout"}


# =====================================================================================================================
# CPU 기록
# =====================================================================================================================

_CACHE: dict = {}


def _rec_job(job):
    seed, bot, opp, swapped = job
    import numpy as np
    import torch
    torch.set_num_threads(1)
    import my_bt
    import my_bt2
    import my_h2h
    import my_network
    import my_selfplay
    from my_env_config import TRAIN_SPAWN, TRAIN_T_MAX, Task
    from aircombat_gym.wvr.baselines import BY_NAME

    rec = dict(obs=[], act=[], tac=[], mode=[], cls=None)
    import my_bt3
    import my_bt4
    cls = {"bt2": my_bt2.RuleBT2, "bt3": my_bt3.RuleBT3, "bt4": my_bt4.RuleBT4}.get(bot, my_bt.RuleBT)
    BM = {"bt2": my_bt2, "bt3": my_bt3, "bt4": my_bt4}.get(bot, my_bt2)

    class Rec:
        name = "rec"

        def __init__(self):
            self.bt = cls()

        def reset(self):
            self.bt.reset()

        def act(self, info=None, obs=None):
            rec["obs"].append(np.asarray(obs, dtype=np.float32).copy())
            dh, dv = self.bt.act(obs)
            rec["act"].append((dh, dv))
            if bot != "bt":
                b = self.bt
                rec["tac"].append(b.tactic)
                rec["mode"].append(b.mode)
                if rec["cls"] is None and b.tactic is not None:
                    rec["cls"] = next((i for i, (_, P) in BM.PROFILES.items() if P is b.P), 0)
            return dh, dv, 0.0

    if opp not in _CACHE:
        if opp in BY_NAME:
            _CACHE[opp] = opp
        elif opp.startswith("team:"):
            _CACHE[opp] = my_h2h._team(opp[5:])
        else:
            pol = my_network.load(opp, "cpu").policy
            pol.set_training_mode(False)
            _CACHE[opp] = pol
    spec = _CACHE[opp]

    class Match(Task):
        swap_seats = False

        def _arena(self, rng, s):
            ic, foe = super()._arena(rng, s)
            if swapped:
                sw = lambda pair: (pair[1], pair[0])                # noqa: E731
                ic = type(ic)(ic.name, sw(ic.xy), sw(ic.psi_deg), sw(ic.v_kt), sw(ic.alt_ft))
                self.swapped = True
            return ic, foe

        def _foe_for(self, rng, s):
            rng.uniform(*s.foe_turn_deg_s)
            rng.random()
            return Rec()

    cont = (not isinstance(spec, (str, tuple))) and (my_network.is_continuous(spec) or my_network.is_quant(spec))
    env = Match(action_mode="continuous" if cont else "discrete", seed=seed, spawn=TRAIN_SPAWN,
                selfplay=True, t_max=TRAIN_T_MAX)
    if isinstance(spec, str):
        red = BY_NAME[spec]()
    elif isinstance(spec, tuple):
        red = my_h2h._TeamPilot(spec[1], spec[2])
    else:
        red = my_selfplay.Driver(my_selfplay._Slot("red", spec), env, deterministic=True)
    obs, info = env.reset(seed=seed)
    red.reset()
    while True:
        if isinstance(spec, (str, tuple)):
            a = env.encode_action(red.act(env._last["red"], obs))
        else:
            red.act(None, obs)
            a = red.last[0]
        obs, _, term, trunc, info = env.step(a)
        if term or trunc:
            break
    rec["outcome"] = _FLIP[info["outcome"]]         # 봇 (파랑) 기준
    rec.update(seed=seed, swapped=swapped, bot=bot, opp=opp, t=float(info["t"]))
    rec["obs"] = np.stack(rec["obs"])
    rec["act"] = np.asarray(rec["act"], dtype=np.float64)
    return rec


def cmd_record(a) -> int:
    jobs = [(a.seed0 + i, a.bot, a.opp, sw) for i in range(a.games) for sw in (False, True)]
    t0 = time.time()
    with mp.get_context("spawn").Pool(a.procs) as pool:
        rows = pool.map(_rec_job, jobs, chunksize=1)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "wb") as f:
        pickle.dump(rows, f)
    c = Counter(r["outcome"] for r in rows)
    n = len(rows)
    print(f"[record] {a.bot} vs {a.opp}: {n} 판 {time.time() - t0:.0f} s  -> {a.out}")
    print(f"  봇 승 {c['kill'] / n:5.1%}  패 {c['died'] / n:5.1%}  동시 {c['mutual'] / n:5.1%}  "
          f"시간초과 {c['timeout'] / n:5.1%}")
    if a.bot != "bt":
        print(f"  부류 {dict(Counter(r['cls'] for r in rows))}  마지막 전술 {dict(Counter(r['tac'][-1] for r in rows))}")
    return 0


# =====================================================================================================================
# 열린 고리 -- 같은 관측을 넣는다
# =====================================================================================================================

_TAC = {0: None, 1: "dive", 2: "level", 3: "evade"}
_MODE = {0: "IN", 1: "DIVE", 2: "TRACK"}


def cmd_replay(a) -> int:
    import numpy as np
    import torch
    import script_bots as SB
    dev = a.device
    bad = 0
    for path in a.files:
        rows = pickle.load(open(path, "rb"))
        bot = rows[0]["bot"]
        G = len(rows)
        L = max(len(r["obs"]) for r in rows)
        S = np.zeros((G, L, 2, 9), dtype=np.float32)
        live = np.zeros((G, L), dtype=bool)
        for g, r in enumerate(rows):
            o = r["obs"]
            S[g, :len(o), 1] = o[:, list(OBS_TO_S)]                         # 봇 = 관측의 own
            S[g, :len(o), 0] = o[:, [15 + i for i in OBS_TO_S]]             # 상대 = opp
            live[g, :len(o)] = True
        St = torch.from_numpy(S).to(dev)
        b = SB.make(bot, G, dev)
        out = np.zeros((G, L, 2))
        tac = np.zeros((G, L), dtype=np.int64)
        mode = np.zeros((G, L), dtype=np.int64)
        pidx = np.zeros((G, L), dtype=np.int64)
        Sb = torch.zeros(G, 2, 9, device=dev)                               # 리그와 같은 모양 (컴파일 캐시)
        for t in range(L):
            k = torch.full((G,), t + 1, dtype=torch.int64, device=dev)
            Sb.copy_(St[:, t])
            out[:, t] = b.act(Sb[:, 1], Sb[:, 0], k).double().cpu().numpy()
            if bot != "bt":
                tac[:, t] = b.tactic.cpu().numpy()
                mode[:, t] = b.mode.cpu().numpy()
                pidx[:, t] = b.pidx.cpu().numpy()
        ref = np.zeros((G, L, 2))
        for g, r in enumerate(rows):
            ref[g, :len(r["act"])] = r["act"]
        # GPU 출력은 float32 (엔진 입력 dtype) -- CPU 값도 float32 로 맞춰 비교한다
        err = np.abs(out - ref.astype(np.float32).astype(np.float64))
        err[~live] = 0.0
        steps = int(live.sum())
        big = err.max(-1) > 1e-3
        first = [int(np.argmax(big[g])) if big[g].any() else -1 for g in range(G)]
        print(f"\n[replay] {Path(path).name}: {bot} vs {rows[0]['opp']}  판 {G}  스텝 {steps:,}")
        print(f"  행동 오차 최대 기수 {err[..., 0].max():.3g} 도 / 속도 {err[..., 1].max():.3g} kt   "
              f"평균 {err[..., 0][live].mean():.2e} / {err[..., 1][live].mean():.2e}")
        print(f"  1e-3 넘게 다른 스텝 {int(big.sum())} / {steps:,} ({big.sum() / max(1, steps):.2e})  "
              f"갈린 판 {sum(1 for f in first if f >= 0)} / {G}")
        if bot != "bt":
            mism_t = mism_m = 0
            same_cls = 0
            cls_cpu, cls_gpu = Counter(), Counter()
            dive_cpu = dive_gpu = 0
            for g, r in enumerate(rows):
                n = len(r["obs"])
                tg = [_TAC[int(x)] for x in tac[g, :n]]
                mg = [_MODE[int(x)] for x in mode[g, :n]]
                mism_t += sum(1 for x, y in zip(tg, r["tac"]) if x != y)
                mism_m += sum(1 for x, y in zip(mg, r["mode"]) if x != y)
                cg = int(pidx[g, n - 1]) if tg[-1] is not None else None
                # 수평 접근 판은 pidx 가 0 (원본도 P = DIVE) -- 부류 1 로 센다
                c_g = 1 if (n > 160 and _TAC[int(tac[g, 160])] == "level") else int(pidx[g, min(n - 1, 160)])
                c_c = r["cls"] if r["cls"] is not None else -1
                c_c = 1 if (n > 160 and r["tac"][160] == "level") else c_c
                cls_cpu[c_c] += 1
                cls_gpu[c_g] += 1
                same_cls += int(c_c == c_g)
                dive_cpu += int("DIVE" in r["mode"])
                dive_gpu += int("DIVE" in mg)
            print(f"  전술이 다른 스텝 {mism_t}  강하 단계가 다른 스텝 {mism_m}")
            print(f"  8 초 부류 같은 판 {same_cls} / {G}   CPU {dict(sorted(cls_cpu.items()))}  "
                  f"GPU {dict(sorted(cls_gpu.items()))}   강하를 쓴 판 CPU {dive_cpu} / GPU {dive_gpu}")
            last_c = Counter(r["tac"][-1] for r in rows)
            last_g = Counter(_TAC[int(tac[g, len(r['obs']) - 1])] for g, r in enumerate(rows))
            print(f"  마지막 전술 CPU {dict(last_c)}  GPU {dict(last_g)}")
            bad += int(same_cls != G)
        for g in [g for g in range(G) if first[g] >= 0][:a.show]:
            t = first[g]
            print(f"    판 {g} (시드 {rows[g]['seed']}{' 바꿈' if rows[g]['swapped'] else ''}) 스텝 {t + 1}: "
                  f"CPU {ref[g, t].round(4).tolist()}  GPU {out[g, t].round(4).tolist()}"
                  + (f"  전술 CPU {rows[g]['tac'][t]} GPU {_TAC[int(tac[g, t])]}  단계 CPU {rows[g]['mode'][t]} "
                     f"GPU {_MODE[int(mode[g, t])]}" if bot != "bt" else ""))
        bad += int(big.sum() > a.tol * steps)
    print(f"\n{'통과' if bad == 0 else f'{bad} 개 걸림'}")
    return int(bad != 0)


# =====================================================================================================================
# 닫힌 고리 -- GPU 엔진
# =====================================================================================================================

def _engine(n, device, seed):
    import combat as C
    from my_env_config import TRAIN_SPAWN as SP, TRAIN_T_MAX
    return C.BatchEngine(n, device=device, seed=seed, t_max=TRAIN_T_MAX, auto_reset=False,
                         spawn=SP.layout, swap_p=0.5, arena_x_m=SP.arena_x_m,
                         arena_speed_kt=SP.arena_speed_kt, arena_speed_frac=SP.arena_speed_frac,
                         heading_jitter_deg=SP.heading_jitter_deg, reset_mode="index")


class _ShareSide:
    """교수님 공유 정책을 좌석 1 에 (`share_rival.ShareActor` + `ShareObs` -- 리그 라이벌과 같은 길)."""

    def __init__(self, folder, eng):
        import torch
        import share_rival as SR
        sd = SR.load_sd(Path(folder))
        self.actor = SR.ShareActor(sd, eng.device)

        class _V:
            pass
        v = _V()
        v.eng = eng
        pq = getattr(getattr(eng.dyn, "rb", None), "pqr", None)
        v._v5_pqr = (pq.view(eng.n, 2, 3) if pq is not None and pq.dim() == 2
                     else torch.zeros(eng.n, 2, 3, device=eng.device))
        self.obs = SR.ShareObs(v, None, 0, eng.n, float(sd["t_norm"]))

    def deltas(self, S):
        import torch
        import combat as C
        a = self.actor.act_rows(self.obs(S))
        if self.actor.continuous:
            return self.actor.last_d[:, :2]
        dpsi, dv = C.decode_action(a)
        return torch.stack((dpsi, dv), -1).to(S.dtype)


def cmd_closed(a) -> int:
    import torch
    import combat as C
    import script_bots as SB
    dev = a.device
    eng = _engine(a.n, dev, a.seed)
    S = eng.reset(seed=a.seed)
    bot = SB.make(a.bot, a.n, dev)
    opp = None
    if a.opp in SB.NAMES:
        opp = SB.make(a.opp, a.n, dev)
    elif a.opp.startswith("share:"):
        opp = _ShareSide(a.opp[6:], eng)
    elif a.opp != "ace":
        raise SystemExit(f"상대 {a.opp!r} -- ace · bt · bt2 · share:<폴더>")
    outcome = torch.zeros(a.n, dtype=torch.int64, device=dev)
    live = torch.ones(a.n, dtype=torch.bool, device=dev)
    cls = torch.full((a.n,), -1, dtype=torch.int64, device=dev)
    used_dive = torch.zeros(a.n, dtype=torch.bool, device=dev)
    t0 = time.perf_counter()
    for t in range(eng._timeout_steps + 2):
        k = torch.full((a.n,), t + 1, dtype=torch.int64, device=dev)
        d0 = bot.act(S[:, 0], S[:, 1], k)
        if opp is None:
            d1 = C.ace_deltas(S)[:, 1, :2]
        elif isinstance(opp, _ShareSide):
            d1 = opp.deltas(S)
        else:
            d1 = opp.act(S[:, 1], S[:, 0], k)
        d = torch.zeros(a.n, 2, 3, device=dev, dtype=S.dtype)
        d[:, 0, :2] = d0.to(S.dtype)
        d[:, 1, :2] = d1.to(S.dtype)
        if a.bot == "bt2":
            if t == 160:
                cls = torch.where(bot.tactic == SB.T_LEVEL, 1, bot.pidx)
            used_dive |= live & (bot.mode == SB.M_DIVE)
        S, info = eng.step(S, d)
        just = live & info["done"]
        outcome = torch.where(just, info["outcome"], outcome)
        live = live & ~info["done"]
        if t % 64 == 63 and not bool(live.any()):
            break
    torch.cuda.synchronize() if dev == "cuda" else None
    dt = time.perf_counter() - t0
    n = a.n
    oc = outcome.cpu()
    # 좌석 0 = 봇 기준: KILL 1 = 봇 승, DIED 2 = 봇 패
    w, l, m, to = ((oc == c).sum().item() / n for c in (C.KILL, C.DIED, C.MUTUAL, C.TIMEOUT))
    print(f"[closed] GPU {a.bot} vs {a.opp}: {n} 판 {dt:.0f} s  봇 승 {w:5.1%}  패 {l:5.1%}  동시 {m:5.1%}  "
          f"시간초과 {to:5.1%}  (안 끝남 {int(live.sum())})")
    if a.bot == "bt2":
        cc = Counter(cls.cpu().tolist())
        print(f"  8 초 부류 {dict(sorted((k, v / n) for k, v in cc.items()))}  강하를 쓴 판 {used_dive.float().mean().item():.1%}"
              f"  마지막 전술 {dict(Counter(_TAC[int(x)] for x in bot.tactic.tolist()))}")
    return 0


# =====================================================================================================================
# 실제 배선 -- GpuVec + League
# =====================================================================================================================

def cmd_league(a) -> int:
    import tempfile
    import torch
    import league as LG
    import my_network as N
    from gpu.vec import GpuVec
    from my_env_config import TRAIN_T_MAX
    dev = "cuda"
    model = N.load(a.model, dev)
    ver = int(N.version_of(model))
    pol = model.policy
    pol.set_training_mode(False)
    tmp = Path(tempfile.mkdtemp(prefix="sbv_", dir=a.tmp))
    # 좌석 4 = 봇 3 + 자가대전 1 (PFSP 몫은 늘 1 은 남는다).  ace 없음, 사다리 · 착취자 없음
    lg = LG.League(tmp, n_envs=a.n, device=dev, seats=4, snap_every=10 ** 9, share=dict(fixed=0),
                   perm_every=0, script_seats={a.bot: 3}, t_max=TRAIN_T_MAX)
    vec = GpuVec(a.n, device=dev, opponent="self", t_max=TRAIN_T_MAX, seed=a.seed, graph="off",
                 log_envs=0, replay_env=None, league=lg, obs_version=ver)
    lg.snapshot(model)
    lg.ensure_scripts()
    lg.seat_plan()
    lg.bind_actors()
    mid, lo, hi = lg._script_env[0]
    print(f"[league] {a.bot} 좌석 {lg._script_seats} -> 환경 {lo}~{hi}  모델 {Path(a.model).name} (관측 v{ver})")
    obs = vec.reset(seed=a.seed)
    first = torch.zeros(a.n, dtype=torch.int64, device=dev)
    seen = torch.zeros(a.n, dtype=torch.bool, device=dev)
    t0 = time.perf_counter()
    steps = int(math.ceil(TRAIN_T_MAX * 20)) + 2
    with torch.no_grad():
        for t in range(steps):
            act = pol(obs, deterministic=True)[0]
            obs, rew, done, aux = vec.step(act)
            if t == 160 and a.bot == "bt2":
                import script_bots as SB
                b = lg.script_bots[(mid, 0)][2]
                cls8 = torch.where(b.tactic == SB.T_LEVEL, 1, b.pidx).cpu().tolist()
            oc = aux["outcome"]
            new = done & ~seen
            first = torch.where(new, oc, first)
            seen |= done
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    import combat as C
    f = first[lo:hi].cpu()
    n = hi - lo
    # 좌석 0 = 모델 기준 -> 봇 기준으로 뒤집는다
    w, l, m, to = ((f == c).sum().item() / n for c in (C.DIED, C.KILL, C.MUTUAL, C.TIMEOUT))
    print(f"  {n} 판 (첫 판만) {dt:.0f} s   봇 승 {w:5.1%}  패 {l:5.1%}  동시 {m:5.1%}  시간초과 {to:5.1%}"
          f"   (안 끝남 {int((~seen[lo:hi]).sum())})")
    if a.bot == "bt2":
        print(f"  8 초 부류 {dict(sorted((k, round(v / n, 4)) for k, v in Counter(cls8).items()))}")
    return 0


# =====================================================================================================================
# 그래프 · 비용
# =====================================================================================================================

def _rand_S(n, device, seed=0):
    import torch
    g = torch.Generator(device=device).manual_seed(seed)
    S = torch.zeros(n, 2, 9, device=device)
    S[:, 0, 0] = -5000 + torch.rand(n, generator=g, device=device) * 200
    S[:, 1, 0] = 5000 + torch.rand(n, generator=g, device=device) * 200
    S[:, :, 2] = 6096.0
    S[:, 0, 5], S[:, 1, 5] = 0.0, math.pi
    S[:, 0, 7], S[:, 1, 7] = 230.0, -230.0
    return S


def cmd_graph(a) -> int:
    """같은 엔진 궤적에서 eager 봇과 그래프 재생 봇을 나란히 -- 행동이 비트로 같은가."""
    import torch
    import combat as C
    import script_bots as SB
    dev = "cuda"
    bad = 0
    for name in SB.NAMES:
        eng = _engine(a.n, dev, a.seed)
        S = eng.reset(seed=a.seed)
        be, bg = SB.make(name, a.n, dev), SB.make(name, a.n, dev)
        Sbuf = torch.zeros_like(S)
        kbuf = torch.zeros(a.n, dtype=torch.int64, device=dev)
        Sbuf.copy_(S)
        kbuf.fill_(1)
        out_e = be.act(Sbuf[:, 0], Sbuf[:, 1], kbuf).clone()
        bg.act(Sbuf[:, 0], Sbuf[:, 1], kbuf)           # 데우기 (같은 상태 전이) -- 아래에서 상태를 맞춘다
        bg.reset()
        bg.act(Sbuf[:, 0], Sbuf[:, 1], kbuf)
        torch.cuda.synchronize()
        gr = torch.cuda.CUDAGraph()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            # 녹화는 실행하지 않는다 -- 상태가 한 번 더 바뀌지 않는다
            with torch.cuda.graph(gr):
                out_g = bg.act(Sbuf[:, 0], Sbuf[:, 1], kbuf)
        torch.cuda.current_stream().wait_stream(s)
        worst = 0.0
        diff_steps = 0
        for t in range(1, eng._timeout_steps):
            d = torch.zeros(a.n, 2, 3, device=dev)
            d[:, 0, :2] = out_e
            d[:, 1, :2] = C.ace_deltas(S)[:, 1, :2]
            S, info = eng.step(S, d)
            Sbuf.copy_(S)
            kbuf.fill_(t + 1)
            out_e = be.act(Sbuf[:, 0], Sbuf[:, 1], kbuf).clone()
            gr.replay()
            e = float((out_e - out_g).abs().max())
            worst = max(worst, e)
            diff_steps += int(e > 0)
        print(f"[graph] {name}: 배치 {a.n}  {eng._timeout_steps - 1} 스텝  eager 대 그래프 재생 최대 차 {worst:g}  "
              f"다른 스텝 {diff_steps}")
        bad += int(worst > 0)
    return bad


def cmd_bench(a) -> int:
    import torch
    import script_bots as SB
    dev = "cuda"
    print(f"[bench] 봇 한 스텝 [ms] (eager / CUDA 그래프 재생)")
    for n in a.sizes:
        S = _rand_S(n, dev)
        row = [f"  배치 {n:>6,}"]
        for name in SB.NAMES:
            b = SB.make(name, n, dev)
            k = torch.full((n,), 170, dtype=torch.int64, device=dev)
            for _ in range(5):
                b.act(S[:, 0], S[:, 1], k)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(a.reps):
                b.act(S[:, 0], S[:, 1], k)
            torch.cuda.synchronize()
            te = (time.perf_counter() - t0) / a.reps * 1e3
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            gr = torch.cuda.CUDAGraph()
            with torch.cuda.stream(s):
                with torch.cuda.graph(gr):
                    b.act(S[:, 0], S[:, 1], k)
            torch.cuda.current_stream().wait_stream(s)
            for _ in range(5):
                gr.replay()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(a.reps):
                gr.replay()
            torch.cuda.synchronize()
            tg = (time.perf_counter() - t0) / a.reps * 1e3
            row.append(f"{name} {te:6.2f} / {tg:5.3f}")
            del gr
        print("   ".join(row))
    print(f"  최대 메모리 {torch.cuda.max_memory_allocated() / 2 ** 20:.0f} MB")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("record")
    r.add_argument("--bot", default="bt2", choices=("bt", "bt2", "bt3", "bt4"))
    r.add_argument("--opp", required=True)
    r.add_argument("--games", type=int, default=20)
    r.add_argument("--seed0", type=int, default=90_000)
    r.add_argument("--procs", type=int, default=6)
    r.add_argument("--out", required=True)
    p = sp.add_parser("replay")
    p.add_argument("files", nargs="+")
    p.add_argument("--device", default="cuda")
    p.add_argument("--show", type=int, default=3)
    p.add_argument("--tol", type=float, default=1e-3, help="1e-3 넘게 다른 스텝 비율 허용치")
    c = sp.add_parser("closed")
    c.add_argument("--bot", default="bt2", choices=("bt", "bt2", "bt3", "bt4"))
    c.add_argument("--opp", default="ace")
    c.add_argument("--n", type=int, default=2048)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--device", default="cuda")
    lgp = sp.add_parser("league")
    lgp.add_argument("--bot", default="bt2", choices=("bt", "bt2", "bt3", "bt4"))
    lgp.add_argument("--model", required=True)
    lgp.add_argument("--n", type=int, default=1024)
    lgp.add_argument("--seed", type=int, default=0)
    lgp.add_argument("--tmp", default=None)
    g = sp.add_parser("graph")
    g.add_argument("--n", type=int, default=512)
    g.add_argument("--seed", type=int, default=3)
    b = sp.add_parser("bench")
    b.add_argument("--sizes", type=int, nargs="+", default=[1364, 4092, 8184, 16368])
    b.add_argument("--reps", type=int, default=50)
    a = ap.parse_args(argv)
    return dict(record=cmd_record, replay=cmd_replay, closed=cmd_closed, league=cmd_league,
                graph=cmd_graph, bench=cmd_bench)[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
