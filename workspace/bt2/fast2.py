"""v2 개발용 실행기: 봇 대 검증 상대 아무나.  모델(zip)은 모델 빨강 · 봇 파랑 (my_h2h 와 같은 자리),
스크립트 봇 · 교수님 팀은 봇 빨강(연속 환경) · 상대 파랑 (match.py 와 같은 자리).  결과는 전부 봇 기준."""
import glob
import math
import multiprocessing as mp
import os
import sys

sys.path.insert(0, r"C:\aircombat-rl-private\student")
sys.path.insert(0, r"C:\aircombat-rl-private")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
T = "C:/aircombat-rl-private/templates/project_wvr/players"
OPP = {"ace": "ace", "연습1": f"team:{T}/policy_01_share", "연습2": f"team:{T}/policy_02_share"}
for z in sorted(glob.glob("C:/aircombat-ab/comp/results/round3.zips/*.zip")) + sorted(glob.glob("C:/aircombat-ab/hunt/val_past/*.zip")):
    OPP[os.path.basename(z)[:-4]] = z.replace("\\", "/")
for _e in os.environ.get("FAST2_EXTRA", "").split(";"):
    if "=" in _e:
        OPP[_e.split("=")[0]] = _e.split("=", 1)[1]
NAMES = list(OPP)
_CACHE = {}          # 작업 프로세스마다 상대 하나만 들고 있는다 (메모리)
COLS = "t ox oy oh opsi ov ophi oth bx by bh bpsi bv bphi bth ho hb wo wb ocmd odv bcmd".split()


def _load(name):
    if name in _CACHE:
        return _CACHE[name]
    _CACHE.clear()
    import my_h2h
    import my_network
    spec = OPP[name]
    if spec.startswith("team:"):
        t = my_h2h._team(spec[5:])
        obj = ("team", t[1], t[2])
    elif spec.endswith(".zip"):
        pol = my_network.load(spec, "cpu").policy
        pol.set_training_mode(False)
        obj = ("zip", pol)
    else:
        obj = ("bot", spec)
    _CACHE[name] = obj
    return obj


def play(job):
    seed, opp, swapped, bot, params, t_stop, trace = job
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(seed * 2 + int(not swapped))
    import my_h2h
    import my_network
    import my_selfplay
    import my_weird_bots  # noqa: F401
    from aircombat_gym.wvr.baselines import BY_NAME
    from my_env_config import TRAIN_SPAWN, TRAIN_T_MAX, Task

    import bots2
    bots2.PARAMS.clear()
    bots2.PARAMS.update(params or {})
    o = _load(opp)
    bot_red = o[0] != "zip"            # 봇 · 팀 상대면 우리 봇이 빨강(연속), 모델 상대면 모델이 빨강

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
            if not bot_red:
                b = BY_NAME[bot]()
                b.name = bot
                return b
            if o[0] == "bot":
                b = BY_NAME[o[1]]()
                b.name = o[1]
                return b
            return my_h2h._TeamPilot(o[1], o[2])

    cont = bot_red or my_network.is_continuous(o[1]) or (hasattr(my_network, "is_quant") and my_network.is_quant(o[1]))
    env = Match(action_mode="continuous" if cont else "discrete", seed=seed, spawn=TRAIN_SPAWN, selfplay=True, t_max=TRAIN_T_MAX)
    if bot_red:
        red = BY_NAME[bot]()
        red.name = bot
    else:
        red = my_selfplay.Driver(my_selfplay._Slot("red", o[1]), env, deterministic=True)
    obs, info = env.reset(seed=seed)
    red.reset()
    c = env._combat
    B, O = ("red", "blue") if bot_red else ("blue", "red")
    rows = []
    bmin = omin = 1e9
    rmin, t_pass, lead_pass, passes = 1e9, None, None, 0
    r_prev, closing = None, False
    out = None
    while True:
        if bot_red:
            a = env.encode_action(red.act(env._last["red"], obs))
        else:
            red.act(None, obs)
            a = red.last[0]
        pre_o, pre_ov, pre_b = c.ac[O].state.psi, c.ac[O].state.v_kt, c.ac[B].state.psi
        obs, _, term, trunc, info = env.step(a)
        sb, so = c.ac[B].state, c.ac[O].state
        bmin = min(bmin, sb.h_ft)
        omin = min(omin, so.h_ft)
        r = math.hypot(sb.x - so.x, sb.y - so.y)
        if r_prev is not None and r < 3000.0:
            if r < r_prev:
                closing = True
            elif closing and r > r_prev:               # 교차 (거리 극소)
                closing = False
                passes += 1
                if t_pass is None:
                    t_pass = c.t
        if t_pass is not None and lead_pass is None and c.t >= t_pass + 2.0:
            lead_pass = c.health[B] - c.health[O]
        r_prev = r
        rmin = min(rmin, r)
        if trace:
            rows.append((c.t, so.x, so.y, so.h_ft, so.psi, so.v_kt, so.phi, so.theta, sb.x, sb.y, sb.h_ft, sb.psi, sb.v_kt, sb.phi, sb.theta,
                         c.health[O], c.health[B], float(c._eng[O].in_wez), float(c._eng[B].in_wez),
                         math.degrees(math.atan2(math.sin(c.ac[O].psi_cmd - pre_o), math.cos(c.ac[O].psi_cmd - pre_o))), c.ac[O].v_cmd_kt - pre_ov,
                         math.degrees(math.atan2(math.sin(c.ac[B].psi_cmd - pre_b), math.cos(c.ac[B].psi_cmd - pre_b)))))
        if term or trunc:
            out = info["outcome"]
            if not bot_red:
                out = {"kill": "died", "died": "kill"}.get(out, out)
            break
        if c.t >= t_stop:
            break
    res = dict(opp=opp, seed=seed, swapped=swapped, hb=c.health[B], ho=c.health[O], t=c.t,
               out={"kill": "win", "died": "loss", None: None}.get(out, "draw"),
               bmin=bmin, omin=omin, rmin=rmin, t_pass=t_pass, lead_pass=lead_pass, passes=passes,
               wb=c.wez_time[B], wo=c.wez_time[O])
    if trace:
        import numpy as np
        res["tr"] = np.asarray(rows, dtype=np.float32)
    ours = red if bot_red else env._foe
    res["ev"] = list(getattr(getattr(ours, "bt", None), "ev", []))
    return res


_POOL = [None]


def pool(procs=int(min(24, int(os.environ.get("FAST2_PROCS", 6))))):
    if _POOL[0] is None:
        _POOL[0] = mp.get_context("spawn").Pool(procs)
    return _POOL[0]


def evaluate(bot, params, opps=None, games=10, seed0=60000, t_stop=999.0, procs=int(min(24, int(os.environ.get("FAST2_PROCS", 6)))), trace=False):
    """상대별로 차례로 (작업자가 상대 하나만 들고 있게).  {상대: [판 dict]}"""
    res = {}
    for o in (opps or NAMES):
        jobs = [(seed0 + i, o, sw, bot, params, t_stop, trace) for i in range(games) for sw in (False, True)]
        for attempt in range(40):                      # 다른 작업이 메모리를 다 쓰면 작업자가 죽는다 -- 풀을 새로 만들어 다시
            try:
                res[o] = pool(procs).map(play, jobs, chunksize=1)
                break
            except (MemoryError, OSError, SystemError, RuntimeError) as e:
                import time
                print(f"  [다시 시도 {attempt + 1}: {type(e).__name__}]", flush=True)
                try:
                    _POOL[0].terminate()
                except Exception:
                    pass
                _POOL[0] = None
                time.sleep(45)
        else:
            raise RuntimeError("작업자 풀이 계속 죽는다")
    return res


def wld(rows):
    n = len(rows)
    w = sum(r["out"] == "win" or (r["out"] is None and r["hb"] - r["ho"] > 0.01) for r in rows)
    l = sum(r["out"] == "loss" or (r["out"] is None and r["hb"] - r["ho"] < -0.01) for r in rows)
    return w / n, l / n, (n - w - l) / n
