"""선회율만 보상하는 실험 (일회성).  **본학습과 완전히 분리된 경로다.**

`my_reward.yaml` / `gpu/vec.py` / `gpu/train_gpu.py` / `gpu/league.py` 를 한 글자도
건드리지 않는다.  엔진(`gpu/combat.py`)과 관측(`gpu/obs.py`)만 읽어 쓴다.

세 가지 모드
    sweep   결정적 최대선회 스윕.  (V0, h0) 격자 x {감속, 유지, 가속}
    train   보상 하나짜리 PPO
    eval    체크포인트(또는 무작위 정책)를 굴려 속도/고도별로 집계

보상
    속도벡터(비행경로)가 도는 3 차원 각속도.  r = angle(v_t, v_{t-1}) [deg] / 300
    기수각 psi 가 아니다 -- 고뱅크에서 코만 흔들어도 psi 는 크게 움직이지만
    속도벡터는 관성 때문에 안 돈다.  3 차원으로 재는 이유는 수평 성분만 쓰면
    급강하에서 atan2(vx,vy) 가 특이해져 공짜 보상이 나기 때문이다.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import torch
import torch.nn as nn

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import combat as C          # noqa: E402
import obs as GO            # noqa: E402

FRAME_STACK = 4
DEG = 180.0 / math.pi
REW_SCALE = 1.0 / 300.0     # 아래 머리말 참고


# =============================================================================
# 넓은 스폰 -- 포락선 전체
# =============================================================================

class WideSpawn(C.BatchEngine):
    """**속도만** 포락선 전체로 흩는 엔진.  고도는 20,000 ft 고정이다.

    고도를 흩지 않는 이유: 수직축이 닫혀 있어(`ACTION_N = 9`) 정책이 고도를
    못 바꾸고 오토파일럿이 스폰 고도를 붙든다.  본학습 실측도 90 % 구간이
    83 ft 폭이다 -- 이 환경에서 고도는 변수가 아니라 상수 20,000 ft 다.
    원래 `_spawn` 은 속도가 U(300,600)/325 라 650 kt 를 영영 못 본다.
    자세는 트림(수평)에서 시작한다 -- `FullDynamics.reset` 이 스폰 속도로
    트림을 다시 잡으므로 여기서 phi/theta 를 흩으면 상태가 어긋난다.
    """

    def _spawn(self, k: int) -> torch.Tensor:
        S = torch.zeros((k, 2, C.S_DIM), device=self.device, dtype=self.dtype)
        v0 = self._u((k,), C.V_MIN_KT, C.V_MAX_KT) * C.KT_TO_MS
        v1 = self._u((k,), C.V_MIN_KT, C.V_MAX_KT) * C.KT_TO_MS
        h = torch.full((k,), self.alt_ft * C.FT, device=self.device,
                       dtype=self.dtype)
        psi0 = self._u((k,), -math.pi, math.pi)
        psi1 = self._u((k,), -math.pi, math.pi)
        x0 = self._u((k,), -3000.0, 3000.0)
        y0 = self._u((k,), -3000.0, 3000.0)
        S[:, 0, C.IX], S[:, 0, C.IY] = x0, y0
        S[:, 1, C.IX] = x0 + self.separation_m
        S[:, 1, C.IY] = y0
        S[:, 0, C.IH], S[:, 1, C.IH] = h, h
        S[:, 0, C.IPSI], S[:, 1, C.IPSI] = C.wrap_pi(psi0), C.wrap_pi(psi1)
        S[:, 0, C.IVX] = torch.sin(psi0) * v0
        S[:, 0, C.IVY] = torch.cos(psi0) * v0
        S[:, 1, C.IVX] = torch.sin(psi1) * v1
        S[:, 1, C.IVY] = torch.cos(psi1) * v1
        return S


class GridSpawn(C.BatchEngine):
    """스윕용.  판마다 정해진 (V0, h0) 로 고정."""

    def set_grid(self, v_kt: torch.Tensor, h_ft: torch.Tensor) -> None:
        self._gv = v_kt.to(self.device, self.dtype)
        self._gh = h_ft.to(self.device, self.dtype)

    def _spawn(self, k: int) -> torch.Tensor:
        S = torch.zeros((k, 2, C.S_DIM), device=self.device, dtype=self.dtype)
        v = self._gv[:k] * C.KT_TO_MS
        S[:, 0, C.IH] = self._gh[:k] * C.FT
        S[:, 1, C.IH] = self._gh[:k] * C.FT
        # 🔴 상대는 **학습 때와 같은 거리**에 둔다.  피해는 꺼 두었으므로 물리적
        # 영향은 없지만 49 채널 관측이 상대 기준 상대량이라, 40 km 밖에 두면
        # 정책이 학습 중 본 적 없는 관측을 받는다 (range·LOS 가 분포 밖).
        S[:, 1, C.IX] = self.separation_m
        S[:, 0, C.IVY] = v                  # 북향
        S[:, 1, C.IVY] = self.foe_speed_kt * C.KT_TO_MS
        return S


# =============================================================================
# 보상 -- 속도벡터 회전각
# =============================================================================

def vv_turn_deg(v_now: torch.Tensor, v_prev: torch.Tensor) -> torch.Tensor:
    """두 속도벡터 사이의 각 [deg].  atan2 꼴이라 0 근처에서도 정확하다."""
    a = torch.nn.functional.normalize(v_prev, dim=-1, eps=1e-6)
    b = torch.nn.functional.normalize(v_now, dim=-1, eps=1e-6)
    cross = torch.linalg.cross(a, b, dim=-1).norm(dim=-1)
    dot = (a * b).sum(-1)
    return torch.atan2(cross, dot) * DEG


# =============================================================================
# 환경 -- 피해를 끄고 시간초과로만 끝난다
# =============================================================================

class TurnEnv:
    def __init__(self, n: int, t_max: float = 60.0, seed: int = 0,
                 device: str = "cuda", wide: bool = True, graph: bool = True,
                 grid=None, foe_action: int = 4):
        self.n, self.device = int(n), torch.device(device)
        cls = GridSpawn if grid is not None else (WideSpawn if wide
                                                  else C.BatchEngine)
        self.eng = cls(self.n, device=device, seed=seed, t_max=t_max,
                       flat_damage=0.0,          # <-- 피해 완전 차단
                       auto_reset=True)
        if grid is not None:
            self.eng.set_grid(*grid)
        self.obs = GO.BatchState(self.n, dt=C.DT, t_max=t_max, device=device)
        self.dim, self.obs_dim = GO.DIM, GO.DIM * FRAME_STACK
        self.stack = torch.zeros(self.n, self.obs_dim, device=self.device)
        self.prev_v = torch.zeros(self.n, 3, device=self.device)
        self.foe = torch.full((self.n,), int(foe_action), device=self.device,
                              dtype=torch.int64)
        self.acts = torch.zeros(self.n, 2, device=self.device, dtype=torch.int64)
        self.graph = bool(graph) and self.device.type == "cuda"
        if self.graph:
            self.eng.enable_graph(mode="raw")

    def _push(self, o):
        self.stack[:, self.dim:] = self.stack[:, :-self.dim].clone()
        self.stack[:, :self.dim] = o

    def reset(self):
        S = self.eng.reset()
        self.obs.reset()
        self.stack.zero_()
        self.prev_v.copy_(S[:, 0, 6:9])
        self._push(self.obs(S))
        return self.stack

    @torch.no_grad()
    def step(self, a: torch.Tensor):
        self.obs.note_action(a)
        self.acts[:, 0], self.acts[:, 1] = a, self.foe
        if self.graph:
            S, info = self.eng.step_graph(self.acts)
        else:
            S, info = self.eng.step(None, self.acts)
        Sf = info["S_final"]
        done = info["done"]
        v = Sf[:, 0, 6:9]
        rew = vv_turn_deg(v, self.prev_v)                 # [deg/step]
        self.prev_v.copy_(torch.where(done[:, None], S[:, 0, 6:9], v))
        self._push(self.obs(S))
        return self.stack, rew, done, Sf

    def diag(self, Sf):
        """(속도 kt, 고도 ft, |뱅크| deg, 스로틀, 상승률 ft/s)"""
        v = Sf[:, 0, 6:9]
        sp = v.norm(dim=-1) / C.KT_TO_MS
        h = Sf[:, 0, C.IH] / C.FT
        phi = Sf[:, 0, C.IPHI].abs() * DEG
        thr = self.eng.dyn.ap_cmd[0::2, 3]
        climb = v[:, 2] / C.FT
        return sp, h, phi, thr, climb

    def diag2(self, Sf):
        """검증용 여벌.  (수평 코스 deg/step **부호 있음**, n, 받음각 deg, x, y)"""
        v = Sf[:, 0, 6:9]
        chi = torch.atan2(v[:, 0], v[:, 1])
        d = C.wrap_pi(chi - self._prev_chi) * DEG
        self._prev_chi = chi.clone()
        dyn = self.eng.dyn
        n = dyn.n_pilot[0::2, 2].abs()          # body z 비력 [g], 수평비행 1
        u, vv, w = dyn.rb.uvw[0::2].unbind(-1)
        alpha = torch.atan2(w, u) * DEG
        return d, n, alpha, Sf[:, 0, C.IX], Sf[:, 0, C.IY]

    def diag2_init(self, S):
        v = S[:, 0, 6:9]
        self._prev_chi = torch.atan2(v[:, 0], v[:, 1]).clone()


# =============================================================================
# 정책
# =============================================================================

def mlp(i, o):
    return nn.Sequential(nn.Linear(i, 256), nn.Tanh(), nn.Linear(256, 256),
                         nn.Tanh(), nn.Linear(256, o))


class Net(nn.Module):
    def __init__(self, obs_dim, n_act):
        super().__init__()
        self.pi, self.vf = mlp(obs_dim, n_act), mlp(obs_dim, 1)

    def forward(self, x):
        return self.pi(x), self.vf(x).squeeze(-1)


# =============================================================================
# 스윕
# =============================================================================

@torch.no_grad()
def sweep(args):
    dev = args.device
    vs = list(range(300, 651, 10))
    hs = [int(x) for x in args.alts.split(",")]
    acts = {"decel": 0, "hold": 1, "accel": 2}     # 기수 -30 x 속도 델타
    grid_v, grid_h, grid_a, tag = [], [], [], []
    for name, ai in acts.items():
        for h in hs:
            for v in vs:
                grid_v.append(float(v)); grid_h.append(float(h))
                grid_a.append(ai); tag.append((name, h, v))
    n = len(grid_v)
    env = TurnEnv(n, t_max=1e4, seed=1, device=dev, graph=not args.no_graph,
                  grid=(torch.tensor(grid_v), torch.tensor(grid_h)))
    a = torch.tensor(grid_a, device=dev, dtype=torch.int64)
    env.reset()
    steps = int(args.sweep_s * C.DECISION_HZ)
    rec = []
    for t in range(steps):
        _, rew, _, Sf = env.step(a)
        sp, h, phi, thr, climb = env.diag(Sf)
        rec.append(torch.stack((rew, sp, h, phi, thr, climb), -1))
    R = torch.stack(rec)                       # (T, n, 6)
    out = {"tags": tag, "steps": steps,
           "series": R.to(torch.float16).cpu().numpy().tolist()
           if args.dump_series else None}
    # 정상상태 = 마지막 20 초
    tail = R[-int(20 * C.DECISION_HZ):]
    m = tail.mean(0)
    res = []
    for i, (name, h, v) in enumerate(tag):
        res.append(dict(mode=name, h0=h, v0=v,
                        omega=float(m[i, 0]) * C.DECISION_HZ,
                        v_kt=float(m[i, 1]), h_ft=float(m[i, 2]),
                        bank=float(m[i, 3]), thr=float(m[i, 4]),
                        climb=float(m[i, 5])))
    out["steady"] = res
    # 전 구간 (속도, 선회율) 산점 -- 감속/가속 판이 포락선을 쓸고 지나간다
    out["trace"] = {}
    for name in acts:
        idx = [i for i, t_ in enumerate(tag) if t_[0] == name]
        out["trace"][name] = None
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f)
    # 스윕 전체 시계열에서 (고도, 속도) 격자로 선회율 집계
    binned = _bin(R[:, :, 0] * C.DECISION_HZ, R[:, :, 1], R[:, :, 2],
                  R[:, :, 3], R[:, :, 5])
    with open(args.out.replace(".json", "_bins.json"), "w",
              encoding="utf-8") as f:
        json.dump(binned, f)
    print(json.dumps(res[:0]))
    return 0


def _bin(om, v, h, phi, climb, vstep=25.0, hstep=5000.0, vmin=280.0,
         hmin=2500.0, drop_head=100):
    """(속도, 고도) 칸마다 선회율 평균·최대·개수.  앞 `drop_head` 스텝은 버린다
    (롤인 과도)."""
    om, v, h = om[drop_head:], v[drop_head:], h[drop_head:]
    phi, climb = phi[drop_head:], climb[drop_head:]
    # 🔴 NaN/inf 는 **칸을 고르기 전에** 없앤다.  `clamp` 는 NaN 을 통과시키고
    # float->int64 캐스트가 그것을 INT64_MIN 으로 만들어 **조용히 엉뚱한 칸**에
    # 표본을 넣는다 (gpu/autopilot.py 가 오늘 같은 무늬로 물렸다).  순서가 중요:
    # (1) float 단계에서 clamp -- +-inf 를 여기서 표 끝으로 보낸다
    # (2) 캐스트 **직전에** nan_to_num -- NaN 만 남으므로 0 번 칸으로 접는다
    bad = ~(torch.isfinite(om) & torch.isfinite(v) & torch.isfinite(h)
            & torch.isfinite(phi) & torch.isfinite(climb))
    n_bad = int(bad.sum())
    fv = ((v - vmin) / vstep).clamp(0.0, 15.0)
    fh = ((h - hmin) / hstep).clamp(0.0, 6.0)
    vi = fv.floor().nan_to_num(nan=0.0).long().clamp(0, 15)
    hi = fh.floor().nan_to_num(nan=0.0).long().clamp(0, 6)
    key = hi * 16 + vi
    # 값 자체에 NaN 이 있으면 index_add_ 로 칸 전체가 NaN 이 된다.  섞인 표본은
    # 세기만 하고 **집계에서 뺀다** (0 을 더하고 count 에도 안 넣는다).
    good = (~bad).to(om.dtype)
    om, phi, climb = om * good, phi * good, climb * good
    v, h = v * good, h * good
    om = om.nan_to_num(0.0)
    phi, climb = phi.nan_to_num(0.0), climb.nan_to_num(0.0)
    v, h = v.nan_to_num(0.0), h.nan_to_num(0.0)
    K = 7 * 16
    flat = key.reshape(-1)
    out = {}
    # 개수도 **성한 표본만** 센다 -- 안 그러면 평균의 분모가 부풀어 값이 낮아진다
    cnt = torch.zeros(K, device=om.device).index_add_(0, flat,
                                                      good.reshape(-1))
    for nm, arr in (("omega", om), ("bank", phi), ("climb", climb),
                    ("v", v), ("h", h)):
        s = torch.zeros(K, device=om.device).index_add_(0, flat,
                                                        arr.reshape(-1))
        out[nm] = (s / cnt.clamp_min(1)).cpu().tolist()
    mx = torch.full((K,), -1e9, device=om.device)
    mx = mx.index_reduce_(0, flat, om.reshape(-1), "amax", include_self=True)
    out["omega_max"] = mx.cpu().tolist()
    out["count"] = cnt.cpu().tolist()
    out["n_nonfinite"] = n_bad
    out["vmin"], out["vstep"], out["hmin"], out["hstep"] = vmin, vstep, hmin, hstep
    return out


# =============================================================================
# PPO
# =============================================================================

def train(args):
    dev = args.device
    torch.manual_seed(args.seed)
    env = TurnEnv(args.envs, t_max=args.t_max, seed=args.seed, device=dev,
                  wide=True, graph=not args.no_graph)
    net = Net(env.obs_dim, C.ACTION_N).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    T, N = args.n_steps, args.envs
    ob = torch.zeros(T, N, env.obs_dim, device=dev)
    ac = torch.zeros(T, N, device=dev, dtype=torch.int64)
    lp = torch.zeros(T, N, device=dev)
    rw = torch.zeros(T, N, device=dev)
    dn = torch.zeros(T, N, device=dev)
    vl = torch.zeros(T, N, device=dev)
    o = env.reset()
    ent_coef = args.ent_coef
    log = []
    t0 = time.time()
    for it in range(args.iters):
        # --- 엔트로피 목표 일정: 균등 근처에서 시작해 내려온다 ---------------
        frac = min(1.0, it / max(1, int(args.iters * args.ent_decay_frac)))
        h_tgt = args.ent_hi + (args.ent_lo - args.ent_hi) * frac
        acc = {k: 0.0 for k in ("om", "v", "h", "phi", "thr", "climb", "cnt")}
        ahist = torch.zeros(C.ACTION_N, device=dev)
        with torch.no_grad():
            for t in range(T):
                ob[t] = o
                logit, val = net(o)
                d = torch.distributions.Categorical(logits=logit)
                a = d.sample()
                ac[t], lp[t], vl[t] = a, d.log_prob(a), val
                o, r, done, Sf = env.step(a)
                rw[t], dn[t] = r * REW_SCALE, done.float()
                sp, hh, ph, th, cl = env.diag(Sf)
                acc["om"] += float(r.mean()) * C.DECISION_HZ
                acc["v"] += float(sp.mean()); acc["h"] += float(hh.mean())
                acc["phi"] += float(ph.mean()); acc["thr"] += float(th.mean())
                acc["climb"] += float(cl.mean()); acc["cnt"] += 1
                ahist += torch.bincount(a, minlength=C.ACTION_N).float()
            _, last_v = net(o)
            adv = torch.zeros_like(rw)
            g = torch.zeros(N, device=dev)
            for t in reversed(range(T)):
                nv = last_v if t == T - 1 else vl[t + 1]
                nt = 1.0 - dn[t]
                delta = rw[t] + args.gamma * nv * nt - vl[t]
                g = delta + args.gamma * args.lam * nt * g
                adv[t] = g
            ret = adv + vl
        b_ob, b_ac = ob.reshape(-1, env.obs_dim), ac.reshape(-1)
        b_lp, b_ad, b_rt = lp.reshape(-1), adv.reshape(-1), ret.reshape(-1)
        idx_all = torch.randperm(b_ob.shape[0], device=dev)
        ent_run = 0.0
        nb = 0
        for _ep in range(args.epochs):
            for s in range(0, b_ob.shape[0], args.batch):
                j = idx_all[s:s + args.batch]
                logit, v = net(b_ob[j])
                d = torch.distributions.Categorical(logits=logit)
                newlp = d.log_prob(b_ac[j])
                ent = d.entropy().mean()
                ratio = (newlp - b_lp[j]).exp()
                a_ = b_ad[j]
                a_ = (a_ - a_.mean()) / (a_.std() + 1e-8)
                pl = -torch.min(ratio * a_,
                                ratio.clamp(1 - args.clip, 1 + args.clip) * a_).mean()
                vloss = ((v - b_rt[j]) ** 2).mean()
                loss = pl + args.vf_coef * vloss - ent_coef * ent
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()
                ent_run += float(ent.detach()); nb += 1
        H = ent_run / max(1, nb)
        ent_coef = float(min(0.5, max(1e-5,
                        ent_coef * math.exp(args.ent_gain * (h_tgt - H)))))
        c = acc["cnt"]
        row = dict(it=it, omega=acc["om"] / c, v=acc["v"] / c, h=acc["h"] / c,
                   bank=acc["phi"] / c, thr=acc["thr"] / c,
                   climb=acc["climb"] / c, H=H, h_tgt=h_tgt, ec=ent_coef,
                   act=(ahist / ahist.sum()).cpu().tolist(),
                   sec=time.time() - t0)
        log.append(row)
        print(f"it {it:3d} om {row['omega']:6.2f} d/s  v {row['v']:6.1f} kt  "
              f"h {row['h']:7.0f} ft  bank {row['bank']:5.1f}  "
              f"thr {row['thr']:.2f}  climb {row['climb']:7.1f}  "
              f"H {H:.3f}/{h_tgt:.2f}  ec {ent_coef:.4f}  "
              f"{row['sec']:.0f}s", flush=True)
        if it % 10 == 0 or it == args.iters - 1:
            torch.save(net.state_dict(), args.ckpt)
            with open(args.out, "w", encoding="utf-8") as f:
                json.dump(log, f)
    torch.save(net.state_dict(), args.ckpt)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(log, f)
    return 0


# =============================================================================
# 평가
# =============================================================================

@torch.no_grad()
def evaluate(args):
    dev = args.device
    env = TurnEnv(args.envs, t_max=args.t_max, seed=args.seed + 77, device=dev,
                  wide=True, graph=not args.no_graph)
    net = None
    if args.ckpt and os.path.exists(args.ckpt) and not args.random:
        net = Net(env.obs_dim, C.ACTION_N).to(dev)
        net.load_state_dict(torch.load(args.ckpt, map_location=dev))
        net.eval()
    o = env.reset()
    env.diag2_init(env.eng.S)
    steps = int(args.eval_s * C.DECISION_HZ)
    burn = int(args.burn_s * C.DECISION_HZ)
    keep = []
    n_nonfinite = 0
    ahist = torch.zeros(C.ACTION_N, device=dev)
    # 🔴 보상 해킹 감지기.  한 원을 그리며 돌면 |누적 부호합| == 누적 절대합 이다.
    # 좌우로 떨기만 하면 부호합이 0 으로 접히고 비율이 0 에 가까워진다.
    net_chi = torch.zeros(args.envs, device=dev)
    abs_chi = torch.zeros(args.envs, device=dev)
    vert = torch.zeros((), device=dev)        # 3D 각속도 - 수평 각속도 (상하 성분)
    rev = torch.zeros((), device=dev)         # 선회 방향이 뒤집힌 스텝 수
    prev_sgn = torch.zeros(args.envs, device=dev)
    nsamp = 0
    ratio_sum, ratio_n = 0.0, 0.0
    # 속도/고도 조건별 행동 분포 (상태를 보고 있나)
    A_v = torch.zeros(8, C.ACTION_N, device=dev)
    A_h = torch.zeros(7, C.ACTION_N, device=dev)
    for t in range(steps):
        if net is None:
            a = torch.randint(0, C.ACTION_N, (args.envs,), device=dev)
        else:
            logit, _ = net(o)
            a = (logit.argmax(-1) if args.deterministic
                 else torch.distributions.Categorical(logits=logit).sample())
        o, r, done, Sf = env.step(a)
        dchi, _nz, _al, _x, _y = env.diag2(Sf)
        if t >= burn:
            sp, hh, ph, th, cl = env.diag(Sf)
            # 🔴 **거둔 다음에** 비운다.  전에는 `net_chi*k + dchi` 로 done 스텝에
            # 누적을 먼저 지워서, 마지막에 읽는 값이 **그 한 스텝**만 남아
            # 비율이 무조건 1.0 이 나왔다 (무작위 정책이 0.999 로 찍혔다).
            net_chi = net_chi + dchi
            abs_chi = abs_chi + dchi.abs()
            fin = done.float()
            ratio_sum += float(((net_chi.abs()
                                 / abs_chi.clamp_min(1e-6)) * fin).sum())
            ratio_n += float(fin.sum())
            k = (~done).float()
            net_chi = net_chi * k
            abs_chi = abs_chi * k
            sgn = torch.sign(dchi)
            rev += ((sgn * prev_sgn) < 0).float().sum()
            prev_sgn = sgn
            vert += (r * C.DECISION_HZ - (dchi.abs() * C.DECISION_HZ)).sum()
            nsamp += int(dchi.numel())
            keep.append(torch.stack((r * C.DECISION_HZ, sp, hh, ph, th, cl), -1))
            ahist += torch.bincount(a, minlength=C.ACTION_N).float()
            # 위 `_bin` 과 같은 순서 -- float clamp 로 inf 를 잡고, 캐스트
            # **직전에** nan_to_num 으로 NaN 이 INT64_MIN 이 되는 길을 막는다.
            nf = ~(torch.isfinite(sp) & torch.isfinite(hh))
            n_nonfinite += int(nf.sum())
            vi = ((sp - 300.0) / 50.0).clamp(0.0, 7.0).floor() \
                .nan_to_num(nan=0.0).long().clamp(0, 7)
            hi = ((hh - 2500.0) / 5000.0).clamp(0.0, 6.0).floor() \
                .nan_to_num(nan=0.0).long().clamp(0, 6)
            A_v.index_add_(0, vi, torch.nn.functional.one_hot(
                a, C.ACTION_N).to(A_v.dtype))
            A_h.index_add_(0, hi, torch.nn.functional.one_hot(
                a, C.ACTION_N).to(A_h.dtype))
    R = torch.stack(keep)                     # (T, N, 6)
    om, v, h, phi, thr, cl = [R[..., i] for i in range(6)]
    q = lambda x, p: float(torch.quantile(x.reshape(-1).float()[::7], p))  # noqa
    res = dict(
        n=int(R[..., 0].numel()),
        omega=dict(mean=float(om.mean()), p50=q(om, .5), p90=q(om, .9),
                   p99=q(om, .99), max=float(om.max())),
        v=dict(p25=q(v, .25), p50=q(v, .5), p75=q(v, .75), mean=float(v.mean())),
        bank=dict(p25=q(phi, .25), p50=q(phi, .5), p75=q(phi, .75)),
        thr=dict(p50=q(thr, .5), mean=float(thr.mean())),
        climb=dict(p10=q(cl, .1), p50=q(cl, .5), p90=q(cl, .9),
                   mean=float(cl.mean())),
        h=dict(p10=q(h, .1), p50=q(h, .5), p90=q(h, .9)),
        act=(ahist / ahist.sum()).cpu().tolist(),
        act_by_v=(A_v / A_v.sum(1, keepdim=True).clamp_min(1)).cpu().tolist(),
        act_by_h=(A_h / A_h.sum(1, keepdim=True).clamp_min(1)).cpu().tolist(),
        bins=_bin(om, v, h, phi, cl, drop_head=0),
        n_nonfinite=n_nonfinite,
        # 해킹 감지: 1.0 = 한 방향 원선회, 0 = 제자리 떨기.  **끝난 판만** 센다
        # (끝나지 않은 판은 누적이 창에 잘려 비율이 과장된다)
        circle_ratio=(ratio_sum / ratio_n) if ratio_n else None,
        circle_n=ratio_n,
        reversal_rate=float(rev) / max(1, nsamp),
        vert_share=float(vert) / max(1, nsamp),
    )
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f)
    print(json.dumps({k: res[k] for k in ("omega", "v", "bank", "thr",
                                          "climb")}, indent=1))
    return 0


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("sweep", "train", "eval"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--envs", type=int, default=2048)
    p.add_argument("--n-steps", type=int, default=96)
    p.add_argument("--iters", type=int, default=120)
    p.add_argument("--t-max", type=float, default=60.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.9995)
    p.add_argument("--lam", type=float, default=0.95)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--batch", type=int, default=32768)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--ent-coef", type=float, default=0.02)
    p.add_argument("--ent-gain", type=float, default=1.0)
    p.add_argument("--ent-hi", type=float, default=2.15)
    p.add_argument("--ent-lo", type=float, default=0.55)
    p.add_argument("--ent-decay-frac", type=float, default=0.7)
    p.add_argument("--sweep-s", type=float, default=120.0)
    p.add_argument("--alts", default="20000")
    p.add_argument("--eval-s", type=float, default=60.0)
    p.add_argument("--burn-s", type=float, default=10.0)
    p.add_argument("--dump-series", action="store_true")
    p.add_argument("--deterministic", action="store_true")
    p.add_argument("--random", action="store_true")
    p.add_argument("--no-graph", action="store_true")
    p.add_argument("--out", default="turn_probe.json")
    p.add_argument("--ckpt", default="turn_probe.pt")
    a = p.parse_args(argv)
    return {"sweep": sweep, "train": train, "eval": evaluate}[a.mode](a)


if __name__ == "__main__":
    raise SystemExit(main())
