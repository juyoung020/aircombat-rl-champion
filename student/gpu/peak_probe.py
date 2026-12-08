"""**순간 최대 선회율**을 RL 로 찾는다 (일회성 실험).  `rev_probe.py` 의 형제다.

공용 경로(`my_reward.yaml` · `gpu/vec.py` · `gpu/train_gpu.py` · `gpu/league.py`)를
한 글자도 안 건드린다.  엔진(`gpu/combat.py`) · 관측(`gpu/obs.py`) · `rev_probe`
의 그물망(스택 규약, 본학습 체크포인트 적재)만 읽어 쓴다.

## 앞의 두 실험이 답한 것과, 이것이 답하는 것

    turn_probe.py   90 초 각속도 **적분**  -> 지속선회 (추력에 묶인 정상 원선회)
    rev_probe.py    180 도까지 **최소시간** -> 진입(롤 인)이 시간에 섞인다
    peak_probe.py   **진입을 빼고, 짧은 창 안에서** 얼마나 빨리 도나

## 판 구조 -- 이 실험의 핵심

    |<---- t_entry (보상 0) ---->|<-- t_meas (보상 있음) -->|   판 끝
    트림 수평 출발                롤 인이 끝나 있다

**진입 구간에는 보상이 없다.**  롤 인·자세 잡기·속도 맞추기를 여기서 공짜로 하고,
점수는 측정 창 안에서 속도벡터가 돈 각도로만 받는다.  그래서

* 준비에 쓴 시간이 **측정에 안 들어간다** (지시 그대로)
* 창이 짧을수록 **에너지를 태워 순간에 몰아 쓰는 기동이 이긴다** -- 감속의 대가를
  창 안에서 다 못 치르기 때문이다.  창 길이를 바꿔 가며 돌리면 순간선회와
  지속선회 사이의 **연속선**이 그대로 나온다.

정책이 지금 어느 구간인지 알아야 하므로 관측에 **위상 1 채널**을 덧붙인다
(`(t_entry - t) / t_entry` 를 0~1 로 자른 것).  이것은 **과제의 정의**지 우리가
아는 답이 아니다.  `t_remaining` 채널이 쓰는 시계는 **판 길이와 따로** 200 초로
둔다 -- 남의 정책(본학습 t_max=200)을 같은 판에 태울 때 그 채널만 분포 밖으로
나가는 것을 막으려는 것이다.

## 보상 -- 시간을 고정하고 **각도를 최대화**

    r_t = angle(nose_t, nose_{t-1}) [deg] / 20   (측정 창 안에서만.  밖은 0)

창 길이 `T = t_meas` 를 여러 값으로 돌리면 **`각도(T)` 곡선**이 나오고, 그 곡선이
답을 전부 담는다:

    T 가 작을 때의 기울기   순간 최대 선회율 (기체가 낼 수 있는 진짜 최대)
    T 가 클 때의 기울기     지속선회율 (추력에 묶인 값)
    둘이 갈라지는 지점      **몇 초짜리 기동까지 세게 당기는 것이 이득인가**

각도를 고정하고 시간을 최소화하면(`rev_probe.py`) 큰 각도에서는 과도 기동의 이득이
씻겨 나간 뒤의 답만 나온다 -- 목표 각도를 크게 잡는 것이 곧 긴 지평을 강요하는
것이기 때문이다.  여기서는 지평 자체가 `T` 라 그 함정이 없다.

정의 셋:

* **기수각 psi 가 아니라 속도벡터.**  고뱅크에서 코만 흔들어도 psi 는 크게
  움직이지만 속도벡터를 돌리려면 `a_perp = V dchi/dt` 만큼의 진짜 양력이 든다.
  **제자리 떨기가 애초에 안 세진다** -- 벌점이 아니라 정의로 막았다.
* **3 차원.  수평·수직을 안 가른다.**  이 행동 공간은 피치를 직접 못 주므로
  "코를 아래로 박아 공짜 보상" 구멍이 애초에 없다 (`reach` 모드 실측: 경로각이
  +-1.5 도를 못 벗어난다).  수평 성분은 진단으로 따로 찍는다.
* **고도를 지키라는 지시는 없다.**  상승률·고도 변화에 벌점이 하나도 없다.
  고도를 팔고 더 빨리 도는 쪽이 이득이면 그렇게 하도록 열어 두었다.  그 일이
  실제로 일어나는지는 `eval` 이 잰다 (`climb` · `dh_at_end` · 3D 대 수평).

속도 목표·뱅크·스로틀·감속 여부는 **하나도 안 넣었다.**  전부 검증 대상이다.

## 이 행동 공간으로 도달 가능한 기동

행동은 **오토파일럿에 주는 이산 9 개**(기수 +-30 도 x 속도 +-20 kt)다.  조종면을
직접 못 내고 고도 명령도 없다.  코브라·백플립 같은 과실속/수직 기동이 안 나온다면
그것은 **RL 의 한계가 아니라 인터페이스의 한계**다.  `python gpu/peak_probe.py
reach` 가 그 경계를 실제로 재서 찍는다 (받음각·뱅크·경로각·고도 이탈의 도달 범위).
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
from rev_probe import (Net, RevEngine, RevEnv, load_main,   # noqa: E402
                       nose_vec, vv_angle_deg)

DEG = 180.0 / math.pi
REW_SCALE = 1.0 / 20.0
T_ENTRY = 4.0
T_MEAS = 2.0
OBS_T_MAX = 200.0           # 본학습이 학습한 시계.  판 길이와 따로 둔다


class PeakEnv(RevEnv):
    """`RevEnv` 에 (1) 위상 채널 (2) 스텝당 회전각 `dang` 을 더한 것.

    조기 종료는 없다 -- `target_deg` 를 999 로 둬서 `RevEngine` 의 반전 종료가
    영영 안 걸리게 하고, 판은 오직 시간초과로만 끝난다.  그러면 `eng.ang`
    (출발 속도벡터 기준 순각도) 과 `eng.lad` (45/90/135/170/174 도 통과 시각) 을
    **공짜로 같이 얻는다** -- 180 도 결과 지표를 같은 판에서 읽는다.
    """

    def __init__(self, n, stack_kind="peak", seed=0, device="cuda", graph=True,
                 t_entry=T_ENTRY, t_meas=T_MEAS, fixed_v0=None,
                 obs_t_max=OBS_T_MAX, stagger=True, off_hold=15.0):
        self.t_meas = float(t_meas)
        self._off_hold = float(off_hold)
        super().__init__(n, stack_kind=("new" if stack_kind == "peak"
                                        else stack_kind),
                         seed=seed, device=device, graph=graph,
                         t_max=self.t_meas, target_deg=999.0,
                         fixed_v0=fixed_v0, obs_t_max=obs_t_max,
                         t_entry=t_entry, stagger=stagger)
        self._peak = (stack_kind == "peak")
        self.prev_v = torch.zeros(self.n, 3, device=self.device)
        self.prev_n = torch.zeros(self.n, 3, device=self.device)
        self.dang = torch.zeros(self.n, device=self.device)   # **기수** 회전 [deg]
        self.dangv = torch.zeros(self.n, device=self.device)  # 참고: 속도벡터
        # 보고용 1 초 시정수 지수평균 각속도와 그 판 안 최댓값.  링버퍼를 쓰면
        # 인덱스가 파이썬 정수라 CUDA 그래프에 상수로 구워진다 -- 그래서 EMA 다.
        self.rate1 = torch.zeros(self.n, device=self.device)
        self.mrate = torch.zeros(self.n, device=self.device)
        self.chi_net = torch.zeros(self.n, device=self.device)
        self.chi_abs = torch.zeros(self.n, device=self.device)
        self._prev_chi = torch.zeros(self.n, device=self.device)
        # 🔴 **코와 속도벡터 사이의 각** [deg].  지금까지는 회전율의 *비*(미끄러짐)
        # 로만 봤는데, 쏘는 것은 코 기준이므로 **각도 자체**가 곧 쓸 수 있는 양이다.
        # 정상상태에서 이 각은 받음각+옆미끄럼각이라 FLCS 천장(약 20.27 도)에
        # 막힐 것으로 예상되지만, 과도에서 더 벌어지는지는 실측 대상이다.
        self.off = torch.zeros(self.n, device=self.device)
        self.off_max = torch.zeros(self.n, device=self.device)   # 판 안 최댓값
        self.off_run = torch.zeros(self.n, device=self.device)   # 문턱 위 연속 [s]
        self.off_best = torch.zeros(self.n, device=self.device)  # 그 최장 길이
        self.off_hold = float(getattr(self, "_off_hold", 15.0))  # 문턱 [deg]

    # 관측의 덧붙인 2 채널(진행도 ang/180, 준비 잔여 위상)은 `RevEnv._make_frame`
    # 이 그대로 만들어 준다 -- `RevEngine` 이 준비 구간 동안 `v0` 를 현재 속도벡터에
    # 붙여 두므로 `eng.ang` 이 곧 **창 안에서 지금까지 돈 각도**다.

    def _chi(self, v):
        return torch.atan2(v[:, 0], v[:, 1])

    def reset(self):
        o = super().reset()
        S = self.eng.S
        self.prev_v.copy_(S[:, 0, 6:9])
        self.prev_n.copy_(nose_vec(S[:, 0]))
        self._prev_chi.copy_(self._chi(S[:, 0, 6:9]))
        self.dang.zero_(); self.dangv.zero_()
        self.rate1.zero_(); self.mrate.zero_()
        self.chi_net.zero_(); self.chi_abs.zero_()
        self.off.zero_(); self.off_max.zero_()
        self.off_run.zero_(); self.off_best.zero_()
        return o

    @torch.no_grad()
    def step(self, a):
        o, info = super().step(a)
        Sf = info["S_final"]
        v = Sf[:, 0, 6:9]
        nose = info["nose"]
        done = info["done"]
        # 🔴 부호 있는 **누적축 사영** 회전이다 (`RevEngine._rotate`).  절대값을
        # 더하면 코를 위아래로 떠는 것도 점수가 되고, `v0` 기준 순각도를 쓰면
        # 180 도에서 되돌아간다.  둘 다 이 정의가 막는다.
        self.dang.copy_(info["drot"])                        # **기수** (보상)
        self.dangv.copy_(vv_angle_deg(v, self.prev_v))       # 참고: 속도벡터
        # 수평 성분 (부호 있음) -- 상하 성분과 방향 반전을 가려내는 자
        chi = self._chi(v)
        dchi = C.wrap_pi(chi - self._prev_chi) * DEG
        k = (~done).float()
        self.rate1.mul_(1.0 - C.DT).add_(self.dang * C.DECISION_HZ * C.DT)
        self.mrate.copy_(torch.maximum(self.mrate, self.rate1))
        # `pre` 는 엔진이 리셋 **전에** 판단한 값이다.  `eng.t` 를 지금 읽으면
        # 판의 마지막 스텝이 이미 0 으로 리셋된 뒤라 창에서 빠진다.
        in_win = ~info["pre"]
        self.chi_net.add_(dchi * in_win.float())
        self.chi_abs.add_(dchi.abs() * in_win.float())
        # --- 코-속도벡터 이각 ---------------------------------------------
        self.off.copy_(vv_angle_deg(nose, v))
        in_win_ = ~info["pre"]
        w_ = in_win_.to(self.off.dtype)
        self.off_max.copy_(torch.maximum(self.off_max, self.off * w_))
        above = (self.off >= self.off_hold) & in_win_
        self.off_run.copy_(torch.where(above, self.off_run + C.DT,
                                       torch.zeros_like(self.off_run)))
        self.off_best.copy_(torch.maximum(self.off_best, self.off_run))
        info["off"] = self.off.clone()
        info["off_max"] = self.off_max.clone()
        info["off_best"] = self.off_best.clone()
        info["dang"] = self.dang.clone()
        info["dangv"] = self.dangv.clone()
        info["dchi"] = dchi
        info["rate1"] = self.rate1.clone()
        info["mrate"] = self.mrate.clone()
        info["chi_net"] = self.chi_net.clone()
        info["chi_abs"] = self.chi_abs.clone()
        info["in_win"] = in_win
        # 다음 스텝 준비.  끝난 판은 **리셋된 새 상태**를 기준으로 다시 시작한다
        Snew = self.eng.S
        self.prev_v.copy_(torch.where(done[:, None], Snew[:, 0, 6:9], v))
        self.prev_n.copy_(torch.where(done[:, None], nose_vec(Snew[:, 0]), nose))
        self._prev_chi.copy_(torch.where(done, self._chi(Snew[:, 0, 6:9]), chi))
        self.rate1.mul_(k); self.mrate.mul_(k)
        self.chi_net.mul_(k); self.chi_abs.mul_(k)
        self.off_max.mul_(k); self.off_run.mul_(k); self.off_best.mul_(k)
        return o, info



def build_policy(args, env, device):
    kind = args.policy
    if kind == "random":
        return None, "무작위"
    if kind == "script":
        a = torch.full((env.n,), int(args.script_a), device=device,
                       dtype=torch.int64)
        return (lambda o: a), f"스크립트 a={args.script_a}"
    if kind == "main":
        net = load_main(args.ckpt, device)
    else:
        net = Net(env.obs_dim, C.ACTION_N).to(device)
        net.load_state_dict(torch.load(args.ckpt, map_location=device))
        net.eval()
    det = args.deterministic

    def act(o):
        logit, _ = net(o)
        return (logit.argmax(-1) if det
                else torch.distributions.Categorical(logits=logit).sample())
    return act, f"{kind}:{os.path.basename(args.ckpt)}"


STACK_OF = {"peak": "peak", "tp": "tp", "main": "main", "random": "main",
            "script": "main"}


# =============================================================================
# 학습
# =============================================================================

def train(args):
    dev = args.device
    torch.manual_seed(args.seed)
    env = PeakEnv(args.envs, stack_kind="peak", seed=args.seed, device=dev,
                  graph=not args.no_graph, t_entry=args.t_entry,
                  t_meas=args.t_meas, off_hold=args.off_hold)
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
    log, t0 = [], time.time()
    for it in range(args.iters):
        frac = min(1.0, it / max(1, int(args.iters * args.ent_decay_frac)))
        h_tgt = args.ent_hi + (args.ent_lo - args.ent_hi) * frac
        acc = {k: torch.zeros((), device=dev) for k in
               ("w_om", "w_om3", "w_climb", "w_n", "w_v", "w_phi", "w_thr",
                "w_nz", "w_al", "w_gam", "e_v", "e_n", "mr", "mr_n",
                "w_off", "ofmx", "ofbt", "of_n")}
        aw = torch.zeros(C.ACTION_N, device=dev)      # 창 안 행동
        ae = torch.zeros(C.ACTION_N, device=dev)      # 진입 구간 행동
        with torch.no_grad():
            for t in range(T):
                ob[t] = o
                logit, val = net(o)
                d = torch.distributions.Categorical(logits=logit)
                a = d.sample()
                ac[t], lp[t], vl[t] = a, d.log_prob(a), val
                o, info = env.step(a)
                w = info["in_win"].float()
                # 보상은 **3 차원** 속도벡터 회전각이다.  수평/수직을 안 가른다 --
                # 이 행동 공간은 피치를 직접 못 주므로 "코를 박아 공짜" 구멍이
                # 애초에 없다 (`reach` 가 경로각 범위를 +-1.5 도로 못 박았다).
                # `--objective rot` = 기수 회전각 (기본, 4 절의 그 과제)
                # `--objective off` = **코-속도벡터 이각** [deg] (7 절의 새 과제)
                #   이각을 매 스텝 적분하므로 "얼마나 멀리" 와 "얼마나 오래" 를
                #   한꺼번에 묻는다.  창 길이 T 가 그 둘의 배합을 정한다.
                rw[t] = ((info["off"] if args.objective == "off"
                          else info["dang"]) * w * REW_SCALE)
                dn[t] = info["done"].float()
                sp, hh, ph, th, nz, al, gam = env.diag(info)
                acc["w_om"] += (info["dang"] * C.DECISION_HZ * w).sum()
                acc["w_om3"] += (info["dangv"] * C.DECISION_HZ * w).sum()
                acc["w_climb"] += (info["S_final"][:, 0, 8] / C.FT * w).sum()
                acc["w_n"] += w.sum()
                acc["w_v"] += (sp * w).sum(); acc["w_phi"] += (ph * w).sum()
                acc["w_thr"] += (th * w).sum(); acc["w_nz"] += (nz * w).sum()
                acc["w_al"] += (al * w).sum()
                acc["w_gam"] += (gam.abs() * w).sum()
                e = 1.0 - w
                acc["e_v"] += (sp * e).sum(); acc["e_n"] += e.sum()
                acc["mr"] += (info["mrate"] * info["done"].float()).sum()
                acc["mr_n"] += info["done"].float().sum()
                acc["w_off"] += (info["off"] * w).sum()
                acc["ofmx"] += (info["off_max"] * info["done"].float()).sum()
                acc["ofbt"] += (info["off_best"] * info["done"].float()).sum()
                acc["of_n"] += info["done"].float().sum()
                aw.index_add_(0, a, w)
                ae.index_add_(0, a, e)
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
        ent_run, nb = 0.0, 0
        for _ep in range(args.epochs):
            for s in range(0, b_ob.shape[0], args.batch):
                j = idx_all[s:s + args.batch]
                logit, v = net(b_ob[j])
                d = torch.distributions.Categorical(logits=logit)
                ent = d.entropy().mean()
                ratio = (d.log_prob(b_ac[j]) - b_lp[j]).exp()
                a_ = b_ad[j]
                a_ = (a_ - a_.mean()) / (a_.std() + 1e-8)
                pl = -torch.min(ratio * a_,
                                ratio.clamp(1 - args.clip, 1 + args.clip) * a_).mean()
                loss = (pl + args.vf_coef * ((v - b_rt[j]) ** 2).mean()
                        - ent_coef * ent)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()
                ent_run += float(ent.detach()); nb += 1
        H = ent_run / max(1, nb)
        ent_coef = float(min(0.5, max(1e-5,
                        ent_coef * math.exp(args.ent_gain * (h_tgt - H)))))
        wn = max(1.0, float(acc["w_n"])); en = max(1.0, float(acc["e_n"]))
        awn = aw / aw.sum().clamp_min(1); aen = ae / ae.sum().clamp_min(1)
        row = dict(it=it, om=float(acc["w_om"]) / wn,
                   om3=float(acc["w_om3"]) / wn,
                   climb=float(acc["w_climb"]) / wn,
                   v=float(acc["w_v"]) / wn, bank=float(acc["w_phi"]) / wn,
                   thr=float(acc["w_thr"]) / wn, nz=float(acc["w_nz"]) / wn,
                   alpha=float(acc["w_al"]) / wn, gam=float(acc["w_gam"]) / wn,
                   v_entry=float(acc["e_v"]) / en,
                   n_win=float(acc["w_n"]), n_entry=float(acc["e_n"]),
                   mrate=float(acc["mr"]) / max(1.0, float(acc["mr_n"])),
                   off=float(acc["w_off"]) / wn,
                   off_max=float(acc["ofmx"]) / max(1.0, float(acc["of_n"])),
                   off_hold=float(acc["ofbt"]) / max(1.0, float(acc["of_n"])),
                   H=H, h_tgt=h_tgt, ec=ent_coef,
                   act_win=awn.cpu().tolist(), act_entry=aen.cpu().tolist(),
                   sec=time.time() - t0)
        log.append(row)
        print(f"it {it:3d} off {row['off']:5.2f} (max {row['off_max']:5.2f} "
              f"hold {row['off_hold']:4.2f}s)  "
              f"nose {row['om']:6.2f} (vv {row['om3']:6.2f}) d/s  "
              f"v {row['v']:6.1f} (entry {row['v_entry']:6.1f})  "
              f"bank {row['bank']:5.1f}  nz {row['nz']:4.2f}  "
              f"thr {row['thr']:.2f}  a {row['alpha']:5.1f}  "
              f"climb {row['climb']:7.1f}  win {row['n_win']:.0f}  "
              f"H {H:.3f}/{h_tgt:.2f}  {row['sec']:.0f}s", flush=True)
        if it % 10 == 0 or it == args.iters - 1:
            torch.save(net.state_dict(), args.out_ckpt)
            with open(args.out, "w", encoding="utf-8") as f:
                json.dump(log, f)
    torch.save(net.state_dict(), args.out_ckpt)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(log, f)
    return 0


# =============================================================================
# 평가 -- 창 안 평균 선회율, 판 최고 순간 선회율, 그 순간의 상태
# =============================================================================

@torch.no_grad()
def evaluate(args):
    dev = args.device
    env = PeakEnv(args.envs, stack_kind=STACK_OF[args.policy],
                  seed=args.seed + 77, device=dev, graph=not args.no_graph,
                  t_entry=args.t_entry, t_meas=args.t_meas,
                  off_hold=args.off_hold)
    act, name = build_policy(args, env, dev)
    o = env.reset()
    steps = int(args.eval_s * C.DECISION_HZ)
    # 판 시작 속도를 들고 있다가 끝나는 스텝에 거둔다
    v_start = env.eng.S[:, 0, 6:9].norm(dim=-1) / C.KT_TO_MS
    ep = {k: [] for k in ("v0", "om", "om3", "mrate", "ang", "ang3", "cnet",
                          "cabs", "dh", "ofmx", "ofbt")}
    # 창 안 프레임의 상태 -- 최고 선회율 프레임만 따로 모은다
    hi = {k: [] for k in ("om", "om3", "v", "bank", "thr", "nz", "alpha",
                          "gam", "R", "climb", "h", "off")}
    # 판 안 경과시간별 프로파일
    NB = int(math.ceil((args.t_entry + args.t_meas) / args.prof_dt)) + 1
    prof = torch.zeros(NB, 10, device=dev)
    profc = torch.zeros(NB, device=dev)
    aw = torch.zeros(C.ACTION_N, device=dev)
    ae = torch.zeros(C.ACTION_N, device=dev)
    om_acc = torch.zeros(args.envs, device=dev)
    om3_acc = torch.zeros(args.envs, device=dev)
    # 🔴 **도달 범위는 모든 프레임에서 GPU 로 누적한다** (준비 구간 포함).
    # `reach` 모드가 찍은 범위는 "행동 연타 + 무작위" 로 뒤진 것이라 **하한이지
    # 천장이 아니다** -- 학습된 정책이 그 밖으로 나가는지는 따로 재야 한다
    # (실제로 뱅크가 82.5 -> 99.2 도로 넘었다).  스텝마다 `float(x.max())` 를
    # 부르면 동기화라 평가가 통째로 느려지므로 텐서로 들고 있는다.
    EXT = ("bank", "gam", "nz", "alpha", "dh", "om")
    ext_lo = torch.full((len(EXT),), 1e9, device=dev)
    ext_hi = torch.full((len(EXT),), -1e9, device=dev)
    # 🔴 판 위상을 흩어 놨으므로(`RevEngine.reset`) 각 판의 **첫 에피소드는
    # 도중에 시작한 토막**이다.  창 합계를 창 전체 길이로 나누면 그만큼 낮게
    # 나온다 (T=20 에서 실측 8.4 대 10.1).  한 번 끝난 뒤부터만 거둔다.
    ready = torch.zeros(args.envs, device=dev, dtype=torch.bool)
    n_nonfinite = 0
    for t in range(steps):
        a = (torch.randint(0, C.ACTION_N, (args.envs,), device=dev)
             if act is None else act(o))
        t_now = env.eng.t.clone()
        o, info = env.step(a)
        Sf, done = info["S_final"], info["done"]
        sp, hh, ph, th, nz, al, gam = env.diag(info)
        climb = Sf[:, 0, 8] / C.FT                      # 상승률 [ft/s]
        w = info["in_win"].float()
        aw.index_add_(0, a, w); ae.index_add_(0, a, 1.0 - w)
        om = info["dang"] * C.DECISION_HZ               # **기수** (보상과 같은 자)
        om3 = info["dangv"] * C.DECISION_HZ             # 참고: 속도벡터
        om_acc.add_(om * w); om3_acc.add_(om3 * w)
        cur = torch.stack((ph, gam, nz, al, hh - 20000.0, om), 0)
        ext_lo = torch.minimum(ext_lo, cur.amin(dim=1))
        ext_hi = torch.maximum(ext_hi, cur.amax(dim=1))
        # --- 프로파일 -------------------------------------------------------
        # 🔴 float clamp -> nan_to_num -> cast.  clamp 는 NaN 을 통과시키고
        # float->int64 캐스트가 그것을 INT64_MIN 으로 만든다.
        bad = ~(torch.isfinite(sp) & torch.isfinite(om) & torch.isfinite(nz))
        n_nonfinite += int(bad.sum())
        good = (~bad).to(sp.dtype)
        bi = (t_now / args.prof_dt).clamp(0.0, NB - 1.0).floor() \
            .nan_to_num(nan=0.0).long().clamp(0, NB - 1)
        radius = (sp * C.KT_TO_MS) / (om / DEG).clamp_min(1e-3)
        row = torch.stack((om, sp, ph, th, nz, al, gam, radius, climb, hh), -1)
        prof.index_add_(0, bi, (row * good.unsqueeze(-1)).nan_to_num(0.0))
        profc.index_add_(0, bi, good)
        # --- 창 안 프레임 모으기 (최고 선회율 프레임 추리기용) -----------------
        # 🔴 3 스텝에 한 번만 거둔다.  창 안 프레임을 매 스텝 CPU 로 내리면
        # 키 11 개 x 스텝마다 전송이라 평가가 학습보다 느려진다 (실측 7 분/건).
        wm = info["in_win"] & ~done
        if (t % 3 == 0) and bool(wm.any()):
            for k, v_ in (("om", om), ("om3", om3), ("v", sp), ("bank", ph),
                          ("thr", th), ("nz", nz), ("alpha", al), ("gam", gam),
                          ("R", radius), ("climb", climb), ("h", hh),
                          ("off", info["off"])):
                hi[k].append(v_[wm].cpu())
        # --- 끝난 판 거두기 --------------------------------------------------
        keep = done & ready
        if bool(keep.any()):
            done = keep
            nwin = max(1.0, args.t_meas * C.DECISION_HZ)
            ep["v0"].append(v_start[done].cpu())
            ep["om"].append((om_acc[done] / nwin).cpu())
            ep["om3"].append((om3_acc[done] / nwin).cpu())
            ep["mrate"].append(info["mrate"][done].cpu())
            ep["ang"].append(info["ang"][done].cpu())
            ep["ang3"].append(info["ang_v"][done].cpu())   # 참고: 속도벡터 순각도
            ep["cnet"].append(info["chi_net"][done].cpu())
            ep["cabs"].append(info["chi_abs"][done].cpu())
            ep["dh"].append((hh[done] - 20000.0).cpu())
            ep["ofmx"].append(info["off_max"][done].cpu())
            ep["ofbt"].append(info["off_best"][done].cpu())
        fin = info["done"]
        ready |= fin
        om_acc.mul_((~fin).float()); om3_acc.mul_((~fin).float())
        v_start = torch.where(fin, env.eng.S[:, 0, 6:9].norm(dim=-1)
                              / C.KT_TO_MS, v_start)
    E = {k: (torch.cat(v) if v else torch.zeros(0)) for k, v in ep.items()}
    Hc = {k: (torch.cat(v) if v else torch.zeros(0)) for k, v in hi.items()}

    def q(x, p):
        return float(torch.quantile(x.float(), p)) if x.numel() else None

    # 창 안 프레임 중 선회율 상위 1 % 의 상태 = "가장 빨리 도는 순간"
    res = dict(policy=name, t_entry=args.t_entry, t_meas=args.t_meas,
               n_ep=int(E["om"].numel()),
               omega_win=dict(mean=float(E["om"].mean()) if E["om"].numel()
                              else None, p50=q(E["om"], .5), p90=q(E["om"], .9),
                              p99=q(E["om"], .99),
                              max=float(E["om"].max()) if E["om"].numel()
                              else None),
               omega_frame=dict(p50=q(Hc["om"], .5), p90=q(Hc["om"], .9),
                                p99=q(Hc["om"], .99),
                                max=float(Hc["om"].max()) if Hc["om"].numel()
                                else None),
               peak_1s=dict(p50=q(E["mrate"], .5), p90=q(E["mrate"], .9),
                            max=float(E["mrate"].max()) if E["mrate"].numel()
                            else None),
               omega_win_vv=dict(p50=q(E["om3"], .5)),
               ang_at_end=dict(p50=q(E["ang"], .5), p50_vv=q(E["ang3"], .5)),
               dh_at_end=dict(p10=q(E["dh"], .1), p50=q(E["dh"], .5),
                              p90=q(E["dh"], .9)),
               n_nonfinite=n_nonfinite,
               act_win=(aw / aw.sum().clamp_min(1)).cpu().tolist(),
               act_entry=(ae / ae.sum().clamp_min(1)).cpu().tolist())
    # 🔴 **코-속도벡터 이각.**  쏘는 것은 코 기준이므로 이 각이 곧 "코를
    # 비행경로에서 얼마나 떼어 놨나" 다.  비(미끄러짐)가 아니라 **각도**를 본다.
    if Hc["off"].numel():
        o_ = Hc["off"]
        res["off"] = dict(p50=q(o_, .5), p90=q(o_, .9), p99=q(o_, .99),
                          max=float(o_.max()),
                          f10=float((o_ >= 10.0).float().mean()),
                          f15=float((o_ >= 15.0).float().mean()),
                          f20=float((o_ >= 20.0).float().mean()),
                          f25=float((o_ >= 25.0).float().mean()))
    if E["ofmx"].numel():
        res["off_ep"] = dict(max_p50=q(E["ofmx"], .5), max_p90=q(E["ofmx"], .9),
                             max_max=float(E["ofmx"].max()),
                             hold_p50=q(E["ofbt"], .5),
                             hold_p90=q(E["ofbt"], .9),
                             hold_max=float(E["ofbt"].max()),
                             hold_thr=args.off_hold)
    lo_, hi_ = ext_lo.cpu().tolist(), ext_hi.cpu().tolist()
    res["reach"] = {k: [round(lo_[i], 2), round(hi_[i], 2)]
                    for i, k in enumerate(EXT)}
    KEYS = ("om", "om3", "v", "bank", "thr", "nz", "alpha", "gam", "R",
            "climb", "h", "off")
    if Hc["om"].numel():
        thr_hi = torch.quantile(Hc["om"].float(), .99)
        m = Hc["om"] >= thr_hi
        res["at_peak"] = {k: q(Hc[k][m], .5) for k in KEYS}
        res["win_median"] = {k: q(Hc[k], .5) for k in KEYS}
        res["nz_max"] = float(Hc["nz"].max())
        res["nz_p999"] = q(Hc["nz"], .999)
        # 🔴 스로틀은 **중앙값만 보면 안 된다.**  0.5 가 "중간 해" 일 수도 있고
        # 0 과 1 을 반반 섞은 것일 수도 있는데, 그 둘은 전혀 다른 기동이다.
        # 창 안 프레임의 분포를 통째로 찍는다.
        th_ = Hc["thr"]
        res["thr_frac"] = dict(
            idle=float((th_ <= 0.01).float().mean()),
            lo=float(((th_ > 0.01) & (th_ <= 0.5)).float().mean()),
            mid=float(((th_ > 0.5) & (th_ < 0.99)).float().mean()),
            full=float((th_ >= 0.99).float().mean()))
        # 뱅크도 같은 이유로 (한계 80 도에 붙어 있나, 중간을 쓰나)
        bk = Hc["bank"]
        res["bank_frac"] = dict(
            lo=float((bk <= 40.0).float().mean()),
            mid=float(((bk > 40.0) & (bk < 75.0)).float().mean()),
            hi=float((bk >= 75.0).float().mean()),
            # 🔴 90 도를 넘는 프레임.  `reach` 가 찍은 도달 범위는 82.5 도였는데
            # (행동 9 개 연타 + 무작위), 학습된 정책은 그 위로 올라간다.
            # 뱅크가 90 도를 넘으면 양력벡터가 수직을 지나 **아래**를 향한다.
            over90=float((bk > 90.0).float().mean()))
        res["bank_max"] = float(bk.max())
    # 보상 해킹 감지 -- 1.0 = 한 방향, 0 = 좌우 떨기 / 상하 성분
    if E["cabs"].numel():
        res["circle_ratio"] = float((E["cnet"].abs()
                                     / E["cabs"].clamp_min(1e-6)).mean())
        # 창 안 회전 중 수평 성분 비율.  1.0 = 전부 수평선회,
        # 1.0 보다 작으면 그만큼이 **세로면 회전**(코를 올리거나 내린 것)이다.
        res["horiz_share"] = float(E["cabs"].sum()
                                   / (E["om"] * args.t_meas).sum().clamp_min(1e-6))
    # 시작 속도 칸별
    vb = ((E["v0"] - 300.0) / 50.0).clamp(0.0, 6.0).floor() \
        .nan_to_num(nan=0.0).long().clamp(0, 6)
    res["by_v0"] = []
    for b in range(7):
        m = vb == b
        res["by_v0"].append(dict(v0=300 + 50 * b, n=int(m.sum()),
                                 om=q(E["om"][m], .5),
                                 peak=q(E["mrate"][m], .5),
                                 ang=q(E["ang"][m], .5)))
    pm = (prof / profc.clamp_min(1).unsqueeze(-1)).cpu().tolist()
    res["profile_dt"] = args.prof_dt
    res["profile"] = [dict(t=round(i * args.prof_dt, 2), n=int(profc[i]),
                           om=pm[i][0], v=pm[i][1], bank=pm[i][2],
                           thr=pm[i][3], nz=pm[i][4], alpha=pm[i][5],
                           gamma=pm[i][6], R=pm[i][7], climb=pm[i][8],
                           h=pm[i][9])
                      for i in range(NB) if int(profc[i]) > 0]
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False)
    print(json.dumps({k: res[k] for k in
                      ("policy", "n_ep", "off", "off_ep", "omega_win", "omega_win_vv",
                       "omega_frame", "at_peak", "win_median", "thr_frac",
                       "bank_frac", "reach", "nz_max", "dh_at_end", "circle_ratio",
                       "horiz_share", "by_v0", "n_nonfinite")
                      if k in res}, indent=1, ensure_ascii=False))
    return 0


# =============================================================================
# 궤적
# =============================================================================

@torch.no_grad()
def traj(args):
    dev = args.device
    V0 = [float(x) for x in args.v0s.split(",")]
    n = len(V0)
    # 🔴 궤적은 판 하나를 처음부터 끝까지 보는 것이라 **위상을 흩으면 안 된다**
    # (흩으면 도중에 시작해 그림 한가운데서 리셋된다).
    env = PeakEnv(n, stack_kind=STACK_OF[args.policy], seed=11, device=dev,
                  graph=False, t_entry=args.t_entry, t_meas=args.t_meas,
                  fixed_v0=torch.tensor(V0), stagger=False,
                  off_hold=args.off_hold)
    act, name = build_policy(args, env, dev)
    o = env.reset()
    T = int(round((args.t_entry + args.t_meas) * C.DECISION_HZ))
    rec, acts = [], []
    for t in range(T):
        a = (torch.randint(0, C.ACTION_N, (n,), device=dev) if act is None
             else act(o))
        acts.append(a.clone())
        o, info = env.step(a)
        Sf = info["S_final"]
        sp, hh, ph, th, nz, al, gam = env.diag(info)
        om = info["dang"] * C.DECISION_HZ               # **기수** 회전율
        omv = info["dangv"] * C.DECISION_HZ             # 속도벡터 회전율
        R = (sp * C.KT_TO_MS) / (om / DEG).clamp_min(1e-3)
        rec.append(torch.stack((om, sp, hh, ph, th, nz, al, gam,
                                Sf[:, 0, C.IX], Sf[:, 0, C.IY],
                                info["ang"], R, omv, info["off"]), -1))
    Rt = torch.stack(rec).cpu()
    A = torch.stack(acts).cpu()
    out = dict(policy=name, t_entry=args.t_entry, t_meas=args.t_meas, v0=V0,
               t_end=[None] * n, series=[])
    print("정책:", name, " 진입 %.1f s + 측정 %.1f s" % (args.t_entry, args.t_meas))
    w0 = int(round(args.t_entry * C.DECISION_HZ))
    for i, v0 in enumerate(V0):
        s = Rt[:, i]
        print("\n--- 시작 %.0f kt ---  창 안 평균 선회율 %.2f d/s  (창 안 순 회전 "
              "%.1f 도)" % (v0, float(s[w0:, 0].mean()),
                            float(s[-1, 10] - s[w0 - 1, 10])))
        print("   t  |  om  |  v kt | bank |  nz  | thr  |alpha | gam  |  R m")
        for t in range(0, T, max(1, T // 16)):
            print("%5.2f | %5.2f| %5.1f | %4.1f | %4.2f | %4.2f | %4.1f |%5.2f |%7.0f"
                  % ((t + 1) / C.DECISION_HZ, s[t, 0], s[t, 1], s[t, 3],
                     s[t, 5], s[t, 4], s[t, 6], s[t, 7], s[t, 11]))
        ah = torch.bincount(A[w0:, i], minlength=9).float(); ah = ah / ah.sum()
        print("  창 안 행동 %% 기수(-30/0/+30) %.0f/%.0f/%.0f  속도(-20/0/+20) "
              "%.0f/%.0f/%.0f" % (100 * ah[0:3].sum(), 100 * ah[3:6].sum(),
                                  100 * ah[6:9].sum(),
                                  100 * (ah[0] + ah[3] + ah[6]),
                                  100 * (ah[1] + ah[4] + ah[7]),
                                  100 * (ah[2] + ah[5] + ah[8])))
        ah = torch.bincount(A[:w0, i], minlength=9).float(); ah = ah / ah.sum()
        print("  진입 행동 %% 기수(-30/0/+30) %.0f/%.0f/%.0f  속도(-20/0/+20) "
              "%.0f/%.0f/%.0f" % (100 * ah[0:3].sum(), 100 * ah[3:6].sum(),
                                  100 * ah[6:9].sum(),
                                  100 * (ah[0] + ah[3] + ah[6]),
                                  100 * (ah[1] + ah[4] + ah[7]),
                                  100 * (ah[2] + ah[5] + ah[8])))
        out["series"].append(dict(
            v0=v0, t=[round((j + 1) / C.DECISION_HZ, 3) for j in range(T)],
            om=s[:, 0].tolist(), v=s[:, 1].tolist(), h=s[:, 2].tolist(),
            bank=s[:, 3].tolist(), thr=s[:, 4].tolist(), nz=s[:, 5].tolist(),
            alpha=s[:, 6].tolist(), gamma=s[:, 7].tolist(),
            x=s[:, 8].tolist(), y=s[:, 9].tolist(), ang=s[:, 10].tolist(),
            R=s[:, 11].tolist(), omv=s[:, 12].tolist(), off=s[:, 13].tolist(),
            a=A[:, i].tolist()))
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f)
    print("\n->", args.out)
    return 0


# =============================================================================
# 도달 범위 -- 이 행동 공간이 **무엇을 할 수 있나**
# =============================================================================

@torch.no_grad()
def reach(args):
    """9 개 행동을 각각 연타했을 때, 그리고 무작위로 마구 흔들었을 때 기체가
    어디까지 가나.  코브라/백플립 같은 과실속·수직 기동이 **행동 공간 안에 있나**를
    RL 과 무관하게 먼저 못 박는 용도다.

    "RL 이 못 찾았다" 와 "인터페이스가 안 준다" 를 가르는 표를 찍는다.
    """
    dev = args.device
    V0 = [300.0, 400.0, 500.0, 600.0, 650.0]
    modes = [("a=%d" % a, a) for a in range(C.ACTION_N)] + [("무작위", -1),
                                                            ("+30/-30 교대", -2)]
    T = int(args.reach_s * C.DECISION_HZ)
    out = []
    for nm, a0 in modes:
        n = len(V0)
        env = PeakEnv(n, stack_kind="peak", seed=5, device=dev, graph=False,
                      t_entry=1e9, t_meas=1.0, fixed_v0=torch.tensor(V0),
                      obs_t_max=OBS_T_MAX)
        # t_max 를 길게: 판이 안 끝나게 엔진 시간초과를 늘린다
        env.eng.t_max = float(args.reach_s) * 2
        env.eng._timeout_steps = int(args.reach_s * C.DECISION_HZ * 2)
        env.reset()
        KEYS = ("alpha", "bank", "gamma", "dh", "nz", "v", "om", "theta")
        # 🔴 극값은 **GPU 에서** 누적한다.  스텝마다 `float(x.min())` 을 부르면
        # 키 하나에 동기화가 두 번이라 스텝당 16 번 GPU->CPU 를 기다린다 --
        # 학습이 같은 GPU 를 쓰는 동안에는 그 대기가 계산보다 수십 배 크다.
        lo = torch.full((len(KEYS),), 1e9, device=dev)
        hiv = torch.full((len(KEYS),), -1e9, device=dev)
        for t in range(T):
            if a0 >= 0:
                a = torch.full((n,), a0, device=dev, dtype=torch.int64)
            elif a0 == -1:
                a = torch.randint(0, C.ACTION_N, (n,), device=dev)
            else:
                a = torch.full((n,), 8 if (t // 20) % 2 else 2, device=dev,
                               dtype=torch.int64)
            _o, info = env.step(a)
            sp, hh, ph, th, nz, al, gam = env.diag(info)
            th_deg = info["S_final"][:, 0, C.ITHETA] * DEG
            cur = torch.stack((al, ph, gam, hh - 20000.0, nz, sp,
                               info["dang"] * C.DECISION_HZ, th_deg), 0)
            lo = torch.minimum(lo, cur.amin(dim=1))
            hiv = torch.maximum(hiv, cur.amax(dim=1))
        lo, hiv = lo.cpu().tolist(), hiv.cpu().tolist()
        ext = {k: [lo[i], hiv[i]] for i, k in enumerate(KEYS)}
        out.append(dict(mode=nm, **{k: [round(v[0], 2), round(v[1], 2)]
                                    for k, v in ext.items()}))
        print("%-12s alpha %6.2f~%6.2f  bank %6.1f~%6.1f  gamma %6.2f~%6.2f  "
              "dh %7.0f~%7.0f  nz %5.2f~%5.2f  v %5.0f~%5.0f  om ~%5.2f"
              % (nm, *ext["alpha"], *ext["bank"], *ext["gamma"], *ext["dh"],
                 *ext["nz"], *ext["v"], ext["om"][1]), flush=True)
        del env
        torch.cuda.empty_cache()
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(dict(reach_s=args.reach_s, v0=V0, rows=out), f,
                  ensure_ascii=False)
    print("\n->", args.out)
    return 0


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("train", "eval", "traj", "reach"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--policy", default="peak",
                   choices=("peak", "tp", "main", "random", "script"))
    p.add_argument("--ckpt", default="gpu/peak_net.pt")
    p.add_argument("--script-a", type=int, default=7)
    p.add_argument("--envs", type=int, default=4096)
    p.add_argument("--n-steps", type=int, default=96)
    p.add_argument("--iters", type=int, default=140)
    p.add_argument("--t-entry", type=float, default=T_ENTRY)
    p.add_argument("--t-meas", type=float, default=T_MEAS)
    p.add_argument("--objective", default="rot", choices=("rot", "off"),
                   help="rot=기수 회전각 / off=코-속도벡터 이각")
    p.add_argument("--off-hold", type=float, default=15.0,
                   help="'유지' 를 세는 이각 문턱 [deg]")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.9999)
    p.add_argument("--lam", type=float, default=0.99)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--batch", type=int, default=65536)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--ent-coef", type=float, default=0.02)
    p.add_argument("--ent-gain", type=float, default=1.0)
    p.add_argument("--ent-hi", type=float, default=2.19)
    p.add_argument("--ent-lo", type=float, default=0.45)
    p.add_argument("--ent-decay-frac", type=float, default=0.85)
    p.add_argument("--eval-s", type=float, default=120.0)
    p.add_argument("--reach-s", type=float, default=30.0)
    p.add_argument("--prof-dt", type=float, default=0.25)
    p.add_argument("--deterministic", action="store_true")
    p.add_argument("--no-graph", action="store_true")
    p.add_argument("--v0s", default="320,400,480,560,640")
    p.add_argument("--out", default="gpu/peak_probe.json")
    p.add_argument("--out-ckpt", default="gpu/peak_net.pt")
    a = p.parse_args(argv)
    return {"train": train, "eval": evaluate, "traj": traj,
            "reach": reach}[a.mode](a)


if __name__ == "__main__":
    raise SystemExit(main())
