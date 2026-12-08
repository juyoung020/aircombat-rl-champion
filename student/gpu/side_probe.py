"""**상대의 옆구리~뒤를 잡는 가장 빠른 선회**를 RL 로 찾는다 (일회성 실험).

`gpu/turn_probe.py` · `gpu/rev_probe.py` · `gpu/peak_probe.py` 의 형제다.
**공용 경로를 한 글자도 안 건드린다** (`my_reward.yaml` · `gpu/vec.py` ·
`gpu/train_gpu.py` · `gpu/league.py`).  엔진(`gpu/combat.py`)과 관측
(`gpu/obs.py`)만 읽어 쓴다.

## 앞의 셋이 답한 것과, 이것이 답하는 것

    turn_probe.py   90 초 각속도 적분      -> 지속선회 (상대가 없다)
    rev_probe.py    175 도까지 최소시간    -> 진입이 시간에 섞인다 (상대가 없다)
    peak_probe.py   T 초 창 안 기수 회전각 -> 언로드 스윙 / 감속선회 (상대가 없다)
    side_probe.py   **상대 기준 내 자리**  -> 선회의 목적지가 처음으로 상대다

앞 셋은 전부 **정지 더미**를 놓고 "기체가 얼마나 빨리 도나" 를 물었다.  여기서는
**어디로 도느냐**를 묻는다 -- 도는 속도가 아니라 **상대 기준 내 위치**가 점수다.

## 보상 -- 이 실험의 절반

    zone = (AA <= AA_MAX) & (WEZ_R_MIN <= R <= WEZ_R_MAX)
    safe = ~in_wez[:, 1]                  # 상대가 나를 쏠 수 있으면 아니다
    r_t  = DT * zone * safe               # 그 밖은 전부 정확히 0

* `AA` 는 **상대 기수와 시선(나->상대)의 각**이다 (`combat.look_batch` 의 `aa`,
  `engagement.py` 정의 그대로).  `AA = 0` 이면 내가 그의 6 시, `AA = 180` 이면
  정면이다.  즉 **AA 가 작을수록 내가 그의 뒤에 있다.**
* 🔴 **벌점이 하나도 없다.**  상대 WEZ 안이면 그 스텝 보상이 **0 이 된다** --
  음수가 아니다.  음수를 주면 "회피" 라는 **다른 목적함수**를 같이 학습시키게
  되고, 그건 사용자가 시킨 것이 아니다 ("보상 없음").
* 보상의 단위가 **초**다 (`DT` 를 곱한다).  한 판의 return 이 곧
  **"몇 초를 옆구리~뒤에서, 그것도 상대 사거리 밖에서 잡고 있었나"** 다.
  읽는 사람이 환산할 것이 없다.

### 🔴 `AA_MAX` 를 90 도로 둔 근거 (이 실험의 핵심 설계 변수)

"어디까지가 옆구리인가" 가 답을 정한다.  90 도로 두는 이유:

1. **3/9 라인**이다.  상대의 좌우 날개를 잇는 선 -- 그 선 뒤로 넘어가면 상대는
   나를 보려고 **몸을 돌려야** 한다.  옆구리(beam)는 정확히 그 선 위다.
   "옆구리와 뒤" 를 가장 좁게 담는 경계가 90 도다.
2. **이 환경의 무기 기하와 맞물린다.**  상대의 WEZ 는 그의 기수에서 리드각
   30 도 콘이다.  `AA <= 90` 이면 나는 그 콘 밖에 **확실히** 있고, 그가 나를
   쏘려면 최소 60 도를 돌려야 한다.
3. **더 좁게 잡으면 (예: 60 도) 문제가 달라진다** -- 옆구리가 빠지고 "꼬리만"
   이 된다.  그래서 `--aa-max 60` 을 **대조군으로 따로 돌린다**.  문턱이 답을
   바꾸는지 재지 않고 하나만 돌리면 그 값이 답을 정했는지 알 수 없다.

### 🔴 거리 게이트(150~1,500 m)는 **사용자가 말하지 않은 것을 더한 것**이다

사용자 지시는 두 줄이었다 -- "옆구리랑 뒤만 보상", "상대 사거리 안이면 보상
없음".  **거리 조건은 없었다.**  더한 이유는 각도만으로는 **5 km 뒤로 도망가는
것이 만점**이 되기 때문이다 (상대가 직진이면 AA 가 영영 0 이고 선회가 필요
없다).  "잡는다" 는 말에 거리가 안 들어갈 수 없다고 판단했다.

값은 임의로 고르지 않고 **환경 자신의 `WEZ_R_MIN` / `WEZ_R_MAX`** 를 그대로
썼다.  그리고 **그 게이트가 실제로 무는지 잰다** -- `gate_dist` 열이
"AA 는 맞는데 거리 때문에 0 이 된 스텝" 의 비율이다.  거의 안 물면 있으나
마나고, 많이 물면 이것은 각도 과제가 아니라 **각도 + 거리 과제**다.

## 판 구조 -- 🔴 공짜 준비 구간을 안 넣었다

    |<---------------- t_max 초, 첫 스텝부터 보상 ---------------->|

`peak_probe` 는 준비 10 초를 공짜로 줬고, 그것이 **탐색 공간에 차원을 더해
골짜기를 여럿 만들고 답을 25~38 % 부풀렸다** (`docs/최대선회_RL.md` 7 절).
여기서는 판이 시작하는 순간부터 시계가 돈다.  실전 조건이다.

## 스폰 -- 🔴 밀도부터 재고 정한다

환경 기본 스폰(ABEAM, 609.6 m, 정면)은 머지 한 번 뒤에 둘이 갈라져 **무작위
정책에서는 WEZ 관련 보상이 한 프레임도 안 들어온다**.  그래서 여기서는
**상대 주위 모든 방위에, 거리 `U(WEZ_R_MIN, WEZ_R_MAX)`** 로 뿌린다.

* 방위를 한 바퀴 균등하게 뽑으면 `AA` 가 **0~180 에 균등**해진다 -- 즉 판의
  절반이 처음부터 보상 구역에서 시작한다.  **보상이 0 인 채로 학습이 시작되는
  일이 원천적으로 없다.**
* 대신 "돌아 들어가는 기동" 은 **앞쪽에서 출발한 판**(`AA0 > 90`)만 따로 갈라
  재야 한다.  `eval` 이 `by_aa0` 로 칸을 나눠 찍는다.
* 거리 상한을 임의값이 아니라 **환경 자신의 `WEZ_R_MAX`** 로 잡았다.

## 상대를 무엇으로 두나

`--foe dummy` 직진 (행동 4 = 목표 동결).  `--foe ace` `wvr/baselines.Ace` 의
배치판 (`combat.ace_deltas`).  🔴 **둘 다 돌려야 한다** -- 상대가 안 싸우면
"옆구리 잡기" 가 쉬운 문제가 되고, 싸우면 보상이 희박해진다.  어느 쪽이냐에
따라 나오는 기동이 다르다.

## 관측 -- 🔴 덧붙인 채널이 **하나도 없다**

앞 실험들은 전부 관측에 채널을 덧댔고(진행도·준비 위상), 그래서 본학습 정책을
같은 판에 태울 때 스택 규약이 갈렸다.  이 과제는 **공용 49 채널에 이미 다
들어 있다**:

    los_opp_fwd = 1 - 2*AA/180     (채널 4)   내가 그의 어디에 있나
    wez_opp                        (채널 15)  그가 나를 쏠 수 있나
    range                          (채널 0)

그래서 관측이 **본학습과 글자 그대로 같다** (49 x 4 = 196, `gpu/vec.py` 규약).
`runs/g0probe/last.zip` 을 **아무 변환 없이** 같은 판에 태울 수 있다.

`t_remaining` 채널이 쓰는 시계는 본학습이 학습한 **200 초**로 둔다 (판 길이와
따로).  보상이 매 스텝 적분이라 최적 행동이 시간에 안 묶이므로 이 채널이
과제를 바꾸지 않고, 남의 정책만 분포 밖으로 나가는 것을 막는다.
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
from rev_probe import Net, load_main, nose_vec, vv_angle_deg   # noqa: E402

DEG = 180.0 / math.pi
FRAME_STACK = 4
OBS_T_MAX = 200.0           # 본학습이 학습한 시계
T_MAX_S = 30.0              # 판 길이 = 보상의 지평
AA_MAX_DEG = 90.0           # 3/9 라인.  위 머리말 참고
ALT_FT = 20_000.0


# =============================================================================
# 엔진 -- 스폰만 갈아 끼운다 (교전 기하·무기 장부는 원본 그대로)
# =============================================================================

class SideEngine(C.BatchEngine):
    """근접 스폰 + 판 위상 흩기.  `step` 은 부모 그대로다.

    부모의 `info["eng"]` 에 이미 `aa` · `r` · `in_wez` 가 들어 있으므로 보상에
    필요한 것을 **새로 계산하지 않는다** -- 환경의 무기 모델과 어긋날 길이
    없다는 뜻이다.
    """

    def __init__(self, *a, stagger: bool = True,
                 r_lo: float = C.WEZ_R_MIN, r_hi: float = C.WEZ_R_MAX,
                 **kw) -> None:
        super().__init__(*a, **kw)
        self.stagger = bool(stagger)
        self.r_lo, self.r_hi = float(r_lo), float(r_hi)
        self.aa0 = torch.zeros((self.n,), device=self.device, dtype=self.dtype)

    def _spawn(self, k: int) -> torch.Tensor:
        """상대를 원점에 놓고, 나를 **그의 주위 한 바퀴**에 뿌린다.

        `b` 는 그의 기수에서 잰 **나를 보는 방위**다.  그러면 시선(나->상대)은
        `b + 180` 이므로 `AA = 180 - |b|` 가 되고, `b` 를 한 바퀴 균등하게
        뽑으면 **`AA` 가 0~180 에 균등**해진다 (머리말 "스폰" 참고).
        """
        S = torch.zeros((k, 2, C.S_DIM), device=self.device, dtype=self.dtype)
        h = torch.full((k,), self.alt_ft * C.FT, device=self.device,
                       dtype=self.dtype)
        psi_f = self._u((k,), -math.pi, math.pi)          # 상대 기수
        psi_m = self._u((k,), -math.pi, math.pi)          # 내 기수 (무관하게)
        b = self._u((k,), -math.pi, math.pi)              # 그가 나를 보는 방위
        rng = self._u((k,), self.r_lo, self.r_hi)
        v_m = self._u((k,), *self.own_speed_kt) * C.KT_TO_MS
        v_f = torch.full((k,), self.foe_speed_kt * C.KT_TO_MS,
                         device=self.device, dtype=self.dtype)
        ang = C.wrap_pi(psi_f + b)                        # 상대 -> 나 (ENU 방위)
        S[:, 0, C.IX] = torch.sin(ang) * rng
        S[:, 0, C.IY] = torch.cos(ang) * rng
        S[:, 1, C.IX] = 0.0
        S[:, 1, C.IY] = 0.0
        S[:, 0, C.IH], S[:, 1, C.IH] = h, h
        S[:, 0, C.IPSI], S[:, 1, C.IPSI] = C.wrap_pi(psi_m), C.wrap_pi(psi_f)
        S[:, 0, C.IVX] = torch.sin(psi_m) * v_m
        S[:, 0, C.IVY] = torch.cos(psi_m) * v_m
        S[:, 1, C.IVX] = torch.sin(psi_f) * v_f
        S[:, 1, C.IVY] = torch.cos(psi_f) * v_f
        return S

    def reset(self, n=None, seed=None):
        S = super().reset(n, seed)
        if self.stagger:
            # 🔴 모든 판이 t=0 에 같은 길이로 시작하면 위상이 **영영 묶인다**.
            # `docs/최대선회_RL.md` 2.1 절 -- 거기서 이터의 91 % 에 보상이 없었다.
            # 여기서는 보상이 판 전체에 깔려 있어 그 정도는 아니지만, 리셋이
            # 동시에 일어나면 이터마다 판 길이가 통째로 갈려 곡선이 톱니가 된다.
            self.n_step.copy_(torch.randint(0, max(1, self._timeout_steps),
                                            (self.n,), device=self.device,
                                            dtype=torch.int32))
            self.t.copy_(self.n_step.to(self.dtype) * C.DT)
        return S


# =============================================================================
# 환경 -- 관측 스택은 본학습(`gpu/vec.py`) 규약 그대로
# =============================================================================

class SideEnv:
    """49 x 4 = 196.  **덧붙인 채널이 없다** -- 본학습 정책이 그대로 돌아간다."""

    def __init__(self, n: int, seed: int = 0, device: str = "cuda",
                 graph: bool = True, t_max: float = T_MAX_S,
                 aa_max: float = AA_MAX_DEG, foe: str = "dummy",
                 me_ace: bool = False, stagger: bool = True,
                 obs_t_max: float = OBS_T_MAX,
                 r_lo: float = C.WEZ_R_MIN, r_hi: float = C.WEZ_R_MAX):
        self.n, self.device = int(n), torch.device(device)
        self.aa_max = float(aa_max)
        self.t_max = float(t_max)
        self.foe_kind = foe
        self.eng = SideEngine(self.n, device=device, seed=seed, t_max=t_max,
                              flat_damage=0.0, auto_reset=True,
                              stagger=stagger, r_lo=r_lo, r_hi=r_hi,
                              alt_ft=ALT_FT)
        self.obs = GO.BatchState(self.n, dt=C.DT, t_max=obs_t_max, device=device)
        self.dim = GO.DIM
        self.obs_dim = self.dim * FRAME_STACK
        self.stack = torch.zeros(self.n, self.obs_dim, device=self.device)
        self._tmp = torch.zeros(self.n, self.obs_dim - self.dim,
                                device=self.device)
        self.acts = torch.zeros(self.n, 2, device=self.device, dtype=torch.int64)
        self.acts[:, 1] = 4                     # 더미 = 목표 동결
        self.graph = bool(graph) and self.device.type == "cuda"
        if self.graph:
            # `mix_ace` 로 떠 두면 ace 좌석이 **그래프 안에서** 계산된다.
            # 밖에서 `ace_deltas` 를 부르면 커널 실행 대기만으로 스텝당 2.4 ms.
            self.eng.enable_graph(mode="mix_ace")
            self.eng.ace_mask[:, 1] = (foe == "ace")
            self.eng.ace_mask[:, 0] = bool(me_ace)
        self._me_ace, self._foe_ace = bool(me_ace), (foe == "ace")
        # --- 판 단위 누적 --------------------------------------------------
        self.held = torch.zeros(self.n, device=self.device)    # 잡고 있은 시간 [s]
        self.first = torch.full((self.n,), -1.0, device=self.device)
        self.aa0 = torch.zeros(self.n, device=self.device)     # 판 시작 AA
        self.rmin = torch.full((self.n,), 1e9, device=self.device)
        self.hit_wez = torch.zeros(self.n, device=self.device)  # 내가 맞을 뻔한 [s]
        self.my_wez = torch.zeros(self.n, device=self.device)   # 내가 쏠 수 있던 [s]

    # --- 스택 (`gpu/vec.py` 규약: 새 프레임이 뒤, done 에 앞 프레임 0) -------
    def _push(self, o, done):
        d = self.dim
        self._tmp.copy_(self.stack[:, d:])
        if done is not None:
            self._tmp.mul_((~done).to(self._tmp.dtype).unsqueeze(1))
        self.stack[:, :-d].copy_(self._tmp)
        self.stack[:, -d:].copy_(o)

    def reset(self):
        S = self.eng.reset()
        self.obs.reset()
        self.stack.zero_()
        self._push(self.obs(S), None)
        self.held.zero_(); self.first.fill_(-1.0); self.rmin.fill_(1e9)
        self.hit_wez.zero_(); self.my_wez.zero_()
        self.aa0.copy_(self.eng.current_eng()["aa"][:, 0] * DEG)
        return self.stack

    @torch.no_grad()
    def step(self, a: torch.Tensor):
        self.obs.note_action(a)
        self.acts[:, 0] = a
        if self.graph:
            S, info = self.eng.step_graph(self.acts)
        else:
            acts = self.acts
            if self._me_ace or self._foe_ace:
                # 그래프 밖일 때만 여기로 온다 (`replay` 모드).  `mix_ace` 가
                # 그래프 안에서 하는 것과 같은 식이다.
                d = C.ace_deltas(self.eng.S)
                raw = torch.stack(self.eng._deltas(self.acts), -1)
                m = torch.zeros(self.n, 2, 1, dtype=torch.bool,
                                device=self.device)
                m[:, 0] = self._me_ace
                m[:, 1] = self._foe_ace
                acts = torch.where(m, d.to(raw.dtype), raw)
            S, info = self.eng.step(None, acts)
        e = info["eng"]
        done = info["done"]
        aa = e["aa"][:, 0] * DEG            # 상대 기수와 시선의 각.  0 = 내가 6시
        rng = e["r"][:, 0]
        his = e["in_wez"][:, 1]             # 🔴 상대가 나를 쏠 수 있나
        mine = e["in_wez"][:, 0]
        ang_ok = aa <= self.aa_max
        r_ok = (rng >= C.WEZ_R_MIN) & (rng <= C.WEZ_R_MAX)
        zone = ang_ok & r_ok
        good = zone & ~his                  # 보상이 붙는 자리
        info["aa"] = aa
        info["rng"] = rng
        info["ang_ok"] = ang_ok
        info["zone"] = zone
        info["good"] = good
        info["his_wez"] = his
        info["my_wez"] = mine
        # 게이트가 무는 양 -- 각도는 맞는데 무엇이 0 으로 만들었나
        info["gate_dist"] = ang_ok & ~r_ok
        info["gate_wez"] = zone & his
        # --- 판 단위 누적 ---------------------------------------------------
        self.held.add_(good.to(self.held.dtype) * C.DT)
        self.hit_wez.add_(his.to(self.held.dtype) * C.DT)
        self.my_wez.add_(mine.to(self.held.dtype) * C.DT)
        self.rmin.copy_(torch.minimum(self.rmin, rng))
        t_run = info["t"]
        self.first.copy_(torch.where((self.first < 0) & good, t_run, self.first))
        info["held"] = self.held.clone()
        info["first"] = self.first.clone()
        info["aa0"] = self.aa0.clone()
        info["rmin"] = self.rmin.clone()
        info["hit_wez"] = self.hit_wez.clone()
        info["mine_wez"] = self.my_wez.clone()
        k = (~done).to(self.held.dtype)
        self.held.mul_(k); self.hit_wez.mul_(k); self.my_wez.mul_(k)
        self.first.copy_(torch.where(done, torch.full_like(self.first, -1.0),
                                     self.first))
        self.rmin.copy_(torch.where(done, torch.full_like(self.rmin, 1e9),
                                    self.rmin))
        self.obs.reset(done)
        self._push(self.obs(S), done)
        # 새 판의 시작 AA.  🔴 `look_batch` 를 다시 부르지 않는다 -- 그것 하나가
        # 스텝마다 커널 수십 개라 CUDA 그래프의 이득을 그대로 까먹는다.
        #
        # 🔴 **부호를 조심해라 -- 여기서 한 번 틀렸다.**  관측 채널 4
        # (`los_opp_fwd`) 는 `1 - 2*ata_opp/180` 인데, `gpu/obs.py` 의
        # `ata_opp` 는 **상대 기수에서 (상대->나) 를 본 각**이라
        # `combat.look_batch` 의 `aa` 와 **서로 여각(180 - aa)** 이다.
        # 그냥 `(1 - ch)*90` 으로 되돌리면 앞뒤가 뒤집힌 값이 나온다
        # (처음에 그렇게 써서 "정면에서 출발한 판이 제일 잘한다" 는 가짜
        # 표가 나왔다).  실측으로 확인한 관계는 `aa = (1 + ch) * 90` 이다.
        self.aa0.copy_(torch.where(done, (1.0 + self.stack[:, -self.dim + 4])
                                   * 90.0, self.aa0))
        return self.stack, info

    # --- 진단 ---------------------------------------------------------------
    def diag(self, info):
        """(속도 kt, 고도 ft, |뱅크| deg, 스로틀, nz g, 선회율 deg/s)"""
        Sf = info["S_final"]
        v = Sf[:, 0, 6:9]
        sp = v.norm(dim=-1) / C.KT_TO_MS
        dyn = self.eng.dyn
        thr = dyn.ap_cmd[0::2, 3] if hasattr(dyn, "ap_cmd") else torch.zeros_like(sp)
        nz = (dyn.n_pilot[0::2, 2].abs() if hasattr(dyn, "n_pilot")
              else torch.zeros_like(sp))
        return (sp, Sf[:, 0, C.IH] / C.FT, Sf[:, 0, C.IPHI].abs() * DEG,
                thr.clone(), nz.clone())


# =============================================================================
# 정책
# =============================================================================

def build_policy(args, env, device):
    kind = args.policy
    if kind in ("random", "ace"):
        return None, ("무작위" if kind == "random" else "ace 봇")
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


def make_env(args, n, seed, graph=True, stagger=True, me_ace=False):
    return SideEnv(n, seed=seed, device=args.device, graph=graph,
                   t_max=args.t_max, aa_max=args.aa_max, foe=args.foe,
                   me_ace=me_ace, stagger=stagger)


# =============================================================================
# 밀도 -- 🔴 학습 전에 먼저 잰다
# =============================================================================

@torch.no_grad()
def density(args):
    """무작위 정책에서 **스텝의 몇 %** 에 0 아닌 보상이 들어오나.

    "판의 몇 %" 가 아니라 **스텝의 몇 %** 로 잰다.  그리고 게이트 둘이 각각
    얼마나 무는지 따로 찍는다 -- 거리 게이트가 거의 안 물면 있으나 마나고,
    많이 물면 이것은 각도 과제가 아니라 각도 + 거리 과제다.
    """
    dev = args.device
    out = {}
    for foe in ("dummy", "ace"):
        args.foe = foe
        env = make_env(args, args.envs, seed=args.seed + 3, graph=not args.no_graph)
        o = env.reset()
        steps = int(args.eval_s * C.DECISION_HZ)
        acc = {k: torch.zeros((), device=dev) for k in
               ("n", "ang", "zone", "good", "gdist", "gwez", "his", "mine")}
        for _t in range(steps):
            a = torch.randint(0, C.ACTION_N, (args.envs,), device=dev)
            o, info = env.step(a)
            acc["n"] += float(args.envs)
            for k, key in (("ang", "ang_ok"), ("zone", "zone"), ("good", "good"),
                           ("gdist", "gate_dist"), ("gwez", "gate_wez"),
                           ("his", "his_wez"), ("mine", "my_wez")):
                acc[k] += info[key].sum()
        n = max(1.0, float(acc["n"]))
        out[foe] = {k: round(float(acc[k]) / n, 5) for k in
                    ("ang", "zone", "good", "gdist", "gwez", "his", "mine")}
        out[foe]["steps"] = int(n)
        print(f"[{foe}] AA<=%.0f %.3f  +거리 %.3f  +WEZ밖(=보상) %.3f   "
              "거리게이트가 문 비율 %.3f  WEZ게이트가 문 비율 %.3f   "
              "상대WEZ안 %.3f  내WEZ안 %.3f"
              % (args.aa_max, out[foe]["ang"], out[foe]["zone"],
                 out[foe]["good"], out[foe]["gdist"], out[foe]["gwez"],
                 out[foe]["his"], out[foe]["mine"]), flush=True)
        del env
        torch.cuda.empty_cache()
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(dict(aa_max=args.aa_max, t_max=args.t_max, rows=out), f,
                  ensure_ascii=False, indent=1)
    print("->", args.out)
    return 0


# =============================================================================
# 학습
# =============================================================================

def _lab_dir(name):
    d = os.path.join("runs", "labs", name)
    os.makedirs(os.path.join(d, "replays"), exist_ok=True)
    return d


def train(args):
    dev = args.device
    torch.manual_seed(args.seed)
    env = make_env(args, args.envs, seed=args.seed, graph=not args.no_graph)
    net = Net(env.obs_dim, C.ACTION_N).to(dev)   # 🔴 from scratch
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
    lab = _lab_dir(args.lab) if args.lab else None
    if lab:
        _write_run_json(lab, args, env, pid=os.getpid())
        prog = open(os.path.join(lab, "progress.json"), "a", encoding="utf-8")
    else:
        prog = None
    log, t0 = [], time.time()
    total = 0
    for it in range(args.iters):
        frac = min(1.0, it / max(1, int(args.iters * args.ent_decay_frac)))
        h_tgt = args.ent_hi + (args.ent_lo - args.ent_hi) * frac
        acc = {k: torch.zeros((), device=dev) for k in
               ("ang", "zone", "good", "gdist", "gwez", "his", "mine",
                "aa", "rng", "v", "bank", "thr", "nz", "n",
                "held", "n_ep", "hit", "aa0", "reach")}
        with torch.no_grad():
            for t in range(T):
                ob[t] = o
                logit, val = net(o)
                d = torch.distributions.Categorical(logits=logit)
                a = d.sample()
                ac[t], lp[t], vl[t] = a, d.log_prob(a), val
                o, info = env.step(a)
                # 🔴 보상은 **초** 다.  벌점 없음 -- 나머지는 정확히 0.
                rw[t] = info["good"].to(rw.dtype) * C.DT
                dn[t] = info["done"].to(rw.dtype)
                sp, hh, ph, th, nz = env.diag(info)
                f = info["done"].to(rw.dtype)
                acc["n"] += float(N)
                for k, key in (("ang", "ang_ok"), ("zone", "zone"),
                               ("good", "good"), ("gdist", "gate_dist"),
                               ("gwez", "gate_wez"), ("his", "his_wez"),
                               ("mine", "my_wez")):
                    acc[k] += info[key].sum()
                acc["aa"] += info["aa"].sum()
                acc["rng"] += info["rng"].clamp_max(20000.0).sum()
                acc["v"] += sp.sum(); acc["bank"] += ph.sum()
                acc["thr"] += th.sum(); acc["nz"] += nz.sum()
                acc["held"] += (info["held"] * f).sum()
                acc["hit"] += (info["hit_wez"] * f).sum()
                acc["reach"] += ((info["first"] >= 0).to(rw.dtype) * f).sum()
                acc["aa0"] += (info["aa0"] * f).sum()
                acc["n_ep"] += f.sum()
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
        ent_run, kl_run, vl_run, nb = 0.0, 0.0, 0.0, 0
        for _ep in range(args.epochs):
            for s in range(0, b_ob.shape[0], args.batch):
                j = idx_all[s:s + args.batch]
                logit, v = net(b_ob[j])
                d = torch.distributions.Categorical(logits=logit)
                ent = d.entropy().mean()
                dlp = d.log_prob(b_ac[j]) - b_lp[j]
                ratio = dlp.exp()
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
                ent_run += float(ent.detach())
                kl_run += float(((ratio - 1) - dlp).mean().detach())
                vl_run += float(vloss.detach())
                nb += 1
        H = ent_run / max(1, nb)
        ent_coef = float(min(0.5, max(1e-5,
                        ent_coef * math.exp(args.ent_gain * (h_tgt - H)))))
        n = max(1.0, float(acc["n"]))
        ne = max(1.0, float(acc["n_ep"]))
        total += T * N
        with torch.no_grad():
            ev = 1.0 - float(((b_rt - vl.reshape(-1)) ** 2).mean()
                             / b_rt.var().clamp_min(1e-8))
        row = dict(it=it,
                   # 🔴 **밀도** -- "배웠다/못 배웠다" 를 이것과 같이 읽어라
                   dens=float(acc["good"]) / n,
                   ang=float(acc["ang"]) / n, zone=float(acc["zone"]) / n,
                   gate_dist=float(acc["gdist"]) / n,
                   gate_wez=float(acc["gwez"]) / n,
                   his_wez=float(acc["his"]) / n, my_wez=float(acc["mine"]) / n,
                   held=float(acc["held"]) / ne, reach=float(acc["reach"]) / ne,
                   hit=float(acc["hit"]) / ne, aa0=float(acc["aa0"]) / ne,
                   aa=float(acc["aa"]) / n, rng=float(acc["rng"]) / n,
                   v=float(acc["v"]) / n, bank=float(acc["bank"]) / n,
                   thr=float(acc["thr"]) / n, nz=float(acc["nz"]) / n,
                   n_ep=float(acc["n_ep"]), H=H, h_tgt=h_tgt, ec=ent_coef,
                   sec=time.time() - t0)
        log.append(row)
        if prog:
            # 🔴 뷰어가 그리는 것은 **SB3 키 이름**뿐이다.  안 잰 칸은 넣지 않는다
            # (0 을 넣으면 화면이 "쟀는데 0 이었다" 로 그린다).
            prog.write(json.dumps({
                "time/total_timesteps": total, "time/iterations": it,
                "time/fps": total / max(1e-6, time.time() - t0),
                "rollout/ep_rew_mean": row["held"],
                "rollout/ep_len_mean": args.t_max * C.DECISION_HZ,
                "rollout/n_ep": row["n_ep"],
                "train/entropy_true": H, "train/ent_coef": ent_coef,
                "train/approx_kl": kl_run / max(1, nb),
                "train/value_loss": vl_run / max(1, nb),
                "train/explained_variance": ev,
                # 아래는 lab 전용 -- 뷰어가 "not charted" 로 이름만 적는다
                "dens": row["dens"], "gate_dist": row["gate_dist"],
                "gate_wez": row["gate_wez"], "reach": row["reach"],
                "his_wez": row["his_wez"], "aa": row["aa"],
                "rng": row["rng"], "bank": row["bank"], "v": row["v"],
            }) + "\n")
            prog.flush()
        print(f"it {it:3d} held {row['held']:5.2f}s/{args.t_max:.0f}  "
              f"reach {row['reach']:.2f}  dens {row['dens']:.3f}  "
              f"(ang {row['ang']:.3f} zone {row['zone']:.3f} "
              f"gd {row['gate_dist']:.3f} gw {row['gate_wez']:.3f})  "
              f"aa {row['aa']:5.1f}  R {row['rng']:6.0f}  "
              f"his {row['his_wez']:.3f}  v {row['v']:5.1f} bank {row['bank']:4.1f} "
              f"nz {row['nz']:4.2f}  H {H:.3f}/{h_tgt:.2f}  {row['sec']:.0f}s",
              flush=True)
        if it % 10 == 0 or it == args.iters - 1:
            torch.save(net.state_dict(), args.out_ckpt)
            with open(args.out, "w", encoding="utf-8") as f:
                json.dump(log, f)
    torch.save(net.state_dict(), args.out_ckpt)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(log, f)
    if prog:
        prog.close()
        _write_run_json(lab, args, env, pid=None)     # "stopped" 배지로
    return 0


def _write_run_json(lab, args, env, pid=None):
    d = dict(seed=args.seed, obs_dim=env.obs_dim, n_obs=GO.DIM,
             n_steps=args.n_steps, n_runners=args.envs,
             policy="MLP[256,256] tanh x4 frame stack (gpu/side_probe.py)",
             wez_cone_deg=C.WEZ_CONE_DEG, wez_r_min=C.WEZ_R_MIN,
             wez_r_max=C.WEZ_R_MAX, track_lock=C.TRACK_LOCK_S,
             lab=dict(task="옆구리~뒤 점유 (side_probe)", aa_max=args.aa_max,
                      t_max=args.t_max, foe=args.foe, iters=args.iters,
                      gamma=args.gamma, ent_hi=args.ent_hi, ent_lo=args.ent_lo,
                      reward="DT * [AA<=aa_max] * [150<=R<=1500] * [상대 WEZ 밖]",
                      note="벌점 없음.  공짜 준비 구간 없음.  from scratch."))
    if pid is not None:
        d["pid"] = int(pid)
    with open(os.path.join(lab, "run.json"), "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=1)


# =============================================================================
# 평가 -- 같은 판, 같은 자
# =============================================================================

@torch.no_grad()
def evaluate(args):
    dev = args.device
    env = make_env(args, args.envs, seed=args.seed + 77,
                   graph=not args.no_graph, me_ace=(args.policy == "ace"))
    act, name = build_policy(args, env, dev)
    o = env.reset()
    steps = int(args.eval_s * C.DECISION_HZ)
    ep = {k: [] for k in ("held", "first", "aa0", "rmin", "hit", "mine")}
    fr = {k: [] for k in ("aa", "rng", "bank", "v", "nz", "good")}
    accs = {k: torch.zeros((), device=dev) for k in
            ("n", "ang", "zone", "good", "gdist", "gwez", "his", "mine")}
    ready = torch.zeros(args.envs, device=dev, dtype=torch.bool)
    for t in range(steps):
        if act is None:
            a = torch.randint(0, C.ACTION_N, (args.envs,), device=dev)
        else:
            a = act(o)
        o, info = env.step(a)
        accs["n"] += float(args.envs)
        for k, key in (("ang", "ang_ok"), ("zone", "zone"), ("good", "good"),
                       ("gdist", "gate_dist"), ("gwez", "gate_wez"),
                       ("his", "his_wez"), ("mine", "my_wez")):
            accs[k] += info[key].sum()
        if t % 5 == 0:
            sp, hh, ph, th, nz = env.diag(info)
            for k, v_ in (("aa", info["aa"]), ("rng", info["rng"]),
                          ("bank", ph), ("v", sp), ("nz", nz),
                          ("good", info["good"].float())):
                fr[k].append(v_.cpu())
        # 🔴 위상을 흩어 놨으므로 각 판의 첫 에피소드는 **도중에 시작한 토막**이다.
        # 한 번 끝난 뒤의 판만 거둔다 (`peak_probe.evaluate` 와 같은 함정).
        keep = info["done"] & ready
        if bool(keep.any()):
            ep["held"].append(info["held"][keep].cpu())
            ep["first"].append(info["first"][keep].cpu())
            ep["aa0"].append(info["aa0"][keep].cpu())
            ep["rmin"].append(info["rmin"][keep].cpu())
            ep["hit"].append(info["hit_wez"][keep].cpu())
            ep["mine"].append(info["mine_wez"][keep].cpu())
        ready |= info["done"]
    E = {k: (torch.cat(v) if v else torch.zeros(0)) for k, v in ep.items()}
    F = {k: (torch.cat(v) if v else torch.zeros(0)) for k, v in fr.items()}

    def q(x, p):
        return round(float(torch.quantile(x.float(), p)), 3) if x.numel() else None

    n = max(1.0, float(accs["n"]))
    held = E["held"]
    first = E["first"]
    res = dict(policy=name, foe=args.foe, aa_max=args.aa_max, t_max=args.t_max,
               n_ep=int(held.numel()),
               held_s=dict(mean=round(float(held.mean()), 3) if held.numel() else None,
                           p50=q(held, .5), p90=q(held, .9),
                           max=round(float(held.max()), 3) if held.numel() else None),
               held_frac=round(float(held.mean()) / args.t_max, 4)
               if held.numel() else None,
               reach_rate=round(float((first >= 0).float().mean()), 4)
               if first.numel() else None,
               t_first=dict(p10=q(first[first >= 0], .1),
                            p50=q(first[first >= 0], .5),
                            p90=q(first[first >= 0], .9)),
               his_wez_s=dict(p50=q(E["hit"], .5),
                              mean=round(float(E["hit"].mean()), 3)
                              if E["hit"].numel() else None),
               my_wez_s=dict(p50=q(E["mine"], .5),
                             mean=round(float(E["mine"].mean()), 3)
                             if E["mine"].numel() else None),
               r_min=dict(p10=q(E["rmin"], .1), p50=q(E["rmin"], .5)),
               density={k: round(float(accs[k]) / n, 5) for k in
                        ("ang", "zone", "good", "gdist", "gwez", "his", "mine")},
               frame=dict(aa_p50=q(F["aa"], .5), aa_p10=q(F["aa"], .1),
                          rng_p50=q(F["rng"], .5), bank_p50=q(F["bank"], .5),
                          v_p50=q(F["v"], .5), nz_p50=q(F["nz"], .5)))
    # 보상 자리에서 무엇을 하고 있나
    if F["good"].numel():
        m = F["good"] > 0.5
        res["at_good"] = {k: q(F[k][m], .5) for k in ("aa", "rng", "bank", "v", "nz")}
        res["at_good"]["n"] = int(m.sum())
    # 🔴 "돌아 들어가는 기동" 은 **앞쪽에서 출발한 판**만 봐야 한다
    if E["aa0"].numel():
        res["by_aa0"] = []
        for lo, hi in ((0, 45), (45, 90), (90, 135), (135, 180)):
            m = (E["aa0"] >= lo) & (E["aa0"] < hi)
            res["by_aa0"].append(dict(
                aa0=f"{lo}-{hi}", n=int(m.sum()),
                held=round(float(held[m].mean()), 3) if int(m.sum()) else None,
                reach=round(float((first[m] >= 0).float().mean()), 4)
                if int(m.sum()) else None,
                t_first=q(first[m][first[m] >= 0], .5) if int(m.sum()) else None))
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print(json.dumps(res, indent=1, ensure_ascii=False))
    return 0


# =============================================================================
# 궤적 -- 🔴 labs 규약대로 판 기록 + 리플레이를 남긴다 (뷰어 재생 탭)
# =============================================================================

@torch.no_grad()
def replay(args):
    sys.path.insert(0, os.path.dirname(_HERE))
    import my_runlog as RL          # noqa: E402

    dev = args.device
    n = int(args.replays)
    # 🔴 궤적은 판 하나를 처음부터 끝까지 봐야 하므로 **위상을 흩으면 안 된다**.
    env = make_env(args, n, seed=args.seed + 5, graph=False, stagger=False,
                   me_ace=(args.policy == "ace"))
    act, name = build_policy(args, env, dev)
    o = env.reset()
    steps = int(round(args.t_max * C.DECISION_HZ))
    lab = _lab_dir(args.lab)
    # 대조군 정책을 같은 판에 태워 따로 남길 때는 `run.json` 이 없다.  없으면
    # 뷰어가 WEZ 콘을 못 그리고 기준선도 안 긋는다 -- 하나 떨궈 준다 (`pid` 는
    # 넣지 않는다.  한 번에 끝나는 산출물이 "학습 중" 으로 보이면 안 된다).
    if not os.path.exists(os.path.join(lab, "run.json")):
        _write_run_json(lab, args, env, pid=None)
    frames = [[] for _ in range(n)]
    dyn = env.eng.dyn
    has_ap = hasattr(dyn, "ap_cmd")
    for t in range(steps):
        if act is None:
            a = torch.randint(0, C.ACTION_N, (n,), device=dev)
        else:
            a = act(o)
        o, info = env.step(a)
        Sf = info["S_final"].cpu()
        e = info["eng"]
        ap = (dyn.ap_cmd.view(n, 2, 4).cpu() if has_ap else None)
        dh, dv = C.decode_action(a)
        dh, dv = dh.cpu(), dv.cpu()
        ac = a.cpu()
        iw = e["in_wez"].cpu()
        tr = info["track"].cpu()
        hp = info["health"].cpu()
        tt = float(info["t"][0])
        for i in range(n):
            s0, s1 = Sf[i, 0], Sf[i, 1]
            row = [round(tt, 3),
                   round(float(s0[C.IX]), 2), round(float(s0[C.IY]), 2),
                   round(float(s0[C.IH]), 2), round(float(s0[C.IPHI]), 4),
                   round(float(s0[C.ITHETA]), 4), round(float(s0[C.IPSI]), 4),
                   round(float(s1[C.IX]), 2), round(float(s1[C.IY]), 2),
                   round(float(s1[C.IH]), 2), round(float(s1[C.IPHI]), 4),
                   round(float(s1[C.ITHETA]), 4), round(float(s1[C.IPSI]), 4),
                   round(float(hp[i, 0]), 3), round(float(hp[i, 1]), 3),
                   bool(iw[i, 0]), bool(iw[i, 1]), round(float(tr[i, 0]), 2),
                   int(ac[i]), float(dh[i]), float(dv[i]), None, None, None]
            if ap is not None:
                row += [round(float(ap[i, 0, k]), 4) for k in range(4)]
                row += [round(float(ap[i, 1, k]), 4) for k in range(4)]
            else:
                row += [None] * 8
            assert len(row) == len(RL.FRAME_COLS), (len(row), len(RL.FRAME_COLS))
            frames[i].append(row)
    logr = RL.RunLog(lab, worker=0, keep=max(8, n + 2))
    held = info["held"].cpu()
    aa0 = info["aa0"].cpu()
    rmin = info["rmin"].cpu()
    first = info["first"].cpu()
    hit = info["hit_wez"].cpu()
    for i in range(n):
        logr.episode(dict(step=0, steps=steps, t=round(args.t_max, 2),
                          outcome="timeout", won=bool(float(held[i]) > 0),
                          opponent=args.foe, own_health=1.0, opp_health=1.0,
                          wez_time=round(float(info["mine_wez"][i]), 2),
                          first_wez=None,
                          longest_track=0.0,
                          min_range=round(float(rmin[i]), 1),
                          reward=round(float(held[i]), 3),
                          held_s=round(float(held[i]), 3),
                          aa0_deg=round(float(aa0[i]), 1),
                          t_first=(None if float(first[i]) < 0
                                   else round(float(first[i]), 2)),
                          his_wez_s=round(float(hit[i]), 2),
                          policy=name),
                     frames[i])
    logr.close()
    print(f"-> {lab}  판 {n} 개, 정책 {name}, 상대 {args.foe}")
    for i in range(n):
        print("  ep %d  AA0 %5.1f도  잡은시간 %5.2f s  첫도달 %s  상대WEZ %4.2f s"
              % (i, float(aa0[i]), float(held[i]),
                 ("-" if float(first[i]) < 0 else "%.2f s" % float(first[i])),
                 float(hit[i])))
    return 0


# =============================================================================
# 그림 -- 라벨은 영문 (한글 폰트 회피, `gpu/rev_probe_plot.py` 와 같은 규칙)
# =============================================================================

def _aa_and_range(fr, cols):
    """32 칸 리플레이 프레임에서 `AA` [deg] 와 거리 [m] 를 되살린다.

    🔴 **환경의 정의를 그대로 쓴다** (`combat.look_batch`): 상대 기수벡터는
    `(sin psi, cos psi, sin theta)` 이고 **단위벡터가 아니다**.  "진짜 기수벡터"
    로 바로잡으면 그림이 판정과 어긋난다 (`docs/관측_구현.md`).
    """
    i = {c: k for k, c in enumerate(cols)}
    aa, rr = [], []
    for f in fr:
        dx = f[i["opp_x"]] - f[i["own_x"]]
        dy = f[i["opp_y"]] - f[i["own_y"]]
        dz = f[i["opp_h"]] - f[i["own_h"]]
        r = math.sqrt(dx * dx + dy * dy + dz * dz)
        ps, th = f[i["opp_psi"]], f[i["opp_theta"]]
        fx, fy, fz = math.sin(ps), math.cos(ps), math.sin(th)
        fn = math.sqrt(fx * fx + fy * fy + fz * fz) or 1e-6
        c = max(-1.0, min(1.0, (dx * fx + dy * fy + dz * fz) / (max(r, 1e-6) * fn)))
        aa.append(math.degrees(math.acos(c)))
        rr.append(r)
    return aa, rr


def plot(args):
    import glob
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if args.kind == "traj":
        lab = _lab_dir(args.lab)
        files = sorted(glob.glob(os.path.join(lab, "replays", "ep_*.json")))
        files = files[:args.replays]
        n = len(files)
        fig, ax = plt.subplots(2, n, figsize=(3.6 * n, 7.2), squeeze=False)
        for k, p in enumerate(files):
            with open(p, encoding="utf-8") as f:
                d = json.load(f)
            cols, fr, meta = d["cols"], d["frames"], d["meta"]
            i = {c: j for j, c in enumerate(cols)}
            aa, rr = _aa_and_range(fr, cols)
            ox = [f[i["own_x"]] / 1000.0 for f in fr]
            oy = [f[i["own_y"]] / 1000.0 for f in fr]
            px = [f[i["opp_x"]] / 1000.0 for f in fr]
            py = [f[i["opp_y"]] / 1000.0 for f in fr]
            t = [f[i["t"]] for f in fr]
            good = [(a <= args.aa_max and C.WEZ_R_MIN <= r <= C.WEZ_R_MAX)
                    for a, r in zip(aa, rr)]
            a0 = ax[0][k]
            a0.plot(px, py, "-", color="#d44", lw=1.2, label="opponent")
            a0.plot(ox, oy, "-", color="#bbb", lw=1.0)
            gx = [x for x, g in zip(ox, good) if g]
            gy = [y for y, g in zip(oy, good) if g]
            a0.plot(gx, gy, ".", color="#2a7", ms=2.5, label="reward on")
            a0.plot(ox[0], oy[0], "o", color="#37c", ms=5)
            a0.plot(px[0], py[0], "s", color="#d44", ms=5)
            a0.set_aspect("equal")
            a0.grid(alpha=.25)
            a0.set_title("AA0 %.0f deg | held %.1f s"
                         % (meta.get("aa0_deg", float("nan")),
                            meta.get("held_s", float("nan"))), fontsize=9)
            if k == 0:
                a0.set_ylabel("north [km]")
                a0.legend(fontsize=7, loc="best")
            a0.set_xlabel("east [km]")
            a1 = ax[1][k]
            a1.plot(t, aa, color="#37c", lw=1.1)
            a1.axhline(args.aa_max, color="#2a7", ls="--", lw=1)
            a1.set_ylim(0, 180); a1.set_ylabel("AA [deg]" if k == 0 else "")
            a1.set_xlabel("t [s]"); a1.grid(alpha=.25)
            a2 = a1.twinx()
            a2.plot(t, [r / 1000.0 for r in rr], color="#c8a", lw=1.0)
            a2.axhline(C.WEZ_R_MAX / 1000.0, color="#c8a", ls=":", lw=1)
            a2.set_ylim(0, 6)
            if k == n - 1:
                a2.set_ylabel("range [km] (pink)")
        fig.suptitle("side_probe: %s  (AA<=%.0f deg, R in [%.0f,%.0f] m, "
                     "not in his WEZ)" % (args.lab, args.aa_max,
                                          C.WEZ_R_MIN, C.WEZ_R_MAX))
        fig.tight_layout()
        fig.savefig(args.out, dpi=130)
        print("->", args.out)
        return 0

    if args.kind == "cmp":
        # 🔴 **같은 스폰에 정책을 갈아 태운 판**을 나란히.  `replay` 를 같은
        # `--seed` 로 부르면 판 여섯 개가 글자 그대로 같은 초기조건이라,
        # 갈리는 것은 정책뿐이다.  `name=<lab 이름>` 을 여럿 준다.
        specs = [s.partition("=") for s in args.series]
        fig, ax = plt.subplots(2, len(specs), figsize=(4.0 * len(specs), 7.4),
                               squeeze=False)
        for k, (name, _, labname) in enumerate(specs):
            files = sorted(glob.glob(os.path.join("runs", "labs", labname,
                                                  "replays", "ep_*.json")))
            p = [f for f in files if "_%05d_" % args.ep in f][0]
            with open(p, encoding="utf-8") as f:
                d = json.load(f)
            cols, fr, meta = d["cols"], d["frames"], d["meta"]
            i = {c: j for j, c in enumerate(cols)}
            aa, rr = _aa_and_range(fr, cols)
            ox = [f[i["own_x"]] / 1000.0 for f in fr]
            oy = [f[i["own_y"]] / 1000.0 for f in fr]
            px = [f[i["opp_x"]] / 1000.0 for f in fr]
            py = [f[i["opp_y"]] / 1000.0 for f in fr]
            t = [f[i["t"]] for f in fr]
            good = [(a <= args.aa_max and C.WEZ_R_MIN <= r <= C.WEZ_R_MAX)
                    for a, r in zip(aa, rr)]
            hw = [bool(f[i["opp_in_wez"]]) for f in fr]
            a0 = ax[0][k]
            a0.plot(px, py, "-", color="#d44", lw=1.3, label="opponent (ace)")
            a0.plot(ox, oy, "-", color="#bbb", lw=1.1, label="policy")
            a0.plot([x for x, g in zip(ox, good) if g],
                    [y for y, g in zip(oy, good) if g], ".", color="#2a7",
                    ms=3.0, label="reward on")
            a0.plot([x for x, g in zip(ox, hw) if g],
                    [y for y, g in zip(oy, hw) if g], ".", color="#f80",
                    ms=3.0, label="he can shoot me")
            a0.plot(ox[0], oy[0], "o", color="#37c", ms=6)
            a0.plot(px[0], py[0], "s", color="#d44", ms=6)
            a0.set_aspect("equal"); a0.grid(alpha=.25)
            a0.set_title("%s\nheld %.1f s | in his WEZ %.1f s"
                         % (name, meta.get("held_s", 0.0),
                            meta.get("his_wez_s", 0.0)), fontsize=9)
            a0.set_xlabel("east [km]")
            if k == 0:
                a0.set_ylabel("north [km]"); a0.legend(fontsize=7)
            a1 = ax[1][k]
            a1.plot(t, aa, color="#37c", lw=1.2)
            a1.axhline(args.aa_max, color="#2a7", ls="--", lw=1)
            a1.set_ylim(0, 180); a1.set_xlabel("t [s]"); a1.grid(alpha=.25)
            if k == 0:
                a1.set_ylabel("AA [deg]  (0 = his six)")
            a2 = a1.twinx()
            a2.plot(t, [r / 1000.0 for r in rr], color="#c8a", lw=1.0)
            a2.axhline(C.WEZ_R_MAX / 1000.0, color="#c8a", ls=":", lw=1)
            a2.set_ylim(0, 6)
            if k == len(specs) - 1:
                a2.set_ylabel("range [km] (pink)")
        fig.suptitle("same spawn (AA0 %.0f deg), three policies vs the ace bot"
                     % json.load(open(p, encoding="utf-8"))["meta"]
                     .get("aa0_deg", 0.0))
        fig.tight_layout()
        fig.savefig(args.out, dpi=130)
        print("->", args.out)
        return 0

    if args.kind == "curve":
        # `name=path.json` 을 여럿
        fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
        cols = ["#2a7", "#d44", "#37c", "#c8a", "#888"]
        for c, spec in enumerate(args.series):
            name, _, path = spec.partition("=")
            with open(path, encoding="utf-8") as f:
                rows = json.load(f)
            it = [r["it"] for r in rows]
            for j, key in enumerate(("held", "dens", "rng")):
                ax[j].plot(it, [r[key] for r in rows], color=cols[c % 5],
                           lw=1.2, label=name)
        # 🔴 왼쪽 끝을 **회색으로 덮는다.**  판 위상을 흩어 놔서 그 구간에
        # 끝나는 판이 토막이다 -- 표시가 없으면 다음 사람이 그 기울기를
        # 학습으로 읽는다 (경고문보다 그림이 세다).
        warm = math.ceil(args.t_max * C.DECISION_HZ / args.n_steps)
        for j, (ttl, yl) in enumerate((
                ("return = seconds held / 30 s episode", "held [s]"),
                ("reward density (fraction of STEPS)", "nonzero-reward frac"),
                ("mean range to opponent", "range [m]"))):
            ax[j].axvspan(0, warm, color="#999", alpha=.22)
            ax[j].text(warm * 1.1, ax[j].get_ylim()[0], "truncated\nepisodes",
                       fontsize=7, color="#555", va="bottom")
            ax[j].set_title(ttl, fontsize=9)
            ax[j].set_xlabel("iteration"); ax[j].set_ylabel(yl)
            ax[j].grid(alpha=.25); ax[j].legend(fontsize=7)
        if args.kind == "curve":
            ax[1].axhline(args.rand_dens, color="#000", ls="--", lw=1)
            # 🔴 무작위 기준선은 **설정마다 다르다** (AA90/더미 0.161,
            # AA90/ace 0.125, AA60/더미 0.121).  한 줄만 그어 놓고 "무작위"
            # 라고 쓰면 나머지 두 곡선이 잘못된 기준에 붙는다.
            ax[1].text(len(it) * .40, args.rand_dens,
                       " random: %.3f (AA90 vs dummy only)" % args.rand_dens,
                       fontsize=7, va="bottom")
            ax[2].axhline(C.WEZ_R_MAX, color="#c8a", ls=":", lw=1.2)
            ax[2].text(len(it) * .55, C.WEZ_R_MAX, " WEZ_R_MAX", fontsize=7,
                       va="bottom")
        fig.tight_layout()
        fig.savefig(args.out, dpi=130)
        print("->", args.out)
        return 0
    raise SystemExit("--kind traj|curve")


# =============================================================================

def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("train", "eval", "replay", "density", "plot"))
    p.add_argument("--kind", default="traj", choices=("traj", "curve", "cmp"))
    p.add_argument("--series", nargs="*", default=[], help="name=train.json")
    p.add_argument("--rand-dens", type=float, default=0.161)
    p.add_argument("--ep", type=int, default=1, help="cmp 에서 볼 판 번호")
    p.add_argument("--device", default="cuda")
    p.add_argument("--policy", default="side",
                   choices=("side", "main", "random", "ace", "script"))
    p.add_argument("--ckpt", default="gpu/side_net.pt")
    p.add_argument("--script-a", type=int, default=7)
    p.add_argument("--foe", default="dummy", choices=("dummy", "ace"))
    p.add_argument("--aa-max", type=float, default=AA_MAX_DEG)
    p.add_argument("--t-max", type=float, default=T_MAX_S)
    p.add_argument("--envs", type=int, default=2048)
    p.add_argument("--n-steps", type=int, default=96)
    p.add_argument("--iters", type=int, default=120)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lr", type=float, default=3e-4)
    # 🔴 감마는 **판을 덮어야** 한다.  1/(1-0.999) = 1,000 스텝 = 50 초 >
    # 판 30 초.  더 짧으면 "지금 당장 잡히는 각" 만 보게 되어 돌아 들어가는
    # 기동(도착까지 10~20 초)이 할인으로 사라진다.
    p.add_argument("--gamma", type=float, default=0.999)
    p.add_argument("--lam", type=float, default=0.97)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--batch", type=int, default=32768)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--ent-coef", type=float, default=0.02)
    p.add_argument("--ent-gain", type=float, default=1.0)
    p.add_argument("--ent-hi", type=float, default=2.19)
    p.add_argument("--ent-lo", type=float, default=0.45)
    p.add_argument("--ent-decay-frac", type=float, default=0.85)
    p.add_argument("--eval-s", type=float, default=90.0)
    p.add_argument("--replays", type=int, default=6)
    p.add_argument("--deterministic", action="store_true")
    p.add_argument("--no-graph", action="store_true")
    p.add_argument("--lab", default=None, help="runs/labs/<이름> 에 기록")
    p.add_argument("--out", default="gpu/side_probe.json")
    p.add_argument("--out-ckpt", default="gpu/side_net.pt")
    a = p.parse_args(argv)
    return {"train": train, "eval": evaluate, "replay": replay,
            "density": density, "plot": plot}[a.mode](a)


if __name__ == "__main__":
    raise SystemExit(main())
