"""**180 도 반전을 가장 빨리** 하는 기동을 RL 로 찾는다 (일회성 실험).

`gpu/turn_probe.py` 와 형제 파일이고, **공용 경로를 한 글자도 안 건드린다**
(`my_reward.yaml` · `gpu/vec.py` · `gpu/train_gpu.py` · `gpu/league.py`).
엔진(`gpu/combat.py`)과 관측(`gpu/obs.py`)만 읽어 쓴다.

형제 파일 `gpu/peak_probe.py` 가 **시간을 고정하고 각도를 최대화**하는 쪽이다.
각도를 고정하고 시간을 최소화하는 이 파일은 큰 각도에서 **긴 지평을 강요**하므로
과도 기동의 이득이 씻긴 뒤의 답만 나온다 -- 둘을 같이 읽어야 한다
(`docs/최대선회_RL.md`).

🔴 **주 지표는 `RevEngine._rotate` 의 누적 기수 회전각이다** (아래 "각도를 어떻게
재나" 는 지표를 기수로 바꾸기 **전**의 설명이고, `docs/최대선회_RL.md` 3 절의
"속도벡터 기준" 결과가 그 시점의 산출물이다).  속도벡터 회전각은 `info["ang_v"]`
로 계속 남긴다.

## 과제 한 줄

> **기수 방향을 180 도 꺾는 최소 시간.  준비 구간은 시간에서 뺀다.**

    |<-- 준비 t_entry (보상 0, 시계 안 감) -->|<-- 시계 시작 ... 달성하면 끝 -->|
    트림 수평 출발                            여기서 v0 를 박는다

준비 구간에서는 롤 인이든 가속이든 감속이든 **무엇을 해도 공짜**다.  시계가 도는
것은 그 뒤부터고, 꺾어야 할 180 도는 **시계가 도는 순간의 속도벡터 기준**이다.
그래서 "돌기 시작한 시점부터 얼마나 빨리 도나" 만 남는다.

    보상 = 시계가 도는 동안 매 스텝 -DT (초).  누적 = -(걸린 시간)

**속도·뱅크·스로틀·감속·고도 어떤 것도 보상에 안 넣었다.**  전부 검증 대상이다.
기동에도 제한이 없다 -- 오토파일럿이 받아 주는 것이면 무엇이든 해도 된다.

## 앞 실험과 무엇이 다른가

`turn_probe.py` 는 **90 초 동안 각속도를 적분**해서 보상했다.  그러면 "끝까지
유지되는 선회" 가 이기게 되어 있다 -- 잠깐 빠르게 꺾고 느려지는 정책은 총합에서
진다.  그래서 거기서 나온 답은 **지속선회**(sustained turn)다.  여기서는 적분이
아니라 **일회성 최소시간**이고, 진입이 시계에서 빠진다.

## 각도를 어떻게 재나 -- 정의가 이 실험의 절반이다

`ang_t = angle(v_t, v_0)` [deg], `v` 는 **속도벡터**(비행경로), 3 차원.

* **기수각 psi 가 아니라 속도벡터.**  고뱅크에서는 코만 흔들어도 psi 가 크게
  움직인다.  속도벡터를 돌리려면 `a_perp = V * dchi/dt` 만큼의 진짜 양력이 든다.
  **제자리 떨기가 애초에 안 세진다** -- 벌점이 아니라 정의로 막았다.
* **누적이 아니라 `v_0` 기준 순각도.**  좌우로 흔들어 적분을 부풀리는 길이
  정의에서 없다.  `ang` 은 단조가 아니라 **되돌아오면 줄어든다.**
* **3 차원.  수평·수직을 가르지 않는다.**  이 행동 공간은 오토파일럿에 주는
  기수·속도 명령뿐이라 **피치를 직접 못 준다** -- 고도가 움직이는 것은 오토파일럿이
  고도 유지를 못 따라간 부산물이지 정책이 고르는 것이 아니다.  그래서 "코를 박아
  공짜 보상" 구멍이 애초에 없다.  고도 변화는 **재서 보고만** 하고 보상·판정에
  넣지 않는다 (`hz_angle_deg` 로 수평 성분을 같이 찍는다).

🔴 3 차원 각의 대가: 경로각 `gamma` 가 0 이 아니면 `ang` 이 정확히 180 에
못 닿는다 (`cos(ang) = cos(dchi) * cos(gamma)`).  그래서 **문턱을 175 도**로 둔다.
`eval` 이 달성 순간의 `gamma` 와 수평 방위 성분을 같이 찍으므로, 이 문턱이 실제로
"거의 정반대" 를 뜻하는지 숫자로 확인할 수 있다.

## 관측

공용 49 채널에는 "얼마나 꺾었나" 도 "시계가 돌기 시작했나" 도 없다.  그것 없이는
과제가 마르코프가 아니므로 **2 채널을 프레임마다 덧붙인다** (51 x 4 = 204):

    ang / 180                              진행도
    clamp((t_entry - t)/t_entry, 0, 1)     준비 구간이 얼마나 남았나

이건 **과제의 정의**지 우리가 아는 답이 아니다.

프레임 스택 규약이 파일마다 다르다 -- 정책을 남의 스택에 태우면 조용히 틀린다:

    gpu/vec.py (본학습)     새 프레임이 **뒤**, 판이 끝나면 앞쪽 프레임을 0 으로
    gpu/turn_probe.py       새 프레임이 **앞**, 0 으로 지우지 않음

그래서 `--policy main` 과 `--policy tp` 는 **각자의 규약으로** 스택을 따로 쌓는다.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import shutil
import sys
import time
import zipfile

import torch
import torch.nn as nn

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import combat as C          # noqa: E402
import obs as GO            # noqa: E402

DEG = 180.0 / math.pi
FRAME_STACK = 4
TARGET_DEG = 175.0          # 위 머리말 참고
T_ENTRY_S = 10.0            # 준비 구간 (보상 0, 시계 안 감)
T_LIMIT_S = 30.0            # 시계가 돈 뒤의 제한시간
# 지나온 각도 사다리 -- 판이 끝나기 전에 몇 초에 지났는지 같이 남긴다
LADDER = (45.0, 90.0, 135.0, 170.0, 175.0)


def vv_angle_deg(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """두 벡터 사이의 각 [deg], **3 차원**.  atan2 꼴이라 0/180 에서도 정확하다."""
    a = torch.nn.functional.normalize(a, dim=-1, eps=1e-6)
    b = torch.nn.functional.normalize(b, dim=-1, eps=1e-6)
    cross = torch.linalg.cross(a, b, dim=-1).norm(dim=-1)
    return torch.atan2(cross, (a * b).sum(-1)) * DEG


def nose_vec(s: torch.Tensor) -> torch.Tensor:
    """기수 단위벡터 (ENU: east, north, up).  `s` 는 `(..., 9)` 한 좌석의 상태.

    동체 x 축을 월드로 돌린 것이다.  `phi` 는 안 들어간다 -- 롤은 코가 가리키는
    **방향**을 안 바꾸기 때문이다 (기체가 축을 중심으로 도는 것뿐이다).

        east  = cos(theta) sin(psi)
        north = cos(theta) cos(psi)
        up    = sin(theta)

    🔴 방위각 `psi` 자체로 재지 않는 이유: 고뱅크에서는 피치가 조금만 움직여도
    `psi` 가 크게 흔들린다 (오일러각의 좌표 특이성이지 기체가 그만큼 돈 것이
    아니다).  **벡터끼리** `atan2` 꼴로 재면 그 함정이 없다.
    """
    th, ps = s[..., ITHETA_], s[..., IPSI_]
    ct = torch.cos(th)
    return torch.stack((ct * torch.sin(ps), ct * torch.cos(ps),
                        torch.sin(th)), -1)


ITHETA_, IPSI_ = C.ITHETA, C.IPSI


def hz_angle_deg(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """두 속도벡터의 **수평 성분** 사이의 각 [deg].  0~180.

    목표를 수평면으로 잡는 이유 (지시):  **수단은 자유, 목표는 수평 180 도.**
    3 차원 각으로 목표를 잡으면 "코를 아래로 박는 것" 도 회전으로 세진다 -- 그건
    방향 전환이 아니다.  수평 방위로 잡으면 고도를 내주고 도는 진짜 스플릿 S 효과만
    점수가 되고, 그냥 강하하는 것은 0 이다.

    수평 성분이 0 이 되면(수직 비행) 방위가 정의되지 않는데, 이 환경에서 그 자리에
    갈 수 있는지는 **실측 대상**이다 (`eval` 이 `gamma` 분포를 같이 찍는다).
    정규화 eps 가 그 극단에서 각을 0 으로 접으므로 **공짜 보상이 되지 않는다.**
    """
    a = torch.nn.functional.normalize(a[..., :2], dim=-1, eps=1e-3)
    b = torch.nn.functional.normalize(b[..., :2], dim=-1, eps=1e-3)
    cross = a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
    return torch.atan2(cross.abs(), (a * b).sum(-1)) * DEG


# =============================================================================
# 엔진 -- 목표 각도를 넘으면 그 자리에서 판이 끝난다
# =============================================================================

class RevEngine(C.BatchEngine):
    """스폰을 포락선 전체로 흩고, **반전 달성**을 종료 조건으로 더한 엔진.

    종료를 엔진 `step` 안에서 처리하는 이유: `enable_graph` 가 `step` 을 통째로
    CUDA 그래프로 뜨므로, 리셋까지 그래프 안에 들어가야 한 번의 재생으로 끝난다.
    밖에서 `_reset_where` 를 또 부르면 스텝마다 커널 수십 개가 더 붙는다.
    """

    def __init__(self, *a, target_deg: float = TARGET_DEG,
                 t_entry: float = T_ENTRY_S, stagger: bool = True,
                 **kw) -> None:
        super().__init__(*a, **kw)
        self.target_deg = float(target_deg)
        self.t_entry = float(t_entry)
        self.stagger = bool(stagger)
        # 전부 **고정 버퍼**다 -- 재대입하면 그래프가 옛 주소를 읽는다
        self.v0 = torch.zeros((self.n, 3), device=self.device, dtype=self.dtype)
        self.n0 = torch.zeros((self.n, 3), device=self.device, dtype=self.dtype)
        self.pn = torch.zeros((self.n, 3), device=self.device, dtype=self.dtype)
        # 누적 기수 회전각 [deg] 과 그 회전축.  아래 `_rotate` 참고
        self.rot = torch.zeros((self.n,), device=self.device, dtype=self.dtype)
        self.ax = torch.zeros((self.n, 3), device=self.device, dtype=self.dtype)
        self.ang = torch.zeros((self.n,), device=self.device, dtype=self.dtype)
        self.reached = torch.zeros((self.n,), device=self.device, dtype=torch.bool)
        # 사다리 통과 시각 [s].  아직 안 지났으면 -1
        self.lad = torch.full((self.n, len(LADDER)), -1.0,
                              device=self.device, dtype=self.dtype)
        self._lad_v = torch.tensor(LADDER, device=self.device, dtype=self.dtype)
        self._fixed_v0 = None            # traj 모드에서 시작 속도를 고정할 때

    # --- 스폰: 속도만 포락선 전체로, 고도는 20,000 ft 고정 -------------------
    def _spawn(self, k: int) -> torch.Tensor:
        S = torch.zeros((k, 2, C.S_DIM), device=self.device, dtype=self.dtype)
        if self._fixed_v0 is None:
            v0 = self._u((k,), C.V_MIN_KT, C.V_MAX_KT) * C.KT_TO_MS
        else:
            v0 = self._fixed_v0[:k] * C.KT_TO_MS
        v1 = torch.full((k,), self.foe_speed_kt * C.KT_TO_MS,
                        device=self.device, dtype=self.dtype)
        h = torch.full((k,), self.alt_ft * C.FT, device=self.device,
                       dtype=self.dtype)
        psi0 = self._u((k,), -math.pi, math.pi)
        psi1 = self._u((k,), -math.pi, math.pi)
        # 🔴 상대는 학습 때와 **같은 거리**에 둔다.  피해는 꺼져 있어 물리적
        # 영향이 없지만, 49 채널이 전부 상대 기준 상대량이라 멀리 두면 정책이
        # 학습 중 본 적 없는 관측을 받는다 (range·LOS 가 분포 밖).
        S[:, 1, C.IX] = self.separation_m
        S[:, 0, C.IH], S[:, 1, C.IH] = h, h
        S[:, 0, C.IPSI], S[:, 1, C.IPSI] = C.wrap_pi(psi0), C.wrap_pi(psi1)
        S[:, 0, C.IVX] = torch.sin(psi0) * v0
        S[:, 0, C.IVY] = torch.cos(psi0) * v0
        S[:, 1, C.IVX] = torch.sin(psi1) * v1
        S[:, 1, C.IVY] = torch.cos(psi1) * v1
        return S

    def _rotate(self, nose: torch.Tensor) -> torch.Tensor:
        """이번 스텝에 기수가 **주 회전축을 따라** 돈 각 [deg].  부호 있음.

        왜 `angle(nose_t, nose_{t-1})` 을 그냥 더하지 않나: 그건 절대값이라
        **코를 위아래로 떠는 것도 점수가 된다** (제자리 떨기).  왜 `v_0` 기준
        순각도를 안 쓰나: 3 차원 각은 0~180 이라 **180 도를 넘어가면 줄어든다**.

        그래서 회전벡터를 누적축에 **사영**한다:

            w = nose_{t-1} x nose_t        이번 스텝의 회전축 (크기 = sin d)
            d = atan2(|w|, nose.nose)      이번 스텝의 회전각
            기여 = d * (w_hat . ax_hat)    누적축 성분만 센다

        선회면 밖의 떨림(피치 보빙)은 `w` 가 누적축에 수직이라 **0 에 가깝게**
        떨어지고, 같은 평면 안에서 좌우로 되돌리면 부호가 뒤집혀 **상쇄**된다.
        누적은 180 도에 안 걸리므로 긴 창에서도 계속 늘어난다.
        """
        w = torch.linalg.cross(self.pn, nose, dim=-1)
        nw = w.norm(dim=-1)
        d = torch.atan2(nw, (self.pn * nose).sum(-1))          # [rad]
        what = w / nw.clamp_min(1e-9).unsqueeze(-1)
        an = self.ax.norm(dim=-1)
        # 첫 스텝에는 누적축이 없다 -- 그때는 이번 축이 곧 기준이 된다
        ah = torch.where((an > 1e-6).unsqueeze(-1),
                         self.ax / an.clamp_min(1e-9).unsqueeze(-1), what)
        dsig = d * (what * ah).sum(-1)
        self.ax.add_(what * d.unsqueeze(-1))
        return dsig * DEG

    def _anchor(self, mask: torch.Tensor | None) -> None:
        """새로 뽑힌 판의 기준 속도벡터를 다시 박는다."""
        if mask is None:
            self.v0.copy_(self.S[:, 0, 6:9])
            self.n0.copy_(nose_vec(self.S[:, 0]))
            self.pn.copy_(self.n0)
            self.ang.zero_(); self.rot.zero_(); self.ax.zero_()
            self.lad.fill_(-1.0)
            return
        m = mask.unsqueeze(-1)
        fresh = nose_vec(self.S[:, 0])
        self.v0.copy_(torch.where(m, self.S[:, 0, 6:9], self.v0))
        self.n0.copy_(torch.where(m, fresh, self.n0))
        self.pn.copy_(torch.where(m, fresh, self.pn))
        self.rot.copy_(torch.where(mask, torch.zeros_like(self.rot), self.rot))
        self.ax.copy_(torch.where(m, torch.zeros_like(self.ax), self.ax))
        self.ang.copy_(torch.where(mask, torch.zeros_like(self.ang), self.ang))
        self.lad.copy_(torch.where(m, torch.full_like(self.lad, -1.0), self.lad))

    def reset(self, n=None, seed=None):
        S = super().reset(n, seed)
        if self.stagger:
            # 🔴 판 위상을 흩는다.  모든 판이 t=0 에 같이 시작하면 길이가 같으므로
            # **영영 같은 위상으로 묶인다**.  그러면 준비 구간이 긴 설정에서
            # 롤아웃 한 벌이 통째로 준비 구간에 떨어져 **보상이 하나도 없는
            # 이터**가 생긴다 (준비 10 초 + 창 1 초면 이터의 91 % 가 그렇다).
            # 첫 판만 임의 지점에서 잘리고, 그 뒤로는 저절로 흩어진 채 돈다.
            # 전체 reset 은 그래프 캡처 **밖**에서만 불리므로 여기 난수는 안전하다.
            self.n_step.copy_(torch.randint(0, max(1, self._timeout_steps),
                                            (self.n,), device=self.device,
                                            dtype=torch.int32))
            self.t.copy_(self.n_step.to(self.dtype) * C.DT)
        self._anchor(None)
        return S

    @torch.no_grad()
    def step(self, S, actions):
        # 부모의 auto-reset 을 잠깐 끄고, 반전 종료를 더한 뒤 **내가** 리셋한다.
        # (파이썬 값이라 그래프 캡처에는 상수로 구워진다 -- 캡처가 body 를 한 번
        #  실행하는 동안 False 이므로 캡처된 커널에 부모 리셋이 안 들어간다.)
        keep, self.auto_reset = self.auto_reset, False
        try:
            _S, info = super().step(S, actions)
        finally:
            self.auto_reset = keep
        Sf = info["S_final"]
        v = Sf[:, 0, 6:9]
        # 🔴 준비 구간에서는 `v0` 가 현재 속도벡터를 계속 따라간다.  그래서 준비가
        # 끝나는 순간의 속도벡터가 저절로 기준으로 박힌다 -- 분기 없이 (그래프
        # 캡처 안전하게) "시계 시작점에서 각도를 0 으로 리셋" 하는 방법이다.
        nose = nose_vec(Sf[:, 0])
        pre = self.t <= self.t_entry
        pm = pre.unsqueeze(-1)
        # 🔴 주 지표는 **기수 벡터**다.  속도벡터는 관성에 끌려다녀서 "기체가
        # 얼마나 빨리 방향을 바꿨나" 가 아니라 "질량이 얼마나 빨리 끌려왔나" 를
        # 잰다.  속도벡터 회전각은 **참고로만** 같이 남긴다 -- 둘의 차이가 곧
        # 기체가 미끄러지는 정도다.
        drot = self._rotate(nose)                      # 이번 스텝 기수 회전 [deg]
        self.pn.copy_(nose)
        # 준비 구간에서는 기준을 계속 새로 박는다 (분기 없이 = 그래프 안전)
        self.v0.copy_(torch.where(pm, v, self.v0))
        self.n0.copy_(torch.where(pm, nose, self.n0))
        self.ax.copy_(torch.where(pm, torch.zeros_like(self.ax), self.ax))
        z = torch.zeros_like(self.rot)
        drot = torch.where(pre, z, drot)
        self.rot.copy_(torch.where(pre, z, self.rot + drot))
        ang = self.rot.abs()                           # 누적 기수 회전각
        info["drot"] = drot
        info["ang_nose3"] = vv_angle_deg(nose, self.n0)   # 참고: 순 3D 기수각
        info["ang_v"] = vv_angle_deg(v, self.v0)       # 참고: 속도벡터 회전각
        info["ang_h"] = hz_angle_deg(v, self.v0)       # 참고: 그 수평 성분
        info["nose"] = nose
        info["pre"] = pre
        self.ang.copy_(ang)
        reached = (ang >= self.target_deg) & ~pre
        self.reached.copy_(reached)
        # 시계가 돈 뒤의 경과 시간
        t_run = (self.t - self.t_entry).clamp_min(0.0)
        # 사다리: 아직 -1 인 칸만 지금 시각으로 채운다
        hit = (ang.unsqueeze(-1) >= self._lad_v) & (self.lad < 0.0) \
            & ~pre.unsqueeze(-1)
        self.lad.copy_(torch.where(hit, t_run.unsqueeze(-1).expand_as(self.lad),
                                   self.lad))
        done = info["done"] | reached
        info["done"] = done
        info["reached"] = reached
        info["ang"] = ang
        info["lad"] = self.lad.clone()
        info["t_end"] = t_run
        info["t_abs"] = self.t.clone()
        # 🔴 동역학이 들고 있는 값(스로틀·하중배수·받음각)은 **리셋 전에** 떠
        # 둔다.  `S_final` 은 리셋 전 상태지만 `self.dyn` 은 아래 `_reset_where`
        # 가 새 판으로 덮어쓴다 -- 섞어 읽으면 판의 **마지막 스텝**에서만 값이
        # 새 판의 트림값으로 튄다 (달성 순간을 재는 통계가 통째로 망가진다).
        u, _vb, w = self.dyn.rb.uvw[0::2].unbind(-1)
        info["thr"] = self.dyn.ap_cmd[0::2, 3].clone()
        info["nz"] = self.dyn.n_pilot[0::2, 2].abs().clone()
        info["alpha"] = torch.atan2(w, u) * DEG
        if keep:
            self._reset_where(done)
            self._anchor(done)
        return self.S, info


# =============================================================================
# 환경 -- 관측 스택 세 규약
# =============================================================================

class RevEnv:
    """`stack_kind`

        "new"   50 x 4 = 200.  진행도 1 채널을 붙인 것.  이 실험의 정책용
        "main"  49 x 4 = 196, 새 프레임이 **뒤**, done 에 앞 프레임 0  (vec.py)
        "tp"    49 x 4 = 196, 새 프레임이 **앞**, done 에 안 지움  (turn_probe.py)
    """

    def __init__(self, n: int, stack_kind: str = "new", seed: int = 0,
                 device: str = "cuda", graph: bool = True,
                 t_max: float = T_LIMIT_S, target_deg: float = TARGET_DEG,
                 fixed_v0: torch.Tensor | None = None, foe_action: int = 4,
                 obs_t_max: float | None = None, t_entry: float = T_ENTRY_S,
                 stagger: bool = True):
        self.n, self.device = int(n), torch.device(device)
        self.kind = stack_kind
        self.t_entry = float(t_entry)
        t_max = self.t_entry + float(t_max)        # 판 = 준비 + 제한시간
        self.eng = RevEngine(self.n, device=device, seed=seed, t_max=t_max,
                             flat_damage=0.0, auto_reset=True,
                             target_deg=target_deg, t_entry=self.t_entry,
                             stagger=stagger)
        if fixed_v0 is not None:
            self.eng._fixed_v0 = fixed_v0.to(self.device, self.eng.dtype)
        # `t_remaining` 채널이 쓰는 시계.  판 길이와 **따로** 둘 수 있게 열어 둔다
        # -- 남의 정책(본학습 t_max=200, tp_net t_max=60)을 여기 태울 때 이 채널만
        # 분포 밖으로 나가는 것을 막으려면 그 정책이 학습한 값을 줘야 한다.
        self.obs = GO.BatchState(self.n, dt=C.DT,
                                 t_max=(t_max if obs_t_max is None else obs_t_max),
                                 device=device)
        self.dim = GO.DIM + (2 if stack_kind == "new" else 0)
        self.obs_dim = self.dim * FRAME_STACK
        self.stack = torch.zeros(self.n, self.obs_dim, device=self.device)
        self._tmp = torch.zeros(self.n, self.obs_dim - self.dim,
                                device=self.device)
        self._frame = torch.zeros(self.n, self.dim, device=self.device)
        self.foe = torch.full((self.n,), int(foe_action), device=self.device,
                              dtype=torch.int64)
        self.acts = torch.zeros(self.n, 2, device=self.device, dtype=torch.int64)
        self.graph = bool(graph) and self.device.type == "cuda"
        if self.graph:
            self.eng.enable_graph(mode="raw")

    # --- 스택 ---------------------------------------------------------------
    def _make_frame(self, o):
        if self.kind == "new":
            self._frame[:, :GO.DIM].copy_(o)
            self._frame[:, GO.DIM] = self.eng.ang / 180.0
            # 🔴 `t_entry = 0` (준비 구간 없음) 을 허용한다.  0 으로 나누면
            # NaN 이 관측에 들어가고 그 판은 조용히 죽는다.  분모만 막으면
            # 분자가 음수라 clamp 가 0 으로 떨어뜨린다 -- 즉 "준비 없음" 이
            # 저절로 맞는 값이 된다.
            self._frame[:, GO.DIM + 1] = (
                (self.t_entry - self.eng.t)
                / max(self.t_entry, 1e-6)).clamp(0.0, 1.0)
        else:
            self._frame.copy_(o)
        return self._frame

    def _push(self, o, done):
        f = self._make_frame(o)
        d = self.dim
        if self.kind == "tp":                      # 새 프레임이 앞
            self._tmp.copy_(self.stack[:, :-d])
            self.stack[:, d:].copy_(self._tmp)
            self.stack[:, :d].copy_(f)
        else:                                      # 새 프레임이 뒤 (vec.py)
            self._tmp.copy_(self.stack[:, d:])
            if done is not None:
                self._tmp.mul_((~done).to(self._tmp.dtype).unsqueeze(1))
            self.stack[:, :-d].copy_(self._tmp)
            self.stack[:, -d:].copy_(f)

    def reset(self):
        S = self.eng.reset()
        self.obs.reset()
        self.stack.zero_()
        self._push(self.obs(S), None)
        return self.stack

    @torch.no_grad()
    def step(self, a: torch.Tensor):
        self.obs.note_action(a)
        self.acts[:, 0], self.acts[:, 1] = a, self.foe
        if self.graph:
            S, info = self.eng.step_graph(self.acts)
        else:
            S, info = self.eng.step(None, self.acts)
        done = info["done"]
        if self.kind != "tp":
            self.obs.reset(done)
        self._push(self.obs(S), done)
        return self.stack, info

    # --- 진단 ---------------------------------------------------------------
    def diag(self, info):
        """(속도 kt, 고도 ft, |뱅크| deg, 스로틀, nz g, 받음각 deg, gamma deg)

        🔴 `info` 를 받는다.  스로틀·하중배수·받음각은 `RevEngine.step` 이
        **리셋 전에** 떠 둔 값이다 -- `self.eng.dyn` 을 지금 읽으면 판의 마지막
        스텝에서만 새 판의 트림값이 나온다.
        """
        Sf = info["S_final"]
        v = Sf[:, 0, 6:9]
        sp = v.norm(dim=-1) / C.KT_TO_MS
        gam = torch.asin((v[:, 2] / v.norm(dim=-1).clamp_min(1e-6))
                         .clamp(-1.0, 1.0)) * DEG
        return (sp, Sf[:, 0, C.IH] / C.FT, Sf[:, 0, C.IPHI].abs() * DEG,
                info["thr"], info["nz"], info["alpha"], gam)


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


def load_main(path: str, device) -> Net:
    """SB3 zip(`runs/*/last.zip`) 의 정책을 위 `Net` 으로 옮긴다.

    본학습 구조가 `49x4=196 -> MLP[256,256](Tanh) -> 9  x2(pi,vf)` 라 자리가
    1:1 로 맞는다 (`run.json` 의 `policy` 필드).  학습이 돌고 있는 파일을 직접
    열면 쓰는 도중과 겹칠 수 있어 **복사한 뒤** 연다.
    """
    tmp = path + ".rev_probe_copy"
    shutil.copy(path, tmp)
    try:
        with zipfile.ZipFile(tmp) as z:
            sd = torch.load(io.BytesIO(z.read("policy.pth")), map_location="cpu",
                            weights_only=False)
    finally:
        os.remove(tmp)
    net = Net(196, C.ACTION_N)
    m = {"pi.0": "mlp_extractor.policy_net.0", "pi.2": "mlp_extractor.policy_net.2",
         "pi.4": "action_net", "vf.0": "mlp_extractor.value_net.0",
         "vf.2": "mlp_extractor.value_net.2", "vf.4": "value_net"}
    new = {}
    for dst, src in m.items():
        for w in ("weight", "bias"):
            new[f"{dst}.{w}"] = sd[f"{src}.{w}"]
    net.load_state_dict(new)
    return net.to(device).eval()


def build_policy(args, env, device):
    """`(callable(obs)->action, 이름)`.  `None` 이면 무작위."""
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


STACK_OF = {"new": "new", "tp": "tp", "main": "main", "random": "main",
            "script": "main"}


# =============================================================================
# 학습 -- 보상은 매 스텝 -DT 하나뿐
# =============================================================================

def train(args):
    dev = args.device
    torch.manual_seed(args.seed)
    env = RevEnv(args.envs, stack_kind="new", seed=args.seed, device=dev,
                 graph=not args.no_graph, t_max=args.t_max,
                 target_deg=args.target, t_entry=args.t_entry)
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
        # 판 단위 집계 -- 끝난 판의 (걸린 시간, 달성 여부) 만 센다
        acc = {k: torch.zeros((), device=dev) for k in
               ("t_sum", "n_end", "n_hit", "ang", "v", "phi", "thr", "nz",
                "climbabs", "cnt", "v_arm", "n_arm", "phi_arm", "dh")}
        ahist = torch.zeros(C.ACTION_N, device=dev)
        aent = torch.zeros(C.ACTION_N, device=dev)      # 준비 구간 행동
        with torch.no_grad():
            for t in range(T):
                ob[t] = o
                logit, val = net(o)
                d = torch.distributions.Categorical(logits=logit)
                a = d.sample()
                ac[t], lp[t], vl[t] = a, d.log_prob(a), val
                o, info = env.step(a)
                done = info["done"]
                run = (~info["pre"]).float()      # 시계가 도는 동안만 시간이 든다
                rw[t] = -C.DT * run
                dn[t] = done.float()
                Sf, f = info["S_final"], done.float()
                acc["t_sum"] += (info["t_end"] * f).sum()
                acc["n_end"] += f.sum()
                acc["n_hit"] += info["reached"].float().sum()
                sp, hh, ph, th, nz, al, gam = env.diag(info)
                acc["ang"] += (info["ang"] * run).sum()
                acc["v"] += (sp * run).sum(); acc["phi"] += (ph * run).sum()
                acc["thr"] += (th * run).sum(); acc["nz"] += (nz * run).sum()
                acc["climbabs"] += (gam.abs() * run).sum()
                acc["cnt"] += run.sum()
                acc["dh"] += ((hh - 20000.0) * f).sum()
                # 시계가 막 돌기 시작한 순간 = 준비의 결과물
                arm = (info["pre"] == False) & (info["t_end"] <= C.DT * 1.5)  # noqa: E712
                af = arm.float()
                acc["v_arm"] += (sp * af).sum()
                acc["phi_arm"] += (ph * af).sum()
                acc["n_arm"] += af.sum()
                ahist.index_add_(0, a, run)
                aent.index_add_(0, a, 1.0 - run)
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
        cnt = max(1.0, float(acc["cnt"]))
        n_end = max(1.0, float(acc["n_end"]))
        n_arm = max(1.0, float(acc["n_arm"]))
        row = dict(it=it, t_end=float(acc["t_sum"]) / n_end,
                   hit=float(acc["n_hit"]) / n_end, n_end=float(acc["n_end"]),
                   ang=float(acc["ang"]) / cnt, v=float(acc["v"]) / cnt,
                   bank=float(acc["phi"]) / cnt, thr=float(acc["thr"]) / cnt,
                   nz=float(acc["nz"]) / cnt, gam=float(acc["climbabs"]) / cnt,
                   v_arm=float(acc["v_arm"]) / n_arm,
                   bank_arm=float(acc["phi_arm"]) / n_arm,
                   dh=float(acc["dh"]) / n_end,
                   H=H, h_tgt=h_tgt, ec=ent_coef,
                   act=(ahist / ahist.sum().clamp_min(1)).cpu().tolist(),
                   act_entry=(aent / aent.sum().clamp_min(1)).cpu().tolist(),
                   sec=time.time() - t0)
        log.append(row)
        print(f"it {it:3d} t_end {row['t_end']:5.2f}s hit {row['hit']:.2f} "
              f"v {row['v']:5.1f} (arm {row['v_arm']:5.1f}/{row['bank_arm']:4.1f}) "
              f"bank {row['bank']:5.1f} nz {row['nz']:4.2f} thr {row['thr']:.2f} "
              f"dh {row['dh']:6.0f} H {H:.3f}/{h_tgt:.2f} ec {ent_coef:.4f} "
              f"{row['sec']:.0f}s", flush=True)
        if it % 10 == 0 or it == args.iters - 1:
            torch.save(net.state_dict(), args.out_ckpt)
            with open(args.out, "w", encoding="utf-8") as f:
                json.dump(log, f)
    torch.save(net.state_dict(), args.out_ckpt)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(log, f)
    return 0


# =============================================================================
# 평가 -- 판이 끝난 시점의 값만 모은다
# =============================================================================

@torch.no_grad()
def evaluate(args):
    dev = args.device
    kind = STACK_OF[args.policy]
    env = RevEnv(args.envs, stack_kind=kind, seed=args.seed + 77, device=dev,
                 graph=not args.no_graph, t_max=args.t_max,
                 target_deg=args.target, t_entry=args.t_entry)
    act, name = build_policy(args, env, dev)
    o = env.reset()
    steps = int(args.eval_s * C.DECISION_HZ)
    # 판 시작 조건을 들고 있다가, 끝나는 스텝에 (시작속도, 걸린시간) 으로 거둔다
    v_start = env.eng.S[:, 0, 6:9].norm(dim=-1) / C.KT_TO_MS
    v_arm = torch.zeros_like(v_start)      # 시계가 돌기 시작한 순간의 속도
    b_arm = torch.zeros_like(v_start)      # 그 순간의 뱅크
    h_arm = torch.zeros_like(v_start)
    got = {k: [] for k in ("t", "hit", "v0", "varm", "barm", "vend", "bank",
                           "thr", "nz", "alpha", "gam", "ang", "angh", "lad",
                           "dh")}
    # 시간창별 평균 (기동의 모양) -- 판 안의 경과 시간으로 칸을 나눈다
    NB = 60
    prof = torch.zeros(NB, 8, device=dev)
    profc = torch.zeros(NB, device=dev)
    ahist = torch.zeros(C.ACTION_N, device=dev)
    n_nonfinite = 0
    for t in range(steps):
        a = (torch.randint(0, C.ACTION_N, (args.envs,), device=dev)
             if act is None else act(o))
        t_now = env.eng.t.clone()
        o, info = env.step(a)
        Sf, done = info["S_final"], info["done"]
        sp, hh, ph, th, nz, al, gam = env.diag(info)
        ahist += torch.bincount(a, minlength=C.ACTION_N).float()
        # --- 진행 중 프로파일 -------------------------------------------------
        # 🔴 float clamp -> nan_to_num -> cast.  clamp 는 NaN 을 통과시키고
        # float->int64 캐스트가 그것을 INT64_MIN 으로 만든다 (조용히 엉뚱한 칸).
        bad = ~(torch.isfinite(sp) & torch.isfinite(t_now) & torch.isfinite(nz))
        n_nonfinite += int(bad.sum())
        good = (~bad).to(sp.dtype)
        bi = (t_now / args.prof_dt).clamp(0.0, NB - 1.0).floor() \
            .nan_to_num(nan=0.0).long().clamp(0, NB - 1)
        row = torch.stack((sp, ph, th, nz, al, gam, info["ang"],
                           env.eng.ang * 0 + 1.0), -1)
        row = (row * good.unsqueeze(-1)).nan_to_num(0.0)
        prof.index_add_(0, bi, row)
        profc.index_add_(0, bi, good)
        # --- 시계가 막 돌기 시작한 순간 (= 준비가 만들어 낸 상태) ---------------
        arm = (~info["pre"]) & (info["t_end"] <= C.DT * 1.5)
        v_arm = torch.where(arm, sp, v_arm)
        b_arm = torch.where(arm, ph, b_arm)
        h_arm = torch.where(arm, hh, h_arm)
        # --- 끝난 판 거두기 ---------------------------------------------------
        f = done
        if bool(f.any()):
            got["t"].append(info["t_end"][f].cpu())
            got["hit"].append(info["reached"][f].cpu())
            got["v0"].append(v_start[f].cpu())
            got["varm"].append(v_arm[f].cpu())
            got["barm"].append(b_arm[f].cpu())
            got["vend"].append(sp[f].cpu())
            got["bank"].append(ph[f].cpu())
            got["thr"].append(th[f].cpu())
            got["nz"].append(nz[f].cpu())
            got["alpha"].append(al[f].cpu())
            got["gam"].append(gam[f].cpu())
            got["ang"].append(info["ang"][f].cpu())
            got["angh"].append(info["ang_h"][f].cpu())
            got["lad"].append(info["lad"][f].cpu())
            got["dh"].append((hh - h_arm)[f].cpu())
        v_start = torch.where(done, env.eng.S[:, 0, 6:9].norm(dim=-1)
                              / C.KT_TO_MS, v_start)
    cat = {k: (torch.cat(v) if v else torch.zeros(0)) for k, v in got.items()}
    hit = cat["hit"].bool()
    th_ = cat["t"][hit]

    def q(x, p):
        return float(torch.quantile(x.float(), p)) if x.numel() else None

    res = dict(policy=name, target_deg=args.target, t_limit=args.t_max,
               n_ep=int(cat["t"].numel()), hit_rate=float(hit.float().mean())
               if cat["t"].numel() else None,
               t_hit=dict(mean=float(th_.mean()) if th_.numel() else None,
                          p10=q(th_, .1), p50=q(th_, .5), p90=q(th_, .9),
                          min=float(th_.min()) if th_.numel() else None),
               v0=dict(p50=q(cat["v0"], .5)),
               at_arm=dict(v=q(cat["varm"][hit], .5),
                           v_p10=q(cat["varm"][hit], .1),
                           v_p90=q(cat["varm"][hit], .9),
                           bank=q(cat["barm"][hit], .5)),
               at_goal=dict(v=q(cat["vend"][hit], .5),
                            bank=q(cat["bank"][hit], .5),
                            thr=q(cat["thr"][hit], .5),
                            nz=q(cat["nz"][hit], .5),
                            nz_p90=q(cat["nz"][hit], .9),
                            alpha=q(cat["alpha"][hit], .5),
                            gamma_abs=q(cat["gam"][hit].abs(), .5),
                            ang=q(cat["ang"][hit], .5),
                            ang_h=q(cat["angh"][hit], .5),
                            dh=q(cat["dh"][hit], .5),
                            dh_p10=q(cat["dh"][hit], .1)),
               ang_end_p50_all=q(cat["ang"], .5),
               ang_end_max=float(cat["ang"].max()) if cat["ang"].numel() else None,
               act=(ahist / ahist.sum()).cpu().tolist(),
               n_nonfinite=n_nonfinite)
    # 사다리: 각 각도까지 걸린 중앙 시간 (달성 판만)
    lad = cat["lad"][hit] if hit.any() else torch.zeros(0, len(LADDER))
    res["ladder"] = {str(int(LADDER[i])):
                     (q(lad[:, i][lad[:, i] >= 0], .5) if lad.numel() else None)
                     for i in range(len(LADDER))}
    res["ladder"][str(int(args.target))] = q(th_, .5)
    # 시작 속도 칸별 달성 시간
    # 🔴 float clamp -> nan_to_num -> cast.  clamp 는 NaN 을 통과시키고
    # float->int64 캐스트가 그것을 INT64_MIN 으로 만든다.
    vb = ((cat["v0"] - 300.0) / 50.0).clamp(0.0, 6.0).floor() \
        .nan_to_num(nan=0.0).long().clamp(0, 6)
    res["by_v0"] = []
    for b in range(7):
        m = (vb == b) & hit
        res["by_v0"].append(dict(v0=300 + 50 * b, n=int(m.sum()),
                                 t50=q(cat["t"][m], .5),
                                 vend=q(cat["vend"][m], .5),
                                 nz=q(cat["nz"][m], .5),
                                 thr=q(cat["thr"][m], .5)))
    # 판 안 경과시간별 프로파일
    pm = (prof / profc.clamp_min(1).unsqueeze(-1)).cpu().tolist()
    res["profile_dt"] = args.prof_dt
    res["profile"] = [dict(t=round(i * args.prof_dt, 2), n=int(profc[i]),
                           v=pm[i][0], bank=pm[i][1], thr=pm[i][2],
                           nz=pm[i][3], alpha=pm[i][4], gamma=pm[i][5],
                           ang=pm[i][6])
                      for i in range(NB) if int(profc[i]) > 0]
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False)
    print(json.dumps({k: res[k] for k in
                      ("policy", "n_ep", "hit_rate", "t_hit", "at_arm",
                       "at_goal", "ladder", "by_v0", "n_nonfinite")},
                     indent=1, ensure_ascii=False))
    return 0


# =============================================================================
# 궤적 -- 시작 속도를 고정해 한 판씩 본다
# =============================================================================

@torch.no_grad()
def traj(args):
    dev = args.device
    V0 = [float(x) for x in args.v0s.split(",")]
    n = len(V0)
    kind = STACK_OF[args.policy]
    env = RevEnv(n, stack_kind=kind, seed=11, device=dev, graph=False,
                 t_max=args.t_max, target_deg=args.target,
                 fixed_v0=torch.tensor(V0), t_entry=args.t_entry,
                 stagger=False)   # 궤적은 판 하나를 처음부터 본다
    act, name = build_policy(args, env, dev)
    o = env.reset()
    T = int((args.t_max + args.t_entry) * C.DECISION_HZ)
    rec, acts, sf = [], [], []
    alive = torch.ones(n, dtype=torch.bool, device=dev)
    t_end = torch.full((n,), float("nan"), device=dev)
    for t in range(T):
        a = (torch.randint(0, C.ACTION_N, (n,), device=dev) if act is None
             else act(o))
        acts.append(a.clone())
        o, info = env.step(a)
        Sf = info["S_final"]
        sf.append(Sf.clone())
        sp, hh, ph, th, nz, al, gam = env.diag(info)
        rec.append(torch.stack((info["ang"], sp, hh, ph, th, nz, al, gam,
                                Sf[:, 0, C.IX], Sf[:, 0, C.IY]), -1))
        newly = alive & info["done"]
        t_end = torch.where(newly, info["t_end"], t_end)
        alive = alive & ~info["done"]
        if not bool(alive.any()):
            break
    R = torch.stack(rec).cpu()
    A = torch.stack(acts).cpu()
    SF = torch.stack(sf).cpu()
    te = t_end.cpu()
    out = dict(policy=name, target=args.target, v0=V0,
               t_end=[None if math.isnan(float(x)) else float(x) for x in te],
               series=[])
    out["t_entry"] = args.t_entry
    w0 = int(round(args.t_entry * C.DECISION_HZ))
    print("정책:", name, " 목표", args.target, "도  준비 %.1f s" % args.t_entry)
    for i, v0 in enumerate(V0):
        k = R.shape[0] if math.isnan(float(te[i])) else \
            int(round((args.t_entry + float(te[i])) * C.DECISION_HZ))
        k = max(1, min(k, R.shape[0]))
        seg, ai = R[:k, i], A[:k, i]
        print("\n--- 시작 %.0f kt --- %s" %
              (v0, "달성 %.2f s (시계 기준)" % float(te[i])
               if not math.isnan(float(te[i]))
               else "미달성 (최대 %.1f 도)" % float(seg[:, 0].max())))
        print("  t_abs | t_clk |  ang  |  v kt | bank |  nz  | thr  | alpha| gamma")
        for t in range(0, k, max(1, k // 16)):
            ta = (t + 1) / C.DECISION_HZ
            print("%6.2f |%6.2f | %5.1f | %5.1f | %4.1f | %4.2f | %4.2f | %4.1f "
                  "| %5.2f" % (ta, max(0.0, ta - args.t_entry), seg[t, 0],
                               seg[t, 1], seg[t, 3], seg[t, 5], seg[t, 4],
                               seg[t, 6], seg[t, 7]))
        for tag, sl in (("준비", slice(0, min(w0, k))), ("시계", slice(w0, k))):
            aa = ai[sl]
            if aa.numel() == 0:
                continue
            ah = torch.bincount(aa, minlength=9).float(); ah = ah / ah.sum()
            print("  %s 구간 행동 %% 기수(-30/0/+30) %.0f/%.0f/%.0f  "
                  "속도(-20/0/+20) %.0f/%.0f/%.0f"
                  % (tag, 100 * ah[0:3].sum(), 100 * ah[3:6].sum(),
                     100 * ah[6:9].sum(), 100 * (ah[0] + ah[3] + ah[6]),
                     100 * (ah[1] + ah[4] + ah[7]),
                     100 * (ah[2] + ah[5] + ah[8])))
        out["series"].append(dict(
            v0=v0, t=[round((j + 1) / C.DECISION_HZ, 3) for j in range(k)],
            ang=seg[:, 0].tolist(), v=seg[:, 1].tolist(), h=seg[:, 2].tolist(),
            bank=seg[:, 3].tolist(), thr=seg[:, 4].tolist(),
            nz=seg[:, 5].tolist(), alpha=seg[:, 6].tolist(),
            gamma=seg[:, 7].tolist(), x=seg[:, 8].tolist(),
            y=seg[:, 9].tolist(), a=ai.tolist()))
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f)
    print("\n->", args.out)
    return 0


# =============================================================================

def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("train", "eval", "traj"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--policy", default="new",
                   choices=("new", "tp", "main", "random", "script"))
    p.add_argument("--ckpt", default="gpu/rev_net.pt")
    p.add_argument("--script-a", type=int, default=7)
    p.add_argument("--envs", type=int, default=2048)
    p.add_argument("--n-steps", type=int, default=96)
    p.add_argument("--iters", type=int, default=220)
    p.add_argument("--t-max", type=float, default=T_LIMIT_S,
                   help="시계가 돈 뒤의 제한시간 [s]")
    p.add_argument("--t-entry", type=float, default=T_ENTRY_S,
                   help="준비 구간 [s].  보상 0, 시계 안 감")
    p.add_argument("--target", type=float, default=TARGET_DEG)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.9999)
    p.add_argument("--lam", type=float, default=0.99)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--batch", type=int, default=32768)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--ent-coef", type=float, default=0.02)
    p.add_argument("--ent-gain", type=float, default=1.0)
    p.add_argument("--ent-hi", type=float, default=2.19)
    p.add_argument("--ent-lo", type=float, default=0.45)
    p.add_argument("--ent-decay-frac", type=float, default=0.85)
    p.add_argument("--eval-s", type=float, default=240.0)
    p.add_argument("--prof-dt", type=float, default=1.0)
    p.add_argument("--deterministic", action="store_true")
    p.add_argument("--no-graph", action="store_true")
    p.add_argument("--v0s", default="320,400,480,560,640")
    p.add_argument("--out", default="gpu/rev_probe.json")
    p.add_argument("--out-ckpt", default="gpu/rev_net.pt")
    a = p.parse_args(argv)
    return {"train": train, "eval": evaluate, "traj": traj}[a.mode](a)


if __name__ == "__main__":
    raise SystemExit(main())
