"""GPU 벡터 환경 -- `combat.BatchEngine` + `gpu/obs.py` + `gpu/reward_t.py` 를
학습기가 바로 먹을 수 있는 한 덩어리로 묶는다.

이 파일의 **유일한 계약은 "텐서가 GPU 를 떠나지 않는다"** 이다.  `reset()` 과
`step()` 이 돌려주는 것은 전부 `device` 위의 텐서고, 스텝 루프 안에는
`.item()` · `.cpu()` · `int(...)` · `bool(...)` · `.nonzero()` 가 하나도 없다
(그 한 줄 한 줄이 GPU->CPU 동기화이고, 20 Hz 한 스텝이 200 us 인 파이프에서는
동기화 한 번이 스텝 전체보다 비싸다).  판 기록처럼 사람이 읽어야 하는 값은
롤아웃이 끝난 뒤 **한 번에** 내린다 (`drain_episodes`).

    v = GpuVec(n_envs=1024, device="cuda", opponent="self")
    o = v.reset()                       # (B, 49*4)  stacked, float32, cuda
    o, r, done, aux = v.step(a)         # a: (B,) long cuda

## 한 스텝의 순서 -- CPU 경로(`student/wrappers.py:Shaped.step`)와 같다

    1. `obs.note_action(a)`      행동으로 오토파일럿 목표를 따라간다 (물리 **전**)
    2. `track_before = eng.track` 보상이 읽는 조준시간은 이 스텝 갱신 **전** 값이다
                                 (`wvr/envs/base.py:230` 이 observe() 를 먼저 부른다)
    3. 엔진 한 스텝              내부에서 auto-reset 까지 한다
    4. `rw.step(S_final, health_after, track_before, outcome)`
    5. 끝난 판의 관측·보상 이력을 비우고, 새 판의 `prev` 를 심는다
       (`Shaped.reset` 이 리셋 info 를 `_prev` 로 넣는 것과 같다)
    6. `obs(S)` -- auto-reset **뒤**의 상태로 다음 관측

## 잘린 판(시간초과)의 부트스트랩

SB3 의 `SubprocVecEnv` 는 `info["TimeLimit.truncated"]` 를 넣고,
`OnPolicyAlgorithm.collect_rollouts` 가 그 판의 보상에 `gamma * V(terminal_obs)`
를 더한다.  CPU 경로가 그렇게 돌았으므로 여기도 같아야 한다 -- 안 그러면 200 s
시간초과가 "가치 0 인 벽"이 되어 `GAMMA=0.9995` 짜리 가치망이 통째로 휜다.

문제는 `terminal_obs` 가 **리셋 전** 상태의 49 채널이라는 것이다.  `BatchState` 는
부를 때마다 이력이 누적되므로 한 스텝에 두 번 부를 수 없다.  그래서 **거울 인스턴스**
(`term_obs`)를 하나 더 두고, 매 스텝 본체의 지속 상태를 `copy_` 로 받아 `S_final` 로
한 번 더 굴린다 (`_mirror`).  본체를 복제했다 되돌리는 방법은 못 쓴다 --
`gpu/obs.py` 가 그래프 대응으로 바뀌면서 지속 상태의 `data_ptr()` 이 불변이어야
하게 됐고, 되돌리기가 그 주소를 갈아 끼우기 때문이다.  값은 `aux["term_obs"]` 로
나가고, 실제로 곱하는 것은 학습기다 (가치망은 저쪽에 있다).

`bootstrap=False` 면 거울을 아예 안 만든다 (관측 계산이 반으로 준다).

## CUDA 그래프 -- 한 스텝을 통째로 뜬다

`graph="full"` 이면 **엔진 + 관측 + 보상 + 프레임스택**이 한 그래프다 (`_body` 가
그 한 스텝이고, eager 로도 그래프로도 **같은 코드**가 돈다).  이 파이프의 병목은
계산이 아니라 커널 실행 대기라, 환경 4,096 에서 관측+보상만 재도 eager 45.6 ms 대
그래프 1.95 ms 다.  대신 세 가지를 지켜야 한다.

  * 입력은 **고정 주소 디바이스 텐서**여야 한다 (`_act_in` · `_foe_del_in` ...).
    파이썬 상수로 텐서를 만드는 호출이 하나라도 들어가면 H2D 복사가 껴서 캡처가
    거부된다 -- `combat.decode_action` 이 그래서 못 들어가고, 같은 값을 내는
    `_decode` 를 따로 뒀다.
  * 출력은 **그래프 풀의 버퍼**다.  `stack` · `rew` · `done` 은 다음 재생에
    덮이므로 쓰는 쪽이 그 스텝 안에서 복사해야 한다.
  * 보상 가중치는 **텐서**라 재캡처 없이 바뀐다 (`rw.refresh()` 가 제자리로 대입,
    `train_gpu` 가 이터마다 부른다).  재캡처(`recapture()`)는 커널 구성이 바뀔 때만.

`_check_graph_matches_eager` 가 두 경로의 값을 대조한다 (최대오차 0 이어야 한다).

## 상대 좌석

    opponent="ace"    좌석 1 을 `combat.ace_deltas` 가 몬다.  리그가 없으면 봇
                      계산까지 그래프 **안**에 들어간다 -- 제일 빠르다.
    opponent="self"   좌석 1 을 **얼린 정책 스냅샷**이 몬다.  스냅샷 `n_slots` 개를
                      환경 축으로 갈라 붙이므로(0..B/K, B/K..2B/K, ...) 한 판이
                      도중에 상대를 바꾸지 않는다.  상대도 49 채널을 보고 4 프레임
                      쌓는다 -- **규약은 `my_network.FrameStacker` 와 같다**
                      (새 관측이 맨 뒤, 판이 시작하면 버퍼 0).
    opponent="static" 좌석 1 이 아무것도 안 한다 (행동 4 = 델타 0).  속도 측정용.

상대 좌석의 관측은 `S.flip(1)` -- 축 1 이 [나, 상대] 이므로 뒤집으면 상대 시점이다.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))
# `combat.load_dynamics` 가 `from combat_plant import ...` 로 6-DOF 를 늦게 읽는다.
# 그 임포트는 `gpu/` 가 경로에 있어야 걸린다.
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from gpu import combat as C                                  # noqa: E402
from gpu import obs as GO                                    # noqa: E402
from gpu import obs_v2 as GO2                                # noqa: E402
from gpu import obs_v3 as GO3                                # noqa: E402
from gpu import obs_v8 as GO8                                # noqa: E402  (판 8 = 판 3 + 고도 칸 직선)
from gpu import obs_v9 as GO9                                # noqa: E402  (판 9 = 판 8 을 안에서 돌리고 94 칸으로 모은다)
from gpu import obs_v11 as GO11                              # noqa: E402  (판 11 = 판 9 94 칸 + 14 칸, 11-30)
from gpu import obs_v13 as GO13                              # noqa: E402  (판 13 = 판 11 + 출발 7 칸, 12-02)
from gpu import reward_t as GR                               # noqa: E402
import my_network as N                                       # noqa: E402
from my_env_config import TRAIN_SPAWN                       # noqa: E402
from my_network import FRAME_STACK                           # noqa: E402

def _obs_module(version: int):
    """판의 배치 관측 모듈 (`my_network.obs_module` 의 배치판 짝)."""
    return {1: GO, 2: GO2, 3: GO3, 4: GO2, 5: GO2, 6: GO3, 7: GO3, 8: GO8,
            9: GO9, 11: GO11, 13: GO13}[int(version)]                                # 판 4 의 관측 본체는 v2


#: `_body` 안에서 "융합 관측 커널이 스택에 이미 썼다" 표시 (`GpuVec._direct`).
_DIRECT = object()

#: 이산 실행에서 상대 관측의 명령 기록을 **델타 그대로** 남긴다 (2026-11-21) -- 연속 라이벌 (`league.ContRival`,
#: 교수님 연습2) 이 낸 격자 밖 델타가 가장 가까운 칸으로 뭉개지지 않게.  격자 상대는 값이 같다.
import os as _os
FOE_NOTE_DELTAS = _os.environ.get("AIRCOMBAT_FOE_NOTE_DELTAS", "0") == "1"

#: 판 기록 한 줄에 담는 값.  `drain_episodes` 가 이 순서로 내려보낸다.
EP_COLS = ("t", "outcome", "own_health", "opp_health", "steps", "reward",
           "wez_time", "first_wez", "longest_track", "min_range", "slot", "env",
           # 2026-11-19 (사용자 "뷰어에 최저 고도 · 최대 선회율"): 판 동안 내 최저 고도 [ft] · 실제 최대 선회율 [deg/s]
           "min_alt_ft", "max_turn_dps",
           # 2026-11-26 (사용자 "최대 고도도"): 판 동안 내 최고 고도 [ft]
           "max_alt_ft",
           # 2026-11-26 (사용자 "그냥 고도"): 판 동안 내 평균 고도 [ft]
           "mean_alt_ft")

#: 궤적 한 프레임에 GPU 가 담는 값.  `my_runlog.FRAME_COLS` 의 앞 24 칸 중
#: 속도를 뺀 20 개 + 조종면 8 칸이다.
#:
#: 조종면은 `combat_plant.FullDynamics.ap_cmd` `(N, 4)` 에서 꺼낸다
#: (= aileron, elevator, rudder, throttle -- `combat_plant.py:485-488`).  앞의 셋은
#: -1~1, 스로틀은 0~1 이라 `my_runlog.FRAME_COLS` 의 규격과 그대로 맞는다:
#: FLCS 의 라디안 타면 위치가 아니라 **오토파일럿 명령**이다.
#: 한때 "이 동역학이 갖고 있지 않다" 고 적혀 있었는데 틀린 주석이었다 (2026-09-17).
#: `turn_rate` 같은 간이 모델에는 `ap_cmd` 가 없으므로 그때만 NaN -> `None` 이다.
REPLAY_COLS = ("t", "own_x", "own_y", "own_h", "own_phi", "own_theta", "own_psi",
               "opp_x", "opp_y", "opp_h", "opp_phi", "opp_theta", "opp_psi",
               "own_health", "opp_health", "in_wez", "opp_in_wez", "track_time",
               "own_a", "opp_a",
               "own_ail", "own_ele", "own_rud", "own_thr",
               "opp_ail", "opp_ele", "opp_rud", "opp_thr",
               # 연속 행동 (2026-11-20): 위 own_a · opp_a 자리에 기수 델타 [deg], 여기 속도 델타 [kt].  이산이면 NaN
               "own_dv_c", "opp_dv_c")


#: 보조 예측 head 의 지평 [스텝].  20 Hz 이므로 (상대 +0.5 s, 나 +1.0 s).
AUX_HORIZON = ((10, 1), (20, 0))
AUX_DIM = 3 * len(AUX_HORIZON)

# --- v2 보조 타깃 (관측 v2 실행에서만) ------------------------------------------
#
# v1 (`AUX_HORIZON`, 등속 잔차 둘) 은 그대로 두고 v2 는 따로 세운다.
#
#   잔차 8 x 3   상대·나 x (0.5, 1, 2, 3 s).  **등가속** 외삽의 잔차 --
#                p + v t + a t^2 / 2 를 뺀다.  a 는 관측과 같은 재구성 가속도
#                (`gpu/obs_v2.BatchState.acc`).  v2 입력에 가속도가 있으므로 등속
#                잔차는 "입력의 가속도 x t^2" 로 거의 풀려 배울 것이 없다 -- 남는
#                것은 "지금 선회를 바꿀까" (반전, 롤아웃) 곧 기동 의도다.  내 body.
#   교전 2 x 5   1 / 2 s 뒤의 ATA (sin, cos), AA (sin, cos), 거리.  환경 기수벡터.
#   피해 1 x 2   앞으로 2 s 동안 줄 / 받을 피해 (체력 차분).
#
# 우리 행동은 오토파일럿 목표(+-30 도)이고 최대 선회율이 6~10 deg/s 라 기동이 드러나는
# 데 3~5 초가 걸린다 -- 0.5 초 잔차는 중앙값이 4 m 뿐이었다.  롤아웃이 96 스텝이라
# 60 스텝 지평은 앞 36 스텝만 타깃을 가진다 (마스크 규칙은 v1 과 같다).
AUX2_RESID = ((10, 1), (10, 0), (20, 1), (20, 0), (40, 1), (40, 0), (60, 1), (60, 0))
AUX2_ENG = (20, 40)
AUX2_DMG = 40
#: 🔴 **보조 상대 예측 -- 특권 칸 (11-30 계획 T4-4)**: `AIRCOMBAT_AUX_PRIV=1` 이면 맨 뒤에 묶음 하나 (특권 14 칸 = 상대의 실제 직전
#: 5 수 · 오토파일럿 목표 오차, 그 스텝 값) 를 더한다.  정책 몸통이 상대 의도를 맞히게 된다 (추론 비용 0).  타깃 커널
#: (`fused_rollout.aux2`) 은 앞 36 칸 (`AUX2_CORE_DIM`) 만 쓰고, 특권 칸은 롤아웃 버퍼의 관측 뒤 14 열에서 베낀다 (`_build_aux`).
AUX2_PRIV = 14 if _os.environ.get("AIRCOMBAT_AUX_PRIV", "0") == "1" else 0
AUX2_CORE_GROUPS = ([3] * len(AUX2_RESID) + [5] * len(AUX2_ENG) + [2])
AUX2_CORE_DIM = sum(AUX2_CORE_GROUPS)
AUX2_GROUPS = AUX2_CORE_GROUPS + ([AUX2_PRIV] if AUX2_PRIV else [])
AUX2_DIM = sum(AUX2_GROUPS)
#: 차원 -> 그 차원의 마스크 묶음 번호.  `train_gpu` 가 손실의 무게를 이것으로 편다.
AUX2_EXPAND = tuple(g for g, w in enumerate(AUX2_GROUPS) for _ in range(w))


@torch.no_grad()
def aux_targets(states: torch.Tensor, starts: torch.Tensor,
                scale_m) -> tuple[torch.Tensor, torch.Tensor]:
    """등속 외삽 **잔차** 타깃.  `(T,B,6)` 과 유효 마스크 `(T,B,2)`.

    `states` (T,B,2,9) 는 매 스텝 정책이 본 그 시점의 서버 9 값이고,
    `starts` (T,B) 는 SB3 규약의 `episode_starts` (= 직전 스텝의 done) 다.

    ## 왜 잔차인가

    미래 위치를 그냥 맞히게 하면 답의 대부분이 직선 외삽이라 몸통이 배울 것이
    없다 (기수와 속도만 읽으면 끝난다).  등속분

        p_hat(t+k) = p(t) + v(t) * k * dt

    을 빼면 남는 것은 **그 사이에 얼마나 꺾었는가**뿐이다.  상대 쪽 잔차는 곧
    "상대의 기동 의도"이고, 그것을 맞히려면 몸통이 관측을 계속 읽어야 한다.

    ## 프레임

    잔차는 **내 body 프레임**으로 돌린다.  월드 좌표로 주면 망이 방위(psi)를
    외워 버린다 -- 관측 49 채널이 절대 방위를 일부러 안 넣은 것과 같은 이유다.
    변환은 `gpu/obs.py` 의 `_w2b` 를 그대로 쓴다 (관측과 같은 프레임이어야
    한다).  NED 뒤집기도 `BatchState._plane` 과 같다:
    위치 `[y, x, -h]`, 속도 `[vy, vx, -vz]`, 각도는 도 변환만.

    ## 마스크 -- 판 경계를 건너뛴 타깃은 버린다

    `t` 와 `t+k` 사이에 리셋이 있으면 두 상태가 **다른 판**의 것이라, 그 잔차는
    수백 km 짜리 쓰레기다.  `starts` 의 누적합 차이가 0 인 구간만 남긴다.
    롤아웃 끝의 마지막 `k` 스텝도 타깃이 없으므로 마스크가 0 이다.
    """
    T, B = starts.shape
    dev, dt = states.device, states.dtype
    pos = torch.stack((states[..., 1], states[..., 0], -states[..., 2]), -1)
    vel = torch.stack((states[..., 7], states[..., 6], -states[..., 8]), -1)
    rot = torch.stack((states[..., 3], states[..., 4], states[..., 5]), -1) * GO.DEG
    cum = torch.cumsum(starts, dim=0)

    tgt = torch.zeros(T, B, AUX_DIM, device=dev, dtype=dt)
    msk = torch.zeros(T, B, len(AUX_HORIZON), device=dev, dtype=dt)
    for j, (k, seat) in enumerate(AUX_HORIZON):
        if k >= T:                       # 롤아웃이 지평보다 짧으면 그 항은 없다
            continue
        m, s = slice(0, T - k), slice(k, T)
        res = pos[s, :, seat] - (pos[m, :, seat] + vel[m, :, seat] * (k * C.DT))
        me = rot[m, :, 0]
        b = GO._w2b(me[..., 0], me[..., 1], me[..., 2], res)
        tgt[m, :, 3 * j:3 * j + 3] = b / float(scale_m[j])
        msk[m, :, j] = ((cum[s] - cum[m]) == 0).to(dt)
    return tgt, msk


@torch.no_grad()
def aux_targets_v2(states: torch.Tensor, acc: torch.Tensor, health: torch.Tensor,
                   starts: torch.Tensor, scale) -> tuple[torch.Tensor, torch.Tensor]:
    """v2 보조 타깃 `(T,B,AUX2_DIM)` 과 묶음 마스크 `(T,B,len(AUX2_GROUPS))`.

    `states` (T,B,2,9) 서버 값, `acc` (T,B,2,3) 그 시점의 재구성 가속도 (NED),
    `health` (T,B,2) [나, 상대] 그 시점의 체력, `starts` 는 `episode_starts`.
    `scale` 은 차원별 나눔수 (`train_gpu.AUX2_SCALE`).  마스크 규칙은 `aux_targets`
    와 같다 -- `t` 와 `t+k` 가 다른 판이거나 `t+k` 가 롤아웃 밖이면 0.
    """
    T, B = starts.shape
    dev, dt = states.device, states.dtype
    # 🔴 **마스크 0 자리 타깃은 0 으로 채운다** (2026-09-23, NaN 사망의 원인).  `t` 와 `t+k` 가
    # 다른 판이면(옛 판 끝 -> 새 판 스폰) 잔차가 "옛 판 위치 - 새 스폰" 이라 수십 km 이고,
    # 나눔수가 0.6~0.7 m 라 6.5 만을 넘는다 -- `build_aux` 가 fp16 으로 담으면 inf, 손실의
    # `(y - inf)^2 * 0` 이 NaN 이 되어 가중치를 깬다 (원점에서 ~39 km 밖에서 끝나는 판 --
    # 정책이 이탈을 배우면 수십 이터 뒤에 처음 난다).  원래 버리는 값이라 학습은 불변이다.
    def put(dst, v, ok):
        dst.copy_(torch.where(ok[..., None] > 0, v, torch.zeros((), device=dev, dtype=dt)))

    pos = torch.stack((states[..., 1], states[..., 0], -states[..., 2]), -1)
    vel = torch.stack((states[..., 7], states[..., 6], -states[..., 8]), -1)
    rot = torch.stack((states[..., 3], states[..., 4], states[..., 5]), -1) * GO.DEG
    cum = torch.cumsum(starts, dim=0)
    sc = torch.as_tensor(scale, device=dev, dtype=dt)
    tgt = torch.zeros(T, B, AUX2_DIM, device=dev, dtype=dt)
    msk = torch.zeros(T, B, len(AUX2_GROUPS), device=dev, dtype=dt)

    def same(k):
        m, s_ = slice(0, T - k), slice(k, T)
        return m, s_, ((cum[s_] - cum[m]) == 0).to(dt)

    col, g = 0, 0
    for k, seat in AUX2_RESID:
        if k < T:
            m, s_, ok = same(k)
            tau = k * C.DT
            pred = (pos[m, :, seat] + vel[m, :, seat] * tau
                    + 0.5 * acc[m, :, seat].to(dt) * (tau * tau))
            me = rot[m, :, 0]
            b = GO._w2b(me[..., 0], me[..., 1], me[..., 2], pos[s_, :, seat] - pred)
            put(tgt[m, :, col:col + 3], b / sc[col:col + 3], ok)
            msk[m, :, g] = ok
        col, g = col + 3, g + 1
    for k in AUX2_ENG:
        if k < T:
            m, s_, ok = same(k)
            st = states[s_]
            dp = pos[s_, :, 1] - pos[s_, :, 0]
            r = dp.norm(dim=-1)
            nose = torch.stack((torch.cos(st[..., 5]), torch.sin(st[..., 5]),
                                -torch.sin(st[..., 4])), -1)          # (T-k,B,2,3)
            ac, as_ = GO2._angle_cs(dp, nose[..., 0, :])
            bc, bs = GO2._angle_cs(dp, nose[..., 1, :])
            v = torch.stack((as_, ac, bs, bc, r), -1)
            put(tgt[m, :, col:col + 5], v / sc[col:col + 5], ok)
            msk[m, :, g] = ok
        col, g = col + 5, g + 1
    k = AUX2_DMG
    if k < T:
        m, s_, ok = same(k)
        d = torch.stack((health[m, :, 1] - health[s_, :, 1],
                         health[m, :, 0] - health[s_, :, 0]), -1)
        put(tgt[m, :, col:col + 2], d / sc[col:col + 2], ok)
        msk[m, :, g] = ok
    return tgt, msk


def _state_names(st) -> tuple:
    """`BatchState` 의 지속 상태 이름.

    `gpu/obs.py` 가 CUDA 그래프에 들어가려고 `STATE` 목록을 공표했으므로 그것을
    쓴다.  없으면 텐서 속성을 전부 훑는다 -- 그쪽이 목록을 손보는 중에도 이
    파일이 조용히 한 칸을 빠뜨리지 않게 하는 보험이다.
    """
    got = getattr(st, "STATE", None)
    if got:
        return tuple(got)
    return tuple(k for k, v in vars(st).items() if isinstance(v, torch.Tensor))


def _mirror(src, dst, names) -> None:
    """`src` 의 지속 상태를 `dst` 로 **제자리 복사**한다.

    예전에는 `src` 를 통째로 복제해 뒀다가 호출 뒤 `setattr` 로 되돌렸는데,
    `gpu/obs.py` 가 그래프 대응으로 바뀌면서 그 방법을 쓸 수 없게 됐다 --
    이제 그쪽 지속 상태는 **`data_ptr()` 이 불변이어야** 하고, 되돌리기가
    주소를 갈아 끼운다.  거울 인스턴스를 하나 두고 `copy_` 로 맞추면 양쪽 다
    자기 버퍼를 그대로 들고 있어 그 계약을 안 깬다 (그래프 캡처도 가능하다).
    """
    for k in names:
        getattr(dst, k).copy_(getattr(src, k))


def _spread(bounds, want: int, device) -> torch.Tensor:
    """좌석 경계 안에서 **좌석마다 같은 수**씩, 블록 안에서도 균등 간격으로 뽑는다.

    `bounds` 는 `[0, b1, ..., n]` 꼴의 좌석 경계다 (`GpuVec._bounds`).  돌려주는
    것은 오름차순 환경 번호 (long).

    🔴 **왜 좌석당 균등인가.**  좌석은 연속 블록이라 (`league.SeatPlan.env_seat`)
    앞에서 `want` 개를 자르면 표본이 좌석 한둘 안에 통째로 들어간다.  블록은
    전부 **같은 크기**이므로 (환경 수가 좌석의 배수여야 한다 -- `__init__` 의
    ValueError) "좌석당 균등" 과 "좌석 크기 비례" 는 여기서 같은 뜻이다.
    구성원 수준에서는 저절로 비례가 된다: PFSP 가 한 상대에게 6~12 좌석을
    주므로 좌석을 많이 받은 상대가 그만큼 많은 줄을 남긴다.  즉 상대별 비교는
    좌석 단위로 공평하고 "이번 롤아웃의 모습" 은 구성원 단위로 보존된다.

    `want` 가 좌석 수보다 적으면 **좌석당 1 개로 올린다** -- 결과가 `want` 보다
    커지지만, 좌석 하나가 통째로 비면 이 표본의 존재 이유가 없어진다.
    """
    z = torch.zeros(0, device=device, dtype=torch.int64)
    g = max(0, len(bounds) - 1)
    if want <= 0 or g == 0:
        return z
    per = max(1, int(want) // g)
    out = []
    for s in range(g):
        lo, hi = int(bounds[s]), int(bounds[s + 1])
        w = hi - lo
        if w <= 0:
            continue
        k = min(per, w)
        out.append(lo + (torch.arange(k, dtype=torch.int64) * w) // k)
    return torch.cat(out).to(device) if out else z


class GpuVec:
    """B 판을 GPU 에서 동시에 돌리는 벡터 환경."""

    def __init__(self, n_envs: int = 1024, device: str = "cuda",
                 opponent: str = "self", n_slots: int = 4,
                 t_max: float = 200.0, seed: int = 0,
                 graph: bool = True, dtype=torch.float32,
                 bootstrap: bool = True, log_envs: int = 64,
                 replay_env: int | str | None = 0, league=None,
                 compile: bool = False, obs_version: int = 1,
                 fused_obs: bool | None = None, obs_stack: int = 1, obs_gap: int = 1) -> None:
        if opponent not in ("ace", "self", "static"):
            raise ValueError(f"opponent {opponent!r}")
        # 리그를 물리면 상대 좌석의 주인이 바뀐다.  **임포트는 하지 않는다** --
        # 오리 타이핑으로 받으므로 `gpu/league.py` 가 없어도 이 파일은 돈다.
        self.league = league
        if league is not None:
            opponent = "self"        # 상대도 49 채널을 보고 4 프레임 쌓는다
        self.n = int(n_envs)
        self.device = torch.device(device)
        self.dtype = dtype
        self.opponent = opponent
        # --- 관측 판 (`my_network.OBS_VERSION`) --------------------------------
        #
        #   v1  49 채널 x 4 프레임 = 196.  **예전 그대로다** (아래 v1 갈래는 안 바뀌었다)
        #   v2  343 채널 x 1 + 가치망 특권 18 = 361.  상대(`foe_stack`)는 특권 없이 343
        #
        # v2 의 특권 18 칸은 학습자 스택의 **맨 뒤**에 붙는다 (`_push`).  정책망은 그
        # 칸을 가려 못 보고 (`my_network.ObsNorm.keep`) 가치망만 본다.
        #   v3  389 채널 x 1 + 특권 18 = 407 (`gpu/obs_v3`, v2 343 칸 + 46).  특권 · 정규화 ·
        #       aux · 융합 관측 커널 경로는 v2 와 같다 (`fused_obs` 가 `bs.version` 으로 v3 커널)
        self.obs_version = int(obs_version)
        self.OM = _obs_module(self.obs_version)
        self.n_stack = N.frame_stack(self.obs_version)
        self.dim = self.OM.DIM
        self.priv_dim = N.priv_dim(self.obs_version)
        #: v4 -- 뒤 칸(특권 18 + 원시 22)을 정책망도 본다.  상대 좌석도 같은 폭을 상대 시점으로 받는다
        self.see_extra = N.sees_extra(self.obs_version)
        #: 판 9 -- 관측 상태 (`gpu/obs_v9.BatchState`) 가 판 8 의 389 칸을 내고 `_v9_compose` 가 94 칸으로 모은다.
        #: 스택 배치는 판 2 · 3 과 같다: [관측 94 | 가치망 특권 14], 상대 좌석은 94.
        self.v9 = self.obs_version in (9, 11, 13)          # 판 11 은 판 9 경로 그대로 + 뒤 14 칸 (`gpu/obs_v11`)
        #: 관측 본체 폭 (뒤 칸 없음)
        self.base_dim = self.dim * self.n_stack
        #: 상대 좌석이 보는 폭 (v2 · v3 특권 없음, v4 는 뒤 칸까지, v5 는 가공 25 칸까지)
        self.foe_dim = self.base_dim + (N.EXTRA_DIMS[self.obs_version] if self.obs_version in N.EXTRA_DIMS
                                        else self.priv_dim if self.see_extra else 0)
        #: 학습자 정책 입력 폭
        self.obs_dim = self.base_dim + self.priv_dim
        #: 학습자 · 셀프플레이 좌석 정책 입력의 프레임 겹 (11-29 사용자: "모든 칸을 4 배로 쌓아" -- 판 10 = 판 9 x 4).
        #: 안쪽 스택 (`stack`, [관측 | 특권]) 은 그대로 두고, 정책이 받는 `pstack` = [o_{t-3} | o_{t-2} | o_{t-1} | o_t | 특권]
        #: (CPU `my_network.FrameStacker` + `pad_priv` 와 같은 배치 -- 판 시작에 앞 프레임 0).  상대 좌석 `foe_stack` (라이벌 입력) 은 그대로.
        self.obs_stack = int(obs_stack)
        #: 프레임 간격 (판 10: 3 -- [o_{t-9} | o_{t-6} | o_{t-3} | o_t], `my_network.FrameStacker(gap=)`)
        self.obs_gap = int(obs_gap)
        self._odim = self.obs_dim
        if self.obs_stack > 1:
            self.obs_dim = self.base_dim * self.obs_stack + self.priv_dim
        self.action_n = C.ACTION_N
        self.bootstrap = bool(bootstrap)
        self.dt = C.DT
        self.log_envs = max(0, min(int(log_envs), self.n))
        #: 궤적 지정.  `None` 없음 / 정수 그 환경 하나 / `"seats"` 좌석마다 하나.
        #: 실제 환경 번호는 좌석 경계가 정해진 뒤 아래에서 확정한다.
        self._rp_spec = replay_env

        _SP = TRAIN_SPAWN
        from os import environ as _os_env
        # 배치는 `my_env_config.TRAIN_SPAWN` 하나를 따른다 (CPU 맞대결 · 관전과 같은 배치)
        self.eng = C.BatchEngine(self.n, device=device, dtype=dtype, seed=seed,
                                 t_max=t_max, auto_reset=True, spawn=_SP.layout,
                                 swap_p=float(_os_env.get("AIRCOMBAT_SWAP_P")
                                              or (0.5 if _SP.layout == "arena" else 0.7)),
                                 arena_x_m=_SP.arena_x_m, arena_speed_kt=_SP.arena_speed_kt,
                                 arena_speed_frac=_SP.arena_speed_frac,
                                 heading_jitter_deg=_SP.heading_jitter_deg)
        self.obs = self.OM.BatchState(self.n, dt=C.DT, t_max=t_max,
                                      device=device, dtype=dtype)
        # 잘린 판의 terminal 관측을 만드는 거울.  매 스텝 `self.obs` 의 지속
        # 상태를 그대로 복사받아 `S_final` 로 한 번 더 굴린다 (`_mirror` 참고).
        self.term_obs = (self.OM.BatchState(self.n, dt=C.DT, t_max=t_max,
                                            device=device, dtype=dtype)
                         if bootstrap else None)
        self._state_names = _state_names(self.obs)
        self.rw = GR.BatchReward(self.n, device=device, dtype=dtype)
        # --- 착취자 구간의 보상 성향  (2026-09-18) ---------------------------
        #
        # 리그가 착취자를 데리고 있으면 **환경 구간마다 다른 보상 가중치**를 쓴다.
        # `league.BlendedReward` 가 `rw.step(..., raw=True)` 로 곱하기 전 항을 받아
        # `sum_k w_k[env] * term_k[env]` 를 스스로 한다 -- `reward_t.py` 는 한 글자도
        # 안 고친다.  🔴 **Main 구간의 가중치는 `my_reward.yaml` 그대로**이고
        # (`BlendedReward` 의 기본값이 `league.BASE`), 그것을 `guards.py` [5] 가 검사한다.
        #
        # **캡처 전에 갈아 끼워야 한다** -- 아래 `_capture()` 가 `_body` 를 뜨고
        # `_body` 가 `self.rw.step` 을 부르므로, 뒤에 바꾸면 그래프는 옛 것을 계속 쓴다.
        # 재대입은 여기 한 번뿐이고 스텝마다 일어나지 않으므로 캡처와 무관하다.
        self._exp_spans = []
        if league is not None and getattr(league, "exp_names", None):
            self._exp_spans = league.exp_spans_env()
            if self._exp_spans:
                from league import BlendedReward
                self.rw = BlendedReward(self.rw, self._exp_spans, self.n,
                                        device=device)
        self.gamma = self.rw.gamma

        # 상대 좌석
        self.foe_obs = None
        self.foe_pols: list = []
        self.slot_of = torch.zeros(self.n, device=self.device, dtype=torch.int64)
        if opponent == "self":
            self.foe_obs = self.OM.BatchState(self.n, dt=C.DT, t_max=t_max,
                                              device=device, dtype=dtype)
            if league is not None:
                # 좌석은 리그가 정한다.  `SeatPlan.block` 은 올림 나눗셈이라
                # 환경 수가 좌석의 배수가 아니면 **마지막 좌석만 작아진다**
                # (48 좌석 x 16,384 이면 310 : 342).  좌석마다 판 수가 달라지면
                # Elo 표본이 한 좌석만 얇아지므로 여기서 소리를 낸다.
                self.n_slots = int(league.seats)
                blk = int(league.plan.block)
                self._bounds = [min(i * blk, self.n)
                                for i in range(self.n_slots + 1)]
                self.slot_of = league.plan.env_seat().to(self.device)
                if self.n % self.n_slots:
                    raise ValueError(
                        f"환경 {self.n} 이 좌석 {self.n_slots} 의 배수가 아니다 "
                        f"-- 마지막 좌석만 {self.n - blk * (self.n_slots - 1)} 판을 "
                        f"받는다.  {blk * self.n_slots} 나 "
                        f"{(self.n // self.n_slots) * self.n_slots} 로 맞춰라.")
            else:
                self.n_slots = max(1, int(n_slots))
                self._bounds = [(i * self.n) // self.n_slots
                                for i in range(self.n_slots + 1)]
                for i in range(self.n_slots):
                    self.slot_of[self._bounds[i]:self._bounds[i + 1]] = i
        else:
            self.n_slots = 0

        f = dict(device=self.device, dtype=dtype)
        self.stack = torch.zeros(self.n, self._odim, **f)
        self.foe_stack = (torch.zeros(self.n, self.foe_dim, **f)
                          if opponent == "self" else None)
        self._static = torch.full((self.n,), C.ACT.NOOP, device=self.device,
                                  dtype=torch.int64)     # 델타 0 (기수 0, 속도 0) -- 9 칸 격자에선 4
        self._minus1 = torch.full((self.n,), -1, device=self.device,
                                  dtype=torch.int64)
        self._acts = self._static
        self._facts = self._minus1
        #: 좌석 배치가 **판 도중에** 바뀐 환경.  그 판은 상대가 둘이었으므로
        #: 전적에 안 넣는다 (보상은 그대로 유효해서 학습 데이터로는 쓴다).
        #: `train_gpu` 가 `seat_plan()` 뒤에 `mark_tainted()` 를 부른다.
        self._taint = torch.zeros(self.n, device=self.device, dtype=torch.bool)
        # 행동 인덱스를 델타로 되돌리는 격자.  리그가 주는 상대 델타에서
        # 이산 인덱스를 되찾는 데 쓴다 (`_deltas_to_index`).
        self._hgrid = torch.tensor(C.DELTA_HEADING_DEG, device=self.device,
                                   dtype=dtype)
        self._vgrid = torch.tensor(C.DELTA_SPEED_KT, device=self.device,
                                   dtype=dtype)

        # 판 누적 (전부 GPU).  끝나는 순간에만 기록 버퍼로 옮긴다.
        z = lambda: torch.zeros(self.n, **f)               # noqa: E731
        self.ep_ret, self.ep_wez, self.ep_long = z(), z(), z()
        self.ep_first = torch.full((self.n,), -1.0, **f)
        self.ep_min_r = torch.full((self.n,), float("inf"), **f)
        self.ep_min_alt = torch.full((self.n,), float("inf"), **f)
        self.ep_max_alt = torch.full((self.n,), float("-inf"), **f)
        self.ep_alt_s, self.ep_alt_n = z(), z()
        self.ep_max_tr = torch.zeros(self.n, **f)
        self.ep_hprev = torch.zeros(self.n, **f)
        self.ep_steps = torch.zeros(self.n, device=self.device, dtype=torch.int64)

        # --- 착취자 좌석의 판 누적  (2026-09-18) ------------------------------
        #
        # 착취자 좌석은 **판 기록(`_log_idx`)에서 빠져 있다** (바로 아래 주석) --
        # 그 좌석의 "나" 는 Main 이 아니고 보상 함수도 다르기 때문이다.  그래서
        # `progress_exp_*.json` 에 `rollout/ep_rew_mean` 이 통째로 없었다: 착취자
        # 셋이 **각자 다른 가중치**로 배우는데 그 보상이 실제로 먹는지 볼 곡선이
        # 하나도 없었다는 뜻이다.
        #
        # 판 기록을 착취자까지 늘리는 대신 **합계만** 좌석 구간별로 따로 센다 --
        # `ep_ret` 은 이미 `BlendedReward` 가 낸 **그 좌석의 보상**이므로
        # (`self.rw` 가 통째로 갈려 있다) 여기서 나오는 리턴은 자동으로 착취자
        # 자신의 목적함수다.  Main 것을 나눠 쓰는 것이 아니다.
        #
        # 🔴 **여기서 값을 읽지 않는다.**  `_accumulate` 는 스텝마다 돌고
        # `bool()`/`.item()` 한 줄이 곧 호스트 동기화다.  (E+1, 3) 짜리 장치
        # 텐서에 `index_add_` 로 제자리 누적만 하고, 내리는 것은 롤아웃 끝의
        # `take_exp_stats()` 한 번뿐이다 -- `league.report`/`drain` 과 같은 규약.
        # 마지막 칸 `E` 는 **Main 환경을 버리는 쓰레기통**이다 (분기 없이 한 번에
        # 더하려고 둔다).
        self._exp_stat_names: list[str] = [nm for nm, _l, _h in self._exp_spans]
        self._exp_bucket = None
        self._exp_acc = None
        if self._exp_stat_names:
            E = len(self._exp_stat_names)
            bkt = torch.full((self.n,), E, device=self.device, dtype=torch.int64)
            for j, (_nm, lo, hi) in enumerate(self._exp_spans):
                bkt[lo:min(hi, self.n)] = j
            self._exp_bucket = bkt
            #: 열 = (리턴 합, 스텝 합, 판 수).  **판 수를 같이 들고 다닌다** --
            #: 판수 없는 평균은 이 저장소가 여러 번 헛짚은 수다.
            self._exp_acc = torch.zeros(E + 1, 3, **f)
            #: 고도 (11-26 사용자 "착취자 고도도"): 끝난 판의 (최저 합, 최고 합, 평균 합) 과 가장 낮은 판 · 가장 높은 판 [ft]
            self._exp_alt = torch.zeros(E + 1, 4, **f)          # + 최대 선회율 합 [deg/s]
            self._exp_tr = torch.zeros(E + 1, **f)              # 가장 크게 돈 판
            self._exp_lo = torch.full((E + 1,), float("inf"), **f)
            self._exp_hi = torch.full((E + 1,), float("-inf"), **f)

        # --- 기록 표본 -- 좌석에 고르게 -------------------------------------
        #
        # 🔴 전에는 `[:log_envs]` 로 **앞에서 잘랐다.**  좌석이 연속 블록이라
        # (`league.SeatPlan.env_seat`) 그 표본이 좌석 한둘 안에 통째로 들어간다:
        # 환경 65,472 · 좌석 48 이면 블록이 1,364 라 `--log-envs 1024` 가
        # **좌석 0 하나**였다.  판 기록의 상대가 `self@819`, `self@882` … 로
        # 정확히 252 판씩 찍힌 것은 여러 상대를 만나서가 아니라 **좌석 0 의
        # 주인이 스냅샷마다 바뀐** 것이고, 좌석표 맨 뒤에 있는 `ace` 는 한 줄도
        # 남지 않았다.  집계(`rollout/*_rate`)는 이미 `League.take_outcomes()`
        # 가 48 좌석 전부를 세므로 **여기서 고치는 것은 디스크에 남기는 표본**뿐이다.
        seat_bnd = getattr(self, "_bounds", None) or [0, self.n]
        # 🔴 **착취자 좌석은 판 기록에서 뺀다.**  그 좌석의 "나" 는 Main 이 아니라
        # 착취자이고 **보상 함수 자체가 다르다** (`BlendedReward`).  섞으면
        # `rollout/ep_rew_mean` 이 두 목적함수의 평균이 되어 Main 의 곡선이
        # 조용히 틀린다 -- 곡선에는 "조금 내려갔네" 로만 보인다.  착취자 쪽은
        # `pool_w.json` 의 `exp` 와 `progress_exp_*.json` 으로 따로 본다.
        if league is not None and getattr(league, "exp_names", None):
            ms = int(league.main_seats)
            seat_bnd = seat_bnd[:ms + 1]
        self._log_idx = _spread(seat_bnd, self.log_envs, self.device)
        self.log_envs = int(self._log_idx.numel())
        #: 기록 표본이 덮는 좌석 수.  `_spread` 가 빈 블록이 아닌 한 좌석마다
        #: 최소 하나를 넣으므로 좌석 수 그대로다 (전에는 1 이었다).
        self.log_seats = (0 if not self.log_envs else
                          sum(1 for s in range(len(seat_bnd) - 1)
                              if seat_bnd[s + 1] > seat_bnd[s]))
        self._rp_idx = self._replay_pick(self._rp_spec, seat_bnd)
        #: 궤적을 남기는 환경 번호 목록 (없으면 `None`).  `train_gpu._Episodes`
        #: 가 이것으로 궤적 줄기와 판 기록 줄을 짝짓는다.
        self.replay_env = (None if self._rp_idx is None
                           else [int(v) for v in self._rp_idx.tolist()])

        # --- 착취자 궤적  (2026-09-19) ---------------------------------------
        #
        # 🔴 **집계와 궤적은 다른 문제다.**  바로 위에서 착취자 좌석을 잘라 낸 것은
        # **판 기록(집계·곡선)** 때문이다 -- 그 좌석은 보상 함수가 다르므로
        # (`BlendedReward`) Main 의 `rollout/ep_rew_mean` 에 섞이면 두 목적함수의
        # 평균이 되어 조용히 틀린다.  그 판단은 그대로 둔다.
        #
        # 그런데 **궤적(리플레이)까지 같이 빠져 있었다.**  궤적은 평균에 들어가는
        # 수가 아니라 판 하나를 그대로 되돌려 보는 그림이라, **실행별로 따로**
        # 저장하면 Main 곡선은 한 글자도 안 오염된다.  그래서 착취자 성향마다
        # **환경 하나**를 골라 별도 줄기로 쌓고, `train_gpu._Episodes` 가 그것을
        # `runs/<Main>/exp_<성향>/` 아래에 따로 떨군다.
        #
        # 성향당 하나면 충분하다: 한 성향의 좌석 5 개는 같은 정책·같은 보상이라
        # 좌석을 늘려도 보이는 것이 같고, 디스크는 실행당 리플레이 수만 늘린다
        # (`my_runlog.REPLAY_EXP_KEEP` 의 근거를 봐라).
        self._xrp_idx = None
        #: `[(성향, 환경 번호)]`.  `train_gpu._Episodes` 가 줄기를 성향에 짝짓는다.
        self.exp_replay_env: list[tuple[str, int]] = []
        if self._rp_idx is not None and self._exp_spans:
            sel = [(nm, int(lo)) for nm, lo, hi in self._exp_spans
                   if 0 <= int(lo) < min(int(hi), self.n)]
            if sel:
                self.exp_replay_env = sel
                self._xrp_idx = torch.tensor([e for _nm, e in sel],
                                             device=self.device, dtype=torch.int64)

        # 🔴 **한 번에 모으고 view 로 가른다.**  Main 과 착취자를 따로 `index` 하면
        # 스텝마다 커널이 스무 개쯤 더 붙는데, 이 파이프의 병목이 계산이 아니라
        # **커널 실행 대기**(Windows WDDM, 커널당 20 us 대)라 그 자체가 비용이다.
        # 합친 인덱스로 한 번 모으고 앞/뒤를 슬라이스로 가르면 커널이 안 늘고,
        # 슬라이스는 view 라 복사도 없다.  **호스트 동기화는 여전히 0 이다.**
        self._n_log_main = int(self._log_idx.numel())
        _all = ([self._log_idx] if self._n_log_main else [])
        if self._xrp_idx is not None:
            _all.append(self._xrp_idx)
        self._log_all = torch.cat(_all) if _all else None
        self._n_rp_main = 0 if self._rp_idx is None else int(self._rp_idx.numel())
        self._rp_all = (self._rp_idx if self._xrp_idx is None
                        else torch.cat((self._rp_idx, self._xrp_idx)))

        # 롤아웃 한 벌치 판 기록.  (T, L, C) 로 쌓아 두고 한 번에 내린다.
        self._ep_buf: list[torch.Tensor] = []
        self._ep_done: list[torch.Tensor] = []
        self._rp_buf: list[torch.Tensor] = []
        self._rp_done: list[torch.Tensor] = []
        #: 착취자 쪽 같은 것.  **Main 버퍼와 절대 섞지 않는다** -- 섞는 순간
        #: `_Episodes.push` 의 결과 집계에 다른 보상의 판이 들어간다.
        self._xep_buf: list[torch.Tensor] = []
        self._xep_done: list[torch.Tensor] = []
        self._xrp_buf: list[torch.Tensor] = []
        self._xrp_done: list[torch.Tensor] = []
        #: 기록 줄의 `env` 칸.  **표본 안의 자리가 아니라 진짜 환경 번호**다 --
        #: 궤적을 붙일 줄을 이 번호로 찾는다.
        self._envno = (self._log_all.to(dtype) if self._log_all is not None
                       else torch.zeros(0, **f))
        #: 판마다 환경 번호 (실수) -- `_acc_rows` 가 판 기록 줄의 11 번 칸에 넣는다 (모은 뒤 `_envno` 와 같은 값)
        self._env_f = torch.arange(self.n, **f)

        # 궤적의 조종면 8 칸.  `FullDynamics` 는 `(n*2, 4)` 로 펴서 들고 있고,
        # 판 `i` 의 두 좌석은 `2*i`(나), `2*i+1`(상대) 이다 -- `FullDynamics.step`
        # 이 `(n,2)` 를 `reshape(self.N)` 으로 펴고 `reset` 이 마스크를
        # `repeat_interleave(2)` 로 늘리므로 섞일 수가 없다.
        self._ap_cmd = getattr(self.eng.dyn, "ap_cmd", None)
        # 판이 끝나는 스텝에는 `combat.step` 의 auto-reset 이 `ap_cmd` 를 트림
        # 스틱으로 이미 되돌려 놓았다.  그 한 프레임만 직전 값을 그대로 쓴다.
        R = 0 if self._rp_all is None else int(self._rp_all.numel())
        self._rp_ctl = (torch.zeros(R, 8, **f) if self._ap_cmd is not None
                        else torch.full((R, 8), float("nan"), **f))

        # --- 고정 주소 입력 버퍼 -------------------------------------------
        # 그래프 캡처의 요구다: 스텝마다 값이 바뀌는 입력은 **같은 자리**에
        # 덮어써야 한다.  리스트나 numpy 를 넘기면 H2D 복사가 껴서 캡처가 거부된다.
        #: 연속 행동 (`my_network.CONTINUOUS`) 이면 내 행동은 (n, 2) 실수 [-1, 1] -- 기수 · 속도
        self.cont = bool(N.CONTINUOUS)
        #: 잘게 자른 행동 격자 (`my_actions`, AIRCOMBAT_ACTION_GRID) -- 내 행동은 칸 번호 (n,) 그대로이고, 관측의
        #: 명령 기록은 연속 때처럼 **델타로** 남긴다 (나 · 상대 둘 다 -- 상대 좌석에 9 칸 · 연속 구성원이 섞여 앉는다)
        self.quant = bool(C.ACT.QUANT)
        self._act_in = (torch.zeros(self.n, 2, device=self.device, dtype=torch.float32) if self.cont
                        else torch.zeros(self.n, device=self.device, dtype=torch.int64))
        self._act_log = torch.zeros(self.n, device=self.device, dtype=torch.float32)
        #: 출력층이 Main 과 다른 착취자 (`gpu/exp_heads.py`, AIRCOMBAT_EXP_HEADS) -- 그 학습자 구간은 행동 칸 대신 이 델타
        #: [deg, kt] 를 엔진에 넣는다 (`_pre_engine`).  표시 `_ovr_m` 은 롤아웃 앞에 학습자 구간대로 (`train_gpu._own_head_mask`).
        self._ovr_on = bool(__import__("os").environ.get("AIRCOMBAT_EXP_HEADS", "").strip()) and not self.cont
        self._ovr = torch.zeros(self.n, 2, **f)
        self._ovr_m = torch.zeros(self.n, device=self.device, dtype=torch.bool)
        self._head_checked = not self._ovr_on          # 첫 롤아웃 뒤 한 번 (`train_gpu._head_check`)
        self._foe_act_in = torch.zeros(self.n, device=self.device,
                                       dtype=torch.int64)
        self._foe_del_in = torch.zeros(self.n, 3, **f)     # 상대 원시 델타
        self._track_before = torch.zeros(self.n, 2, **f)
        self._zeros_n = torch.zeros(self.n, **f)
        self._tmp = torch.zeros(self.n, self.foe_dim - self.dim, **f)
        self._term_buf = torch.zeros(self.n, self._odim, **f) if bootstrap else None
        if self.obs_stack > 1:
            #: 지난 프레임 고리 [o_{t-K+1} .. o_t] (K = (겹-1) x 간격 + 1), fp16 (값이 이미 fp16 반올림) -- 판 시작에 0
            self._K = (self.obs_stack - 1) * self.obs_gap + 1
            _Q = self.base_dim * self._K
            h16 = dict(device=self.device, dtype=torch.float16)
            self.pstack = torch.zeros(self.n, self.obs_dim, **f)
            self.pterm = torch.zeros(self.n, self.obs_dim, **f) if bootstrap else None
            self._hroll = torch.zeros(self.n, _Q, **h16)
            self.foe_pstack = (torch.zeros(self.n, self.obs_dim, **f) if self.foe_stack is not None else None)
            self._froll = torch.zeros(self.n, _Q, **h16) if self.foe_stack is not None else None
        else:
            self.pstack, self.pterm, self.foe_pstack = self.stack, self._term_buf, self.foe_stack
        self._priv_setup(f)
        #: ace 를 그래프 **안**에서 만들 수 있는 경우 (리그가 없고 상대가 ace).
        #: 리그가 있으면 배치에 ace 와 정책이 섞이므로 밖에서 만들어 넣는다.
        self._ace_in_graph = (opponent == "ace" and league is None)

        # --- CUDA 그래프 -----------------------------------------------------
        #
        #   "off"      전부 eager
        #   "engine"   엔진 한 스텝만 (`combat.enable_graph`).  관측·보상은 eager
        #   "full"     엔진 + 관측 + 보상 + 프레임스택을 **한 그래프**로
        #
        # `full` 이 기본이다.  세 계층이 전부 제자리 갱신으로 바뀌어 캡처가 되고,
        # 실측 차이가 크다 -- 환경 4,096 에서 관측+보상만 eager 45.6 ms 대
        # 그래프 1.95 ms 다.  이 파이프의 병목이 계산이 아니라 **커널 실행
        # 대기**(Windows WDDM, 커널당 20 us 대)이기 때문이다.
        mode = graph if isinstance(graph, str) else ("full" if graph else "off")
        if self.device.type != "cuda":
            mode = "off"
        self.graph_mode = mode
        self.graph = mode != "off"
        #: `torch.compile` 로 한 스텝을 융합할지.  **기본은 끔** -- 아래 주석 참고.
        self.compile = bool(compile) and self.device.type == "cuda"
        self._graph = None
        self._gout = None
        if mode == "engine":
            # 리그를 물리면 **반드시 `raw`** 다 -- 한 배치 안에 ace 좌석과 정책
            # 좌석이 섞이는데 `vs_ace` 는 전 배치를 ace 로 만든다.
            self.eng.enable_graph(mode="vs_ace" if self._ace_in_graph else "raw")

        self._last_done = torch.zeros(self.n, device=self.device,
                                      dtype=torch.bool)
        import os as _os
        # --- 관측 v2 융합 커널 (`gpu/fused_obs.py`) -----------------------------
        #
        # 관측 v2 는 torch 판이 한 번에 커널 2,000 개 남짓 (환경 65,472 에서 7.4 ms) 이고
        # 한 스텝에 셋을 부른다 (나 / 상대 / 잘린 판 부트스트랩 거울).  커널판은
        # `reset(done)` + 관측 + 부트스트랩 관측을 **한 커널**로 하고, 부트스트랩은 같은
        # 상태를 읽기만 해서 `_mirror` 복사와 거울 인스턴스가 필요 없다.  상태 텐서는
        # `BatchState` 것을 그대로 쓰므로 `reset()`·`acc`(aux 타깃)·검증 도구가 그대로다.
        # 기본 켬 (cuda, 관측 v2).  끄려면 `fused_obs=False` 나 `AIRCOMBAT_FUSED_OBS=0`.
        if fused_obs is None:
            fused_obs = _os.environ.get("AIRCOMBAT_FUSED_OBS", "1") != "0"
        # --- 리그 ace 좌석을 그래프 **안에서** (2026-09-23) ------------------------
        #
        # `League.foe_deltas` 가 ace 좌석 델타를 그래프 **밖**에서 eager 로 냈다 -- 계산은
        # 작은데 커널 실행 대기라 스텝당 약 4.4 ms (롤아웃당 0.42 s) 였다 (`foe_deltas` 머리말
        # 실측, "진짜 해법은 그래프 안").  이제 리그는 정책 좌석 델타만 내고
        # (`foe_deltas(..., ace=False)`), `_body` 가 첫머리에서 `_ace_m` 이 켜진 판만
        # `combat.ace_deltas(eng.S)` 로 덮고 상대 행동 인덱스를 다시 낸다.  같은 커널·같은
        # 입력이라 값은 비트까지 같다.  `_ace_m` 은 좌석 계획이 바뀔 때만 `copy_` (재캡처 없음).
        # 끄기 `AIRCOMBAT_ACE_IN_GRAPH=0`.
        self._ace_graph = (league is not None
                           and _os.environ.get("AIRCOMBAT_ACE_IN_GRAPH", "1") != "0")
        self._ace_m = torch.zeros(self.n, device=self.device, dtype=torch.bool)
        self._ace_key = None
        self._fused_ace = False
        if self.device.type == "cuda" and self.dtype in (torch.float32, torch.float64):
            import fused_combat as _FCB
            self._fused_ace = _FCB.ENABLED and not C.ACT.QUANT      # 커널의 칸 되찾기는 3 x 3 전용
        if self._ace_graph:
            self._refresh_ace()
        self._fo = self._ffo = None
        if fused_obs and self.OM in (GO2, GO3, GO8, GO9, GO11, GO13) and self.device.type == "cuda":
            import fused_obs as _FO
            # 판 9: 커널이 낸 389 칸은 조립 (`obs_v9.compose`) 만 읽는다 -- 옮기는 칸 · 명령 오차 · 행동 이력만
            # 계산한다 (`need`, 나머지 칸은 계산째 빠진다.  쓰는 칸 · 관측 상태는 비트 그대로)
            need = None
            if self.OM in (GO9, GO11, GO13):
                need = sorted(set(self.obs._src.tolist()) | {GO9._I8["cmd_heading_err"]}
                              | set(range(GO9._HIST0, GO9._HIST0 + 2 * GO9.M9.V2.HIST_LEN)))
            self._fo = _FO.FusedObs(self.obs, need=need)
            if self.foe_obs is not None:
                self._ffo = _FO.FusedObs(self.foe_obs, need=need)
        # --- 융합 관측이 스택에 **바로** 쓴다 (2026-09-23, 롤아웃) ------------------
        #
        # 전에는 커널이 `BatchState._out` 에 쓰고, `_push` 가 스택으로 복사한 뒤 스택 전체를
        # `x.copy_(x.to(float16))` 로 반올림했다 (상대 스택·부트스트랩 버퍼도 같다).  스텝당
        # (65,472 x 343 fp32) 을 여섯 번 넘게 왕복하는 복사 -- 그래프 안 시간의 약 15 % 였다.
        # 커널이 반올림(`cvt.rn.f16.f32`, torch `.to(float16)` 과 같은 가까운 짝수)까지 해서
        # 스택의 앞 325 열에 바로 쓰면 값은 비트까지 같다 (`_check_graph_matches_eager`,
        # `obs_v2_verify --fused` 는 기본 경로 그대로).  특권 18 열만 따로 반올림한다.
        #
        # 부트스트랩 관측(`_term_buf`)은 **끝난 판 행에만** 쓴다 -- 읽는 쪽은 시간초과 행뿐이다
        # (`train_gpu._boot_values` 가 `* timeout` 으로 곱하거나 그 행만 모은다).  전에는 스텝마다
        # 전 행에 관측 한 벌을 더 계산했다 (관측 커널 셋 중 하나 = 스텝당 약 1.3 ms).  나머지
        # 행은 예전 값이 남는다 (유한한 관측이라 `V * 0 = 0` 도 그대로다).
        # 끄기 `AIRCOMBAT_OBS_DIRECT=0`.
        self._direct = (self._fo is not None and self.n_stack == 1 and not self.v9
                        and (self.foe_obs is None or self._ffo is not None)
                        and _os.environ.get("AIRCOMBAT_OBS_DIRECT", "1") != "0")
        # 판 9 · 융합 관측 둘 · 쌓기 없음 -- `_body` 가 손 커널 사이를 `_rows_a/b/c` 셋으로 (생성 커널 셋)
        self._v9_rows = (self.v9 and self._fo is not None and not self._direct
                         and self.n_stack == 1 and self.foe_obs is not None and self._ffo is not None
                         and self.obs_version not in N.EXTRA_DIMS)
        # 리그가 라이벌 입력을 따로 만들 때 엔진 · 학습자 행동을 읽는다 (`gpu/rival_obs.py`)
        if league is not None and hasattr(league, "attach_vec"):
            league.attach_vec(self)
        if mode == "full":
            self._capture()

    # ------------------------------------------------------------------ 리셋

    @torch.no_grad()
    def reset(self, seed: int | None = None) -> torch.Tensor:
        S = self.eng.reset(seed=seed)
        self.obs.reset()
        self.rw.reset()
        self.rw.prime(S, self.eng.health, self.eng.track)
        self.stack.zero_()
        if self.priv_dim:
            self._foe_hist.zero_()
            if self._own_hist is not None:
                self._own_hist.zero_()
            if self.obs_version in N.EXTRA_DIMS:
                self._v5_wez.zero_()
            self._priv_fill(S)
        self._push(self._v9_obs(self.obs, S, 0) if self.v9 else self.obs(S), None)
        if self.foe_obs is not None:
            self.foe_obs.reset()
            self.foe_stack.zero_()
            Sf = S.flip(1)
            self._push_foe(self._v9_obs(self.foe_obs, Sf, 1) if self.v9 else self.foe_obs(Sf), None)
        if self.term_obs is not None:
            self.term_obs.reset()
        if self._term_buf is not None:
            # 그래프 예열이 리셋 전 빈 상태(고도 0)로 돌면 고도 띠 실격(`combat.alt_band`)으로 전 판이
            # 끝나 부트스트랩 버퍼가 채워진다 -- 읽는 쪽은 끝난 행뿐이지만 남기지 않는다
            self._term_buf.zero_()
        self.ep_ret.zero_(); self.ep_wez.zero_(); self.ep_long.zero_()
        self.ep_first.fill_(-1.0)
        self.ep_min_r.fill_(float("inf"))
        self.ep_min_alt.fill_(float("inf")); self.ep_max_alt.fill_(float("-inf")); self.ep_max_tr.zero_()
        self.ep_alt_s.zero_(); self.ep_alt_n.zero_(); self.ep_hprev.zero_()
        self.ep_steps.zero_()
        if self._exp_acc is not None:
            self._exp_acc.zero_()
        self._last_done.zero_()
        return self.pstack

    # ------------------------------------------------------------ 프레임 스택

    def _roll_into(self, dst: torch.Tensor, src: torch.Tensor,
                   o: torch.Tensor, done) -> None:
        """`dst <- [src[dim:] * (~done), o]`.  **제자리**다 (`dst is src` 가능).

        `my_network.FrameStacker` · `VecFrameStack` 과 같은 규약이다.
        `StackedObservations.update` 는 한 칸 밀고 -> 끝난 판의 행을 통째로 0 으로
        만들고 -> 맨 뒤에 새 관측을 넣는다.  판 첫 스텝이 `[0,0,0,o]` 가 된다.

        `torch.cat` 으로 새 텐서를 만들지 않는 이유가 둘이다.  ① 그래프에 캡처
        하려면 스택 버퍼의 주소가 고정이어야 한다.  ② `o` 는 `gpu/obs.py` 의
        **출력 버퍼**라 다음 호출에 덮이므로 어차피 여기서 복사해야 한다.
        겹치는 구간을 자기 자신에 바로 복사할 수 없어 `self._tmp` 를 거친다.
        """
        self._tmp.copy_(src[:, self.dim:])
        if done is not None:
            self._tmp.mul_((~done).to(self._tmp.dtype).unsqueeze(1))
        dst[:, :-self.dim].copy_(self._tmp)
        dst[:, -self.dim:].copy_(o)

    # ------------------------------------------------------ 가치망 특권 (v2)

    def _priv_setup(self, f) -> None:
        """v2 특권 입력의 고정 버퍼.  v1 이면 아무것도 안 만든다.

        읽는 것은 **엔진이 이미 들고 있는 값**뿐이다 (물리 파일은 안 고친다):

            상대의 직전 5 수 원시 명령   `_foe_del_in` (리그·자가대전 좌석) 또는 그래프
                                         안의 ace 델타.  (기수 도, 속도 kt, 고도 ft)
            상대 오토파일럿 목표          `eng.dyn.tg` (`FullDynamics`, 기체 축 2n) 의
                                         `psi_cmd` · `v_cmd_kt` · `alt_cmd_ft`, 상대 자리.
                                         간이 동역학(`TurnRateDynamics`)은 `psi_cmd` ·
                                         `v_cmd` [m/s] · `alt_cmd` [m] (n, 2).

        채널 = [명령 5 x (기수/30, 속도/20, 고도/1000)] + [tanh(기수 오차/30 도),
        tanh(속도 오차/20 kt), tanh(고도 오차/1000 ft)].  정적 상대는 명령이 0 이고
        목표가 리셋 값에 얼어 있다 -- 그대로 참값이다.
        """
        self._foe_hist = self._hist_tmp = self._tgt = self._own_hist = None
        if not self.priv_dim:
            return
        self._foe_hist = torch.zeros(self.n, 5, 3, **f)
        self._hist_tmp = torch.zeros(self.n, 4, 3, **f)
        self._priv_buf = torch.zeros(self.n, self.priv_dim, **f)
        self._cmd_scale = torch.tensor((30.0, 20.0, 1000.0), **f)
        if self.v9:
            # 판 9 -- 관측이 읽는 엔진 값 (하중배수 · 각속도) 의 view 와, 특권 칸의 명령 눈금 (기수 4 도 · 속도 5 kt)
            dyn = self.eng.dyn
            f32 = dict(device=self.device, dtype=f["dtype"])
            npl = getattr(dyn, "n_pilot", None)
            rb = getattr(dyn, "rb", None)
            self._v5_npl = (npl.view(self.n, 2, 3) if npl is not None and npl.dim() == 2
                            else torch.zeros(self.n, 2, 3, **f32))
            pq = getattr(rb, "pqr", None) if rb is not None else None
            self._v5_pqr = (pq.view(self.n, 2, 3) if pq is not None and pq.dim() == 2
                            else torch.zeros(self.n, 2, 3, **f32))
            self._v9_hist_k = torch.tensor((30.0 / GO9.M9.ACT_HDG_REF_DEG, 20.0 / GO9.M9.ACT_SPD_REF_KT), **f)
            self._v9_truth = torch.tensor(GO9.TRUTH_IDX, device=self.device)
            self._v9_term = torch.zeros(self.n, self.OM.DIM, device=self.device, dtype=torch.float32)
            self._v9_fo = torch.zeros(self.n, self.OM.DIM, device=self.device, dtype=torch.float32)
        if self.see_extra:
            # v4 -- 상대 시점의 뒤 칸 (내 명령 이력 · 내 목표 오차 · 원시 뒤바꿈) 과 원시 눈금
            self._own_hist = torch.zeros(self.n, 5, 3, **f)
            self._fpriv_buf = torch.zeros(self.n, self.priv_dim, **f)
            self._raw_scale = torch.tensor((1e-3, 1e-3, 1e-3, 1.0, 1.0, 1.0, 1e-2, 1e-2, 1e-2), **f)
            dyn = self.eng.dyn
            f32 = dict(device=self.device, dtype=f["dtype"])
            npl = getattr(dyn, "n_pilot", None)
            rb = getattr(dyn, "rb", None)
            # v5 -- 하중배수 (`combat_plant.n_pilot`) · 각속도 (`rb.pqr`) 는 엔진이 제자리로 갱신한다 (view 만 든다)
            self._v5_npl = (npl.view(self.n, 2, 3) if npl is not None and npl.dim() == 2
                            else torch.zeros(self.n, 2, 3, **f32))
            pq = getattr(rb, "pqr", None) if rb is not None else None
            self._v5_pqr = (pq.view(self.n, 2, 3) if pq is not None and pq.dim() == 2
                            else torch.zeros(self.n, 2, 3, **f32))
            #: v6 -- 오토파일럿 양력 예산 표 (`gpu/autopilot.NMaxTable`, 교수님 `envelope.n_max`)
            ap = getattr(dyn, "ap", None)
            self._v6_nmax = getattr(ap, "n_max", None) if ap is not None else None
            if self._v6_nmax is None:
                import autopilot as _AP
                self._v6_nmax = _AP.NMaxTable(self.device, f["dtype"])
            #: 사거리 안 (스텝 판정 커널의 `in_wez`, 끝난 판 행은 0 -- 새 판은 10 km 밖에서 시작한다)
            self._v5_wez = torch.zeros(self.n, 2, **f32)
            fuel = getattr(self.eng.dyn, "fuel", None)
            empty = getattr(getattr(self.eng.dyn, "mass", None), "EMPTY_LBS", None)
            # 연료 [lb] (n, 2) view -- 엔진이 제자리로 갱신한다.  없는 동역학이면 상수 3,000 lb
            self._fuel = (fuel.view(self.n, 2) if fuel is not None and fuel.dim() == 1
                          else torch.full((self.n, 2), 3000.0, **f))
            self._empty_lbs = float(empty) if empty is not None else 17630.0
        if not hasattr(self, "_v5_pqr"):
            # 판 2 · 3 학습자 (e2 등) -- 외부 상대 관측 (`share_rival`) 과 판 6 · 8 라이벌 뒤 칸 커널이 엔진의 각속도 · 하중배수 view 를
            # 이 이름으로 읽는다.  위 판 5 ~ 9 와 같은 view (엔진이 제자리로 갱신, 학습자 관측은 안 읽는다).  12-03 출발별 하이브리드
            # 비교에서 e2 검증이 `AttributeError: _v5_pqr` 로 멈췄다
            dyn0 = self.eng.dyn
            f32 = dict(device=self.device, dtype=f["dtype"])
            npl = getattr(dyn0, "n_pilot", None)
            rb = getattr(dyn0, "rb", None)
            self._v5_npl = (npl.view(self.n, 2, 3) if npl is not None and npl.dim() == 2
                            else torch.zeros(self.n, 2, 3, **f32))
            pq = getattr(rb, "pqr", None) if rb is not None else None
            self._v5_pqr = (pq.view(self.n, 2, 3) if pq is not None and pq.dim() == 2
                            else torch.zeros(self.n, 2, 3, **f32))
        dyn = self.eng.dyn
        tg = getattr(dyn, "tg", None)
        if tg is not None and hasattr(tg, "alt_cmd_ft"):
            v = lambda t: t.view(self.n, 2)[:, 1]                # noqa: E731
            # 목록 (튜플 아님) -- `gpu/kgen` 이 상태 자리로 들어 올린다
            self._tgt = [v(tg.psi_cmd), v(tg.v_cmd_kt), v(tg.alt_cmd_ft), 1.0, 1.0]
            w = lambda t: t.view(self.n, 2)[:, 0]                # noqa: E731
            self._tgt_own = (w(tg.psi_cmd), w(tg.v_cmd_kt), w(tg.alt_cmd_ft), 1.0, 1.0)
        elif hasattr(dyn, "psi_cmd") and hasattr(dyn, "alt_cmd"):
            self._tgt = [dyn.psi_cmd[:, 1], dyn.v_cmd[:, 1], dyn.alt_cmd[:, 1],
                         1.0 / 0.514444, 1.0 / 0.3048]
            self._tgt_own = (dyn.psi_cmd[:, 0], dyn.v_cmd[:, 0], dyn.alt_cmd[:, 0],
                             1.0 / 0.514444, 1.0 / 0.3048)
        else:
            raise ValueError(f"{type(dyn).__name__} 에 오토파일럿 목표가 없다 -- "
                             "v2 특권 입력을 못 만든다")

    def _target_err(self, S: torch.Tensor, side: int = 1) -> torch.Tensor:
        """오토파일럿 목표 - 현재 상태 (기수 도, 속도 kt, 고도 ft) -> tanh.  `side` 1 = 상대, 0 = 나."""
        psi_c, v_c, a_c, kv, ka = self._tgt if side == 1 else self._tgt_own
        o = S[:, side]
        e_psi = torch.remainder(psi_c - o[:, 5] + math.pi, 2.0 * math.pi) - math.pi
        v_kt = torch.sqrt(o[:, 6] ** 2 + o[:, 7] ** 2 + o[:, 8] ** 2) / 0.514444
        e = torch.stack((e_psi * (180.0 / math.pi), v_c * kv - v_kt,
                         a_c * ka - o[:, 2] / 0.3048), -1)
        return torch.tanh(e / self._cmd_scale)

    def _priv_fill(self, S: torch.Tensor) -> None:
        """지금 특권 입력을 `_priv_buf` 에.  이력은 이미 밀려 있어야 한다."""
        if self.v9:
            # 판 9 (`my_observation_v9.PRIV_NAMES`): 상대 직전 5 수 (기수 / 4 도, 속도 / 5 kt 를 +-1 로) 10 칸 +
            # 상대 오토파일럿의 뱅크 목표 비율 · 기수 오차 / 30 · 속도 오차 / 20 · tanh(고도 오차 / 1000 ft)
            self._priv_buf[:, :10].copy_(self._v9_hist10())
            self._priv_buf[:, 10:14].copy_(self._v9_target(S))
            return
        self._priv_buf[:, :15].copy_(self._foe_hist.reshape(self.n, 15))
        self._priv_buf[:, 15:18].copy_(self._target_err(S))
        if self.obs_version in N.EXTRA_DIMS:
            self._fill_v5(self._priv_buf, S, 0)
            fb = self._fpriv_buf
            fb[:, :15].copy_(self._own_hist.reshape(self.n, 15))
            fb[:, 15:18].copy_(self._target_err(S, side=0))
            self._fill_v5(fb, S, 1)
            if self.obs_version in (6, 7, 8):
                self._fill_env(self._priv_buf, S, 0)
                self._fill_env(fb, S, 1)
            if self.obs_version == 7:
                self._fill_dyn(self._priv_buf, S, 0)
                self._fill_dyn(fb, S, 1)
        elif self.see_extra:
            # v4 원시 22 = [나 9 | 상대 9 | 연료 나, 상대 | 무게 나, 상대].  상대 시점은 나 · 상대를 뒤바꾼다
            raw = S[:, :, :9] * self._raw_scale                       # (n, 2, 9)
            fuel = self._fuel
            self._priv_buf[:, 18:27].copy_(raw[:, 0])
            self._priv_buf[:, 27:36].copy_(raw[:, 1])
            self._priv_buf[:, 36:38].copy_(fuel * 1e-3)
            self._priv_buf[:, 38:40].copy_((fuel + self._empty_lbs) * 1e-4)
            fb = self._fpriv_buf
            fb[:, :15].copy_(self._own_hist.reshape(self.n, 15))
            fb[:, 15:18].copy_(self._target_err(S, side=0))
            fb[:, 18:27].copy_(raw[:, 1])
            fb[:, 27:36].copy_(raw[:, 0])
            fb[:, 36:38].copy_(fuel.flip(1) * 1e-3)
            fb[:, 38:40].copy_((fuel.flip(1) + self._empty_lbs) * 1e-4)

    # ------------------------------------------------------------------ 판 9

    def _v9_hist10(self) -> torch.Tensor:
        """상대 직전 5 수 명령 (n, 10) -- 내 명령 칸과 같은 눈금 (기수 / 4 도 · 속도 / 5 kt, +-1 로 자름)."""
        return (self._foe_hist[:, :, :2] * self._v9_hist_k).clamp(-1.0, 1.0).reshape(self.n, 10)

    def _v9_target(self, S: torch.Tensor) -> torch.Tensor:
        """상대 오토파일럿 목표 (n, 4): 뱅크 목표 비율, 기수 오차 / 30 도, 속도 오차 / 20 kt, tanh(고도 오차 / 1000 ft)."""
        psi_c, v_c, a_c, kv, ka = self._tgt
        o = S[:, 1]
        e_psi = (torch.remainder(psi_c - o[:, 5] + math.pi, 2.0 * math.pi) - math.pi) * (180.0 / math.pi)
        v_kt = torch.sqrt(o[:, 6] ** 2 + o[:, 7] ** 2 + o[:, 8] ** 2) / 0.514444
        h_ft = o[:, 2] / 0.3048
        mb = self.obs._mb_deg(v_kt.to(self.obs.dtype), h_ft.to(self.obs.dtype)).to(e_psi.dtype)
        return torch.stack(((GO9.M9.K_PSI * e_psi / mb).clamp(-1.0, 1.0), (e_psi / 30.0).clamp(-1.0, 1.0),
                            ((v_c * kv - v_kt) / 20.0).clamp(-1.0, 1.0),
                            torch.tanh((a_c * ka - h_ft) / 1000.0)), -1)

    def _v9_compose(self, bs, S: torch.Tensor, x: torch.Tensor, side: int, cmd=None, out=None) -> torch.Tensor:
        """판 8 의 389 칸 `x` -> 판 9 의 94 칸.  `S` 는 그 좌석 시점, `side` 0 = 학습자 · 1 = 상대 좌석.
        각속도 · 하중배수 · 체력 · 조준 시간 · 시계는 엔진 값이다 (`_fill_v5` 가 읽는 것과 같은 텐서)."""
        npl = self._v5_npl
        nv = torch.stack((npl[..., 0], npl[..., 1], -npl[..., 2]), -1)
        pqr, hp, tr = self._v5_pqr, self.eng.health, self.eng.track
        if side:
            nv, pqr, hp, tr = nv.flip(1), pqr.flip(1), hp.flip(1), tr.flip(1)
        return bs.compose(S, x, pqr, nv, hp, tr, self.eng.t_max - self.eng.t, cmd=cmd, out=out)

    def _v9_obs(self, bs, S: torch.Tensor, side: int) -> torch.Tensor:
        """융합 커널 없이 한 좌석의 판 9 관측 (리셋 직후 · eager 경로)."""
        bs.snap()
        x = bs(S)
        bs.post(S)
        return self._v9_compose(bs, S, x, side, out=self._v9_fo if side else None)

    def _v9_term_obs(self, S_final: torch.Tensor, x_term: torch.Tensor) -> torch.Tensor:
        """끝난 판의 부트스트랩 관측 (n, 94) -- `obs.snap()` 뒤 · `obs.post()` 전에 부른다.
        엔진 값에서 나오는 칸은 엔진이 이미 새 판 값으로 덮었으므로 직전 관측의 값을 쓴다 (한 스텝 묵은 값)."""
        t = self._v9_compose(self.obs, S_final, x_term, 0, cmd=self.obs.cmd_candidate(S_final), out=self._v9_term)
        t.index_copy_(1, self._v9_truth, self.stack.index_select(1, self._v9_truth).to(t.dtype))
        return t

    def _fill_v5(self, buf: torch.Tensor, S: torch.Tensor, side: int) -> None:
        """v5 39 채널 가공 25 칸 -> `buf[:, 18:43]` (`my_network` v5 머리말, `my_selfplay.ExtraV5` 와 같은 식).
        `side` 0 = 학습자 시점, 1 = 상대 시점 (나 · 상대를 뒤바꾼다)."""
        o, f = side, 1 - side
        n = self.n
        npl = self._v5_npl                                   # (n, 2, 3) n_pilot, nz 는 부호 반대
        nv = torch.stack((npl[..., 0], npl[..., 1], -npl[..., 2]), -1)
        pqr = self._v5_pqr                                   # (n, 2, 3)
        buf[:, 18:21].copy_(torch.tanh(pqr[:, o]))
        buf[:, 21:24].copy_(torch.tanh(nv[:, o] / 3.0))
        buf[:, 24:27].copy_(torch.tanh(pqr[:, f]))
        buf[:, 27:30].copy_(torch.tanh(nv[:, f] / 3.0))
        h = self.eng.health
        buf[:, 30].copy_(h[:, o])
        buf[:, 31].copy_(h[:, f])
        buf[:, 32].copy_(h[:, o] - h[:, f])
        tr = self.eng.track
        buf[:, 33].copy_(torch.tanh(tr[:, o]))
        buf[:, 34].copy_(torch.tanh(tr[:, f]))
        iw = self._v5_wez
        buf[:, 35].copy_(iw[:, o])
        buf[:, 36].copy_(iw[:, f])
        x, y = S[:, :, 0], S[:, :, 1]
        bd = (N.ARENA_R_M - torch.sqrt(x * x + y * y)) / N.ARENA_R_M
        buf[:, 37].copy_(bd[:, o])
        buf[:, 38].copy_(bd[:, f])
        ang = torch.atan2(-x[:, o], -y[:, o]) - S[:, o, 5]
        buf[:, 39].copy_(torch.sin(ang))
        buf[:, 40].copy_(torch.cos(ang))
        t = self.eng.t
        buf[:, 41].copy_((self.eng.t_max - t) / N.T_REF_S)
        buf[:, 42].copy_(N.mass_ratio(t))

    def _fill_env(self, buf: torch.Tensor, S: torch.Tensor, side: int) -> None:
        """v6 오토파일럿 양력 예산 6 칸 -> `buf[:, 43:49]` (`my_selfplay.ExtraV5` 와 같은 식).
        교수님 오토파일럿의 `n_max(속도, 고도)` 표 (`gpu/autopilot.NMaxTable`) 로 최대 G, G 여유, 최대 선회율."""
        o, f = side, 1 - side
        v = torch.sqrt((S[:, :, 6:9] ** 2).sum(-1)).clamp_min(1.0)        # m/s
        h_ft = S[:, :, 2] / 0.3048
        nm = self._v6_nmax((v / 0.514444).reshape(-1), h_ft.reshape(-1)).reshape(self.n, 2)
        nz = -self._v5_npl[..., 2]
        om = 9.80665 * torch.sqrt((nm * nm - 1.0).clamp_min(0.0)) / v       # rad/s
        buf[:, 43].copy_(nm[:, o] / 9.0)
        buf[:, 44].copy_(nm[:, f] / 9.0)
        buf[:, 45].copy_(torch.tanh(nm[:, o] - 0.35 - nz[:, o]))
        buf[:, 46].copy_(torch.tanh(nm[:, f] - 0.35 - nz[:, f]))
        buf[:, 47].copy_(om[:, o] * 5.0)
        buf[:, 48].copy_(om[:, f] * 5.0)

    def _fill_dyn(self, buf: torch.Tensor, S: torch.Tensor, side: int) -> None:
        """v7 참값 가공 8 칸 -> `buf[:, 49:57]` (`my_selfplay.ExtraV5` 와 같은 식).  관측 39 채널의 각속도 · 하중배수 참값으로
        선회율 (q sin phi + r cos phi)/cos theta, Ps = v (f . v_hat), 가속도 g (f . v_hat - sin gamma), 수평 곡률."""
        g = 9.80665
        phi, th, psi = S[:, :, 3], S[:, :, 4], S[:, :, 5]
        vx, vy, vz = S[:, :, 6], S[:, :, 7], S[:, :, 8]                   # 동, 북, 위
        v = torch.sqrt(vx * vx + vy * vy + vz * vz).clamp_min(1.0)
        vh = torch.sqrt(vx * vx + vy * vy).clamp_min(1.0)
        q, r = self._v5_pqr[..., 1], self._v5_pqr[..., 2]
        npl = self._v5_npl
        f = torch.stack((npl[..., 0], npl[..., 1], npl[..., 2]), -1)       # 비력 / g, 몸체 (x 앞, y 오른, z 아래)
        # NED 속도 -> 몸체 (3-2-1 오일러).  v_ned = (북, 동, 아래)
        vn, ve, vd = vy, vx, -vz
        cph, sph, cth, sth, cps, sps = (torch.cos(phi), torch.sin(phi), torch.cos(th), torch.sin(th),
                                        torch.cos(psi), torch.sin(psi))
        u = cth * cps * vn + cth * sps * ve - sth * vd
        w_ = (sph * sth * cps - cph * sps) * vn + (sph * sth * sps + cph * cps) * ve + sph * cth * vd
        w2 = (cph * sth * cps + sph * sps) * vn + (cph * sth * sps - sph * cps) * ve + cph * cth * vd
        fv = (f[..., 0] * u + f[..., 1] * w_ + f[..., 2] * w2) / v          # 비력 . 속도 방향 [g]
        psidot = (q * sph + r * cph) / cth.abs().clamp_min(0.05) * torch.sign(cth + 1e-9)
        ps = v * fv
        dvdt = g * (fv - vz / v)
        curv = psidot / vh
        o, fo = side, 1 - side
        for k, (a, sc, th_) in enumerate(((psidot, 5.0, False), (ps, 0.01, True), (dvdt, 0.1, True),
                                          (curv, 1500.0, True))):
            x = a * sc
            if th_:
                x = torch.tanh(x)
            buf[:, 49 + 2 * k].copy_(x[:, o])
            buf[:, 50 + 2 * k].copy_(x[:, fo])

    def _push_hist(self, foe_delta: torch.Tensor, own_delta: torch.Tensor | None = None) -> None:
        """상대가 이번 스텝에 낸 원시 델타 `(B,3)` 를 이력 맨 앞에 넣는다 (제자리).
        v4 는 내 델타도 (상대 시점의 "상대 명령 이력")."""
        self._hist_tmp.copy_(self._foe_hist[:, :-1])
        self._foe_hist[:, 1:].copy_(self._hist_tmp)
        self._foe_hist[:, 0].copy_(foe_delta / self._cmd_scale)
        if self._own_hist is not None and own_delta is not None:
            self._hist_tmp.copy_(self._own_hist[:, :-1])
            self._own_hist[:, 1:].copy_(self._hist_tmp)
            self._own_hist[:, 0].copy_(own_delta / self._cmd_scale)

    def _push(self, o: torch.Tensor, done) -> None:
        self._push1(o, done)
        self._pstack_push(done)

    def _push1(self, o: torch.Tensor, done) -> None:
        #: 방금 들어간 **한 프레임**(49 차원).  롤아웃 버퍼가 쌓인 196 차원 대신
        #: 이것만 저장하고 미니배치에서 다시 쌓는다 (연속 스텝의 스택은 3/4 이
        #: 같은 값이라 그대로 저장하면 VRAM 을 네 배 쓴다).
        #:
        #: **`gpu/obs.py` 의 출력 버퍼 그 자체다** -- 다음 `obs()` 호출에 값이
        #: 덮인다.  들고 있지 말고 그 스텝 안에서 복사해 가라
        #: (`_GpuBuffer.add_frame` 이 그렇게 한다).
        if self.n_stack == 1 and o is _DIRECT:
            # 앞 325 열은 융합 관측 커널이 이미 반올림해 썼다 (`_body`, `_direct`).
            if self.priv_dim:
                self.stack[:, self.dim:].copy_(self._priv_buf.to(torch.float16))
            self.frame = self.stack
            return
        if self.n_stack == 1:
            # v2 -- 쌓지 않는다.  스택 한 줄이 곧 한 프레임이고, 특권 칸이 뒤에 붙는다.
            # 롤아웃 버퍼는 이 한 줄(343)을 통째로 저장한다 (`frame` = `stack`).
            self.stack[:, :self.dim].copy_(o)
            if self.priv_dim:
                self.stack[:, self.dim:].copy_(self._priv_buf)
            # 롤아웃 버퍼가 fp16 으로 든다 (`train_gpu._GpuBuffer.frame_dtype`).  정책이
            # 지금 보는 값과 갱신 때 버퍼에서 다시 읽는 값이 **같아야** ratio 가 1 이다.
            self.stack.copy_(self.stack.to(torch.float16))
            self.frame = self.stack
            return
        self.frame = o
        self._roll_into(self.stack, self.stack, o, done)

    def _ring(self, Q, cur, done):
        """고리 Q (n, K*d) 를 한 프레임 민다: [Q 뒤 K-1 프레임 (새 판이면 0) | cur]."""
        d = self.base_dim
        keep = Q[:, d:] if done is None else Q[:, d:] * (~done).to(Q.dtype)[:, None]
        if done is None:
            keep = torch.zeros_like(keep)
        Q.copy_(torch.cat((keep, cur.to(Q.dtype)), 1))

    def _pick(self, Q, out, off: int = 0) -> None:
        """고리에서 간격마다 프레임을 골라 out 의 앞 (겹 x d) 칸에 (오래된 것이 앞).  off = 고리 끝에서 뒤로 민 칸 수."""
        d, g, k = self.base_dim, self.obs_gap, self.obs_stack
        K = self._K
        for j in range(k):
            r = K - 1 - off - (k - 1 - j) * g
            if r >= K:
                continue                    # 부트스트랩 겹의 맨 끝 (끝난 판 관측) -- 부르는 쪽이 채운다
            out[:, j * d:(j + 1) * d].copy_(Q[:, r * d:(r + 1) * d] if r >= 0 else torch.zeros_like(out[:, :d]))

    def _pstack_push(self, done) -> None:
        """판 10 -- 안쪽 스택 한 줄의 관측을 고리에 넣고 정책 입력 겹 `pstack` = [간격마다 고른 프레임 | 특권] 을 만든다.
        부트스트랩 겹은 **밀기 전** 고리 (끝난 판의 지난 프레임) 에서 고르고 맨 끝 칸만 끝난 판 관측이다."""
        if self.obs_stack == 1:
            return
        d = self.base_dim
        W = d * self.obs_stack
        P = self.pstack
        if self.pterm is not None:
            # 끝난 판 관측 o_T 의 겹 = [o_{T-3g} .. o_{T-g} | o_T]: o_{T-g} 는 밀기 전 고리 끝에서 g-1 칸 앞
            self._pick(self._hroll, self.pterm, off=-1)
            self.pterm[:, W - d:].copy_(self._term_buf)
        self._ring(self._hroll, self.stack[:, :d], done)
        self._pick(self._hroll, P)
        P[:, W:].copy_(self.stack[:, d:])
        self.frame = P

    def _pfoe_push(self, done) -> None:
        """판 10 -- 상대 좌석 관측 (앞 `base_dim` 칸) 을 셀프플레이 좌석 정책 입력 겹 `foe_pstack` 에 (특권 자리 0)."""
        if self.obs_stack == 1 or self.foe_pstack is None:
            return
        d = self.base_dim
        self._ring(self._froll, self.foe_stack[:, :d], done)
        self._pick(self._froll, self.foe_pstack)

    def _push_foe(self, o: torch.Tensor, done) -> None:
        self._push_foe1(o, done)
        self._pfoe_push(done)

    def _push_foe1(self, o: torch.Tensor, done) -> None:
        if self.n_stack == 1:
            self.foe_stack[:, :self.base_dim].copy_(o.to(torch.float16))   # 학습자와 같은 반올림
            self._foe_tail()
            return
        self._roll_into(self.foe_stack, self.foe_stack, o, done)

    def _foe_tail(self) -> None:
        """v4 -- 상대 좌석 스택의 뒤 칸 (상대 시점, 학습자와 같은 fp16 반올림)."""
        if self.see_extra and self.foe_stack is not None:
            # v5 는 정책이 가리는 특권 18 을 빼고 가공 25 칸만 (얼린 상대 입력 = [343 | 25])
            src = self._fpriv_buf[:, 18:] if self.obs_version in N.EXTRA_DIMS else self._fpriv_buf
            self.foe_stack[:, self.base_dim:].copy_(src.to(torch.float16))

    # ------------------------------------------------------------- 상대 행동

    def set_opponents(self, policies: list) -> None:
        """셀프플레이 슬롯에 얼린 정책을 꽂는다.  길이는 `n_slots` 이하."""
        self.foe_pols = list(policies)

    @torch.no_grad()
    def _foe_actions(self) -> torch.Tensor:
        """리그가 없을 때의 상대 행동.  슬롯마다 forward 를 한 번씩 돈다.

        슬롯이 4 개라 이대로 두지만, **슬롯이 많아지면 이 루프가 병목이다** --
        커널 실행 대기가 계산보다 크므로 forward 를 차례로 도는 비용이 슬롯 수에
        비례한다 (리그 담당 실측: 좌석 48 개를 차례로 19.2 ms, 같은 층을 `bmm`
        으로 묶으면 0.73 ms, 26 배).  좌석을 늘릴 때는 `league.StackedActor` 를
        쓴다 -- 그래서 이 루프를 키우지 않고 `league` 경로를 따로 뒀다.
        """
        if self.opponent == "static" or not self.foe_pols:
            return self._static
        a = torch.empty(self.n, device=self.device, dtype=torch.int64)
        k = len(self.foe_pols)
        for i in range(self.n_slots):
            lo, hi = self._bounds[i], self._bounds[i + 1]
            if hi <= lo:
                continue
            pol = self.foe_pols[i % k]
            x = self.foe_stack[lo:hi]
            if self.obs_version in N.EXTRA_DIMS:
                # v5 · v6 정책 입력은 [관측 | 특권 18 | 가공] -- 가린 특권 자리에 0 을 끼운다
                b0 = self.base_dim
                x = torch.cat((x[:, :b0], x.new_zeros(x.shape[0], N.PRIV_DIM), x[:, b0:]), 1)
            elif self._odim > self.foe_dim:
                # 얼린 v2 정책은 폭이 특권까지 343 이다.  정책망은 그 칸을 안 보므로 0.
                x = torch.nn.functional.pad(x, (0, self._odim - self.foe_dim))
            a[lo:hi] = pol(x, deterministic=False)[0].reshape(-1)
        return a

    def _decode(self, idx: torch.Tensor):
        """`combat.decode_action` 과 같은 값, 다만 **그래프 안에서 돌 수 있다**.

        원본은 부를 때마다 파이썬 튜플로 CPU 텐서를 만들어 디바이스로 올린다.
        그 호스트->디바이스 복사가 캡처를 거부시킨다 (`Cannot copy between CPU
        and CUDA tensors during CUDA graph capture`).  격자를 생성자에서 한 번
        올려 두고 그것만 인덱싱하면 같은 값이고 복사가 없다.
        `--selftest` 의 대조가 이 둘이 같은 값을 내는 것에 기대고 있다.
        """
        i_h = torch.div(idx, C.N_SPEED, rounding_mode="floor")
        return self._hgrid[i_h], self._vgrid[idx % C.N_SPEED]

    def _own_deltas(self):
        """연속 행동 (n, 2) -> (기수 [deg], 속도 [kt]) -- clip(a, -1, 1) x `my_network.CONT_SCALE`."""
        a = self._act_in.clamp(-1.0, 1.0).to(self.dtype)
        return a[:, 0] * N.CONT_SCALE[0], a[:, 1] * N.CONT_SCALE[1]

    def _deltas_to_index(self, d: torch.Tensor) -> torch.Tensor:
        """상대의 원시 델타 `(B,3)` -> Discrete(9) 인덱스.

        상대 관측의 18 · 19 채널(`cmd_heading_err`, `cmd_speed_err`)은
        `BatchState.note_action` 이 따라가는 오토파일럿 목표에서 나온다.  그
        함수는 **인덱스만** 받으므로, 리그가 델타로 주는 상대 행동을 되돌려야
        한다.  안 부르면 상대의 두 채널이 판 시작값에 멈춘다.

        되돌리기는 **정확하다**.  정책 좌석은 애초에 `decode_action` 으로 푼
        격자값이고, ace 좌석도 `combat.ace_deltas` 가 `_snap` 으로 (-30,0,+30) ·
        (-20,0,+20) 에 맞춰 내기 때문이다.  격자 밖 값이 들어오면 가장 가까운
        칸으로 간다 (조용히 틀리는 것보다 낫다).
        """
        ih = (d[:, 0:1] - self._hgrid).abs().argmin(dim=1)
        iv = (d[:, 1:2] - self._vgrid).abs().argmin(dim=1)
        return ih * C.N_SPEED + iv

    def _refresh_ace(self) -> None:
        """좌석 계획이 바뀌었으면 ace 마스크 `(B,)` 를 다시 싣는다 (제자리 `copy_`)."""
        lg = self.league
        key = (id(lg.plan), tuple(getattr(lg, "_ace_seats", ()) or ()))
        if key != self._ace_key:
            self._ace_m.copy_(lg.ace_mask(self.device)[:, 1])
            self._ace_key = key

    def respan_exp(self, spans: list[tuple[str, int, int]]) -> None:
        """착취자 환경 구간이 옮겨 갔을 때 (좌석 몰아주기, `train_gpu._replan`) -- 그래프 밖, 롤아웃 사이에서 부른다.

        🔴 **제자리로만 고친다** -- 스텝 그래프가 주소를 박아 둔 텐서 (보상 가중치 `BlendedReward.w`, 착취자 집계
        칸 `_exp_bucket`, 궤적 · 판 기록 환경 번호 `_rp_all` · `_log_all` · `_envno`) 는 `copy_` 로만 바꾼다.
        착취자 이름 · 순서는 그대로다 (집계 칸 번호가 그것이다).  착취자 궤적 환경은 새 구간의 첫 환경으로 옮긴다.
        Main 쪽 기록 표본 (`_log_idx` · `_rp_idx`) 은 그대로 -- 기본 좌석표의 Main 좌석에서 뽑았고 Main 구간은
        좌석을 받기만 하므로 늘 Main 안이다.
        """
        spans = [(nm, int(lo), int(hi)) for nm, lo, hi in spans]
        if [nm for nm, _, _ in spans] != self._exp_stat_names:
            raise ValueError(f"착취자 이름이 바뀌었다 {self._exp_stat_names} -> {[nm for nm, _, _ in spans]}")
        self._exp_spans = spans
        if hasattr(self.rw, "respan"):
            self.rw.respan(spans)
        if self._exp_bucket is not None:
            E = len(spans)
            bkt = torch.full((self.n,), E, device=self.device, dtype=torch.int64)
            for j, (_nm, lo, hi) in enumerate(spans):
                bkt[lo:min(hi, self.n)] = j
            self._exp_bucket.copy_(bkt)
        if self._xrp_idx is not None:
            # 빈 구간 (0 석으로 쉬는 착취자) 은 궤적 환경이 없다 -- 목록에는 음수 표지 `-(j+1)` (`_Episodes` 가 그 줄을
            # 버린다), 텐서에는 아무 환경 (0, Main) 이나 넣어 색인만 맞춘다
            sel = [(nm, lo if hi > lo else -(j + 1)) for j, (nm, lo, hi) in enumerate(spans)]
            new = torch.tensor([max(e, 0) for _nm, e in sel], device=self.device, dtype=torch.int64)
            self._xrp_idx.copy_(new)
            self._rp_all[self._n_rp_main:].copy_(new)
            self._log_all[self._n_log_main:].copy_(new)
            self._envno[self._n_log_main:].copy_(new.to(self._envno.dtype))
            self.exp_replay_env = sel

    def mark_tainted(self, mask=None) -> None:
        """좌석 배치를 갈아 끼운 직후에 부른다.  지금 도는 판을 전부 오염 표시.

        그 판들은 도중에 상대가 바뀌었으므로 전적(Elo)에 넣으면 안 된다.
        버리지는 않는다 -- 보상과 관측은 그대로 유효해서 학습 데이터로는 멀쩡하다.

        `mask` `(B,)` bool 을 주면 **그 환경만** 표시한다 -- 상대가 그대로인 좌석의 판은 살린다
        (`league.League.taint_mask`, 2026-09-29).  없으면 전부.
        """
        if mask is None:
            self._taint.fill_(True)
        else:
            self._taint.logical_or_(mask.to(device=self._taint.device, dtype=torch.bool))

    # -------------------------------------------------------------- 한 스텝

    #: `_pre_engine` 이 상태로 읽고 쓰는 속성 (`gpu/kgen` 의 `only`)
    PRE_STATE = ("_ace_m", "_foe_del_in", "_foe_act_in", "_act_in", "_hgrid", "_vgrid", "_zeros_n", "eng.S", "_ovr", "_ovr_m")

    def _pre_engine(self):
        """엔진 앞의 행마다 부분: ace 좌석 덮기 (융합 커널 없는 판 -- 행동 격자 q27), 내 행동 -> (기수, 속도) 델타,
        엔진 입력 `(n, 2, 3)` = [내 것, 상대 것].  돌려주는 것 = (내 기수 델타, 내 속도 델타, 엔진 입력)."""
        dt = self.dtype
        if self._ace_graph and not self._fused_ace:
            fd = torch.where(self._ace_m[:, None],
                             C.ace_deltas(self.eng.S)[:, 1].to(dt), self._foe_del_in)
            self._foe_del_in.copy_(fd)
            self._foe_act_in.copy_(self._deltas_to_index(fd))
        dpsi, dv = self._own_deltas() if self.cont else self._decode(self._act_in)
        if self._ovr_on:
            # 출력층이 다른 착취자 구간 -- 자기 격자로 푼 델타 (`train_gpu._own_head_write`)
            dpsi = torch.where(self._ovr_m, self._ovr[:, 0].to(dpsi.dtype), dpsi)
            dv = torch.where(self._ovr_m, self._ovr[:, 1].to(dv.dtype), dv)
        own = torch.stack((dpsi.to(dt), dv.to(dt), self._zeros_n), -1)
        foe = (C.ace_deltas(self.eng.S)[:, 1].to(dt) if self._ace_in_graph
               else self._foe_del_in)
        return dpsi, dv, torch.stack((own, foe), dim=1)

    def _body(self) -> dict:
        """한 스텝의 **전부**.  입력은 고정 버퍼에서만 읽는다.

        eager 로도 돌고 CUDA 그래프로 캡처해도 돈다 -- 두 경로가 **같은 코드**여야
        그래프에서만 틀리는 일이 안 생긴다.  그래서 여기에는 파이썬 분기(`if`)가
        생성 시점에 정해지는 것(`_ace_in_graph`, `foe_obs is None`)만 있고,
        텐서 값에 따라 갈라지는 것은 하나도 없다.

        읽는 고정 버퍼:  `_act_in` (내 행동) · `_foe_act_in` (상대 행동 인덱스,
        관측 갱신용) · `_foe_del_in` (상대 원시 델타, 엔진 입력용)
        """
        dt = self.dtype
        if self._ace_graph and self._fused_ace:
            # ace 판만 좌석 1 의 ace 델타를 내고 전 판의 행동 인덱스를 되찾는다 -- 커널 하나
            # (`gpu/fused_combat.ace_foe`, 아래 torch 판과 비트 동일)
            import fused_combat as _FCB
            _FCB.ace_foe(self.eng.S, self._ace_m, self._foe_del_in, self._foe_act_in,
                         self._hgrid, self._vgrid)
        # ace 덮기 (커널 없는 판) · 내 행동 풀기 · 엔진 입력 쌓기 -- 행마다 (`_pre_engine`, `gpu/kgen` 생성 커널 하나)
        own_dh, own_dv, acts = self._pre_engine()
        if self.cont or self.quant:
            # 연속 · 잘게 자른 격자 -- 내 명령 · 상대 명령 (원시 델타) 을 그대로 기록한다 (융합 관측은 `obs_note_d` 커널)
            if self._fo is not None:
                self._fo.note_deltas(own_dh, own_dv)
                if self._ffo is not None:
                    self._ffo.note_deltas(self._foe_del_in[:, 0], self._foe_del_in[:, 1])
            else:
                self.obs.note_deltas(own_dh, own_dv)
            if self.foe_obs is not None and self._ffo is None:
                self.foe_obs.note_deltas(self._foe_del_in[:, 0], self._foe_del_in[:, 1])
        elif self._fo is not None:
            self._fo.note_action(self._act_in)
            if self._ffo is not None:
                if FOE_NOTE_DELTAS:
                    self._ffo.note_deltas(self._foe_del_in[:, 0], self._foe_del_in[:, 1])
                else:
                    self._ffo.note_action(self._foe_act_in)
        else:
            self.obs.note_action(self._act_in)
            if self.foe_obs is not None:
                if FOE_NOTE_DELTAS:
                    self.foe_obs.note_deltas(self._foe_del_in[:, 0], self._foe_del_in[:, 1])
                else:
                    self.foe_obs.note_action(self._foe_act_in)

        # 보상이 읽는 조준시간은 이 스텝 갱신 **전** 값이다
        self._track_before.copy_(self.eng.track)
        S, info = self.eng.step(None, acts)

        done, outcome = info["done"], info["outcome"]
        S_final, health = info["S_final"], info["health"]
        if self._v9_rows:
            # 판 9 · 융합 관측 둘 -- 손 커널 (융합 관측 둘) 사이의 행마다 부분을 함수 셋으로 묶었다
            # (`gpu/kgen` 이 셋을 커널 하나씩으로 -- 아래 일반 경로와 같은 연산 · 같은 순서)
            rew = self._rows_a(S_final, health, outcome, info["eng"], acts)
            if self.bootstrap:
                o_new, o_term = self._fo(S, done=done, S_term=S_final)
            else:
                o_new, o_term = self._fo(S, done=done), None
            Sf = self._rows_b(S, S_final, done, o_new, o_term)
            xf = self._ffo(Sf, done=done)
            self._rows_c(Sf, xf, done)
            return dict(info=info, rew=rew, done=done, outcome=outcome)
        # 포텐셜의 기하는 엔진이 방금 같은 상태로 낸 `look_batch` 를 쓴다 (다시 재면 커널 45 개)
        self._rw_cmd(acts)
        rew, _terms = self.rw.step(S_final, health, self._track_before, outcome, eng=info["eng"])
        if self.priv_dim:
            self._push_hist(acts[:, 1], acts[:, 0])
        if self.obs_version in N.EXTRA_DIMS:
            w = info["eng"]["in_wez"].to(self._v5_wez.dtype).reshape(self.n, 2)
            self._v5_wez.copy_(w * (~done).to(w.dtype)[:, None])

        # --- 융합 관측: 부트스트랩 관측 -> reset(done) -> 관측 을 한 커널로 ----
        o_new = None
        if self.v9:
            self.obs.snap()                    # 판 8 갱신 전 값 (상대 명령 추정이 읽는다)
        if self._direct:
            # 커널이 스택·부트스트랩 버퍼의 앞 325 열에 **fp16 반올림까지 해서** 바로 쓴다
            # (`_direct` 주석).  특권 열은 아래 `_push`/부트스트랩 조립이 채운다.
            self._fo(S, done=done, S_term=S_final if self.bootstrap else None,
                     out=self.stack, term=self._term_buf if self.bootstrap else None,
                     round16=True, term_done_only=True)
            o_new = _DIRECT
        elif self._fo is not None:
            if self.bootstrap:
                o_new, o_term = self._fo(S, done=done, S_term=S_final)
            else:
                o_new = self._fo(S, done=done)
            if self.v9:
                # 판 9 -- 커널이 낸 389 칸을 94 칸으로.  부트스트랩 관측은 갱신 전 이력으로 먼저 모은다
                if self.bootstrap:
                    o_term = self._v9_term_obs(S_final, o_term)
                self.obs.post(S)
                o_new = self._v9_compose(self.obs, S, o_new, 0)

        # --- 잘린 판의 terminal 관측 (리셋 **전**) --------------------------
        if self.bootstrap:
            if o_new is None:
                _mirror(self.obs, self.term_obs, self._state_names)
            if self.n_stack == 1:
                d = self.dim
                if o_new is not _DIRECT:
                    self._term_buf[:, :d].copy_(o_term if o_new is not None
                                                else self._v9_term_obs(S_final, self.term_obs(S_final)) if self.v9
                                                else self.term_obs(S_final))
                if self.priv_dim:
                    # 이력은 방금 민 것 (이번 수 포함).  목표 오차는 **직전 관측의 값**을
                    # 쓴다 -- 엔진의 auto-reset 이 끝난 판의 목표를 이미 새 판 값으로
                    # 덮었다 (물리 파일을 안 고치고는 리셋 전 목표를 못 읽는다).  잘린
                    # 판의 부트스트랩 V 하나에만 들어가는 한 스텝 묵은 값이다.
                    if self.v9:
                        self._term_buf[:, d:d + 10].copy_(self._v9_hist10())
                        self._term_buf[:, d + 10:].copy_(self.stack[:, d + 10:])
                    else:
                        self._term_buf[:, d:d + 15].copy_(self._foe_hist.reshape(self.n, 15))
                        self._term_buf[:, d + 15:].copy_(self.stack[:, d + 15:])
                if o_new is _DIRECT:
                    if self.priv_dim:          # 앞 d 열은 커널이 이미 반올림해 썼다
                        tail = self._term_buf[:, d:]
                        tail.copy_(tail.to(torch.float16))
                else:
                    self._term_buf.copy_(self._term_buf.to(torch.float16))
            else:
                self._roll_into(self._term_buf, self.stack,
                                self.term_obs(S_final), None)

        # --- 새 판 준비 ----------------------------------------------------
        if o_new is None:
            self.obs.reset(done)
        self.rw.prime(S, self.eng.health, self.eng.track, mask=done)
        if self.priv_dim:
            self._foe_hist.mul_((~done).to(self._foe_hist.dtype)[:, None, None])
            if self._own_hist is not None:
                self._own_hist.mul_((~done).to(self._own_hist.dtype)[:, None, None])
            self._priv_fill(S)
        if self.v9 and o_new is None:              # 융합 커널 없는 경로 -- 위에서 `snap()` 했고 방금 `reset(done)` 했다
            x9 = self.obs(S)
            self.obs.post(S)
            o_new = self._v9_compose(self.obs, S, x9, 0)
        self._push(o_new if o_new is not None else self.obs(S), done)
        if self.foe_obs is not None:
            if self.v9:
                Sf = S.flip(1)
                self.foe_obs.snap()
                if self._ffo is not None:
                    xf = self._ffo(Sf, done=done)
                else:
                    self.foe_obs.reset(done)
                    xf = self.foe_obs(Sf)
                self.foe_obs.post(Sf)
                self._push_foe(self._v9_compose(self.foe_obs, Sf, xf, 1, out=self._v9_fo), done)
                return dict(info=info, rew=rew, done=done, outcome=outcome)
            if self._direct:
                # 상대 스택(325 폭) 전체를 커널이 fp16 반올림까지 해서 바로 쓴다 (`_push_foe`
                # 의 `o.to(float16)` 복사와 같은 값).
                self._ffo(S.flip(1), done=done, out=self.foe_stack, round16=True)
                self._foe_tail()
            elif self._ffo is not None:
                self._push_foe(self._ffo(S.flip(1), done=done), done)
            else:
                self.foe_obs.reset(done)
                self._push_foe(self.foe_obs(S.flip(1)), done)
        return dict(info=info, rew=rew, done=done, outcome=outcome)

    # 판 9 행마다 묶음 (`_body` 의 `_v9_rows` 경로).  `gpu/kgen` 이 셋을 커널 하나씩으로 뜬다 -- 상태는 아래 속성 +
    # 관측 객체 (`obs` · `foe_obs`) + 보상 객체 (+ 플러그인 전역)
    ROWS_A_STATE = ("_track_before", "_foe_hist", "_hist_tmp", "_own_hist", "_cmd_scale")
    ROWS_B_STATE = ("_v9_term", "_v9_truth", "stack", "_term_buf", "pstack", "pterm", "_hroll", "_foe_hist", "_own_hist", "_priv_buf",
                    "_v9_hist_k", "_v5_npl", "_v5_pqr", "eng.health", "eng.track", "eng.t")
    ROWS_C_STATE = ("foe_stack", "foe_pstack", "_froll", "_v9_fo", "_v5_npl", "_v5_pqr", "eng.health", "eng.track", "eng.t")

    def _rw_cmd(self, acts):
        """보상 플러그인이 읽는 이 스텝 학습자 속도 명령 [kt] (`reward_t.BatchReward.cmd`, 12-02 쫓김 감속 습관 항) -- 엔진 입력 [내 것] 의 속도 델타."""
        rin = self.rw.rw if hasattr(self.rw, "rw") else self.rw
        if hasattr(rin, "cmd"):
            rin.cmd.copy_(acts[:, 0, 1].to(rin.cmd.dtype))

    def _rows_a(self, S_final, health, outcome, eng, acts):
        """엔진 뒤 · 융합 관측 앞: 보상, 상대 명령 이력 밀기, 판 8 갱신 전 값 (`obs.snap`)."""
        self._rw_cmd(acts)
        rew, _terms = self.rw.step(S_final, health, self._track_before, outcome, eng=eng)
        if self.priv_dim:
            self._push_hist(acts[:, 1], acts[:, 0])
        self.obs.snap()
        return rew

    def _rows_b(self, S, S_final, done, o_new, o_term):
        """융합 관측 (우리) 뒤 · (상대) 앞: 부트스트랩 관측 (`o_term` 이 있을 때), 판 9 조립, 새 판 준비 (보상 · 이력),
        특권, 스택 넣기, 상대 시점 상태 (돌려준다) · 상대 `snap`."""
        if o_term is not None:
            o_term = self._v9_term_obs(S_final, o_term)
        self.obs.post(S)
        o_new = self._v9_compose(self.obs, S, o_new, 0)
        if o_term is not None:
            d = self.dim
            self._term_buf[:, :d].copy_(o_term)
            if self.priv_dim:
                self._term_buf[:, d:d + 10].copy_(self._v9_hist10())
                self._term_buf[:, d + 10:].copy_(self.stack[:, d + 10:])
            self._term_buf.copy_(self._term_buf.to(torch.float16))
        self.rw.prime(S, self.eng.health, self.eng.track, mask=done)
        if self.priv_dim:
            self._foe_hist.mul_((~done).to(self._foe_hist.dtype)[:, None, None])
            if self._own_hist is not None:
                self._own_hist.mul_((~done).to(self._own_hist.dtype)[:, None, None])
            self._priv_fill(S)
        self._push(o_new, done)
        Sf = S.flip(1)
        self.foe_obs.snap()
        return Sf

    def _rows_c(self, Sf, xf, done) -> None:
        """융합 관측 (상대) 뒤: 상대 `post` · 판 9 조립 · 상대 스택 넣기."""
        self.foe_obs.post(Sf)
        self._push_foe(self._v9_compose(self.foe_obs, Sf, xf, 1, out=self._v9_fo), done)

    @torch.no_grad()
    def _capture(self, warmup: int = 3) -> None:
        """`_body` 한 벌을 CUDA 그래프로 뜬다.

        제약은 `combat.enable_graph` 와 같다: 상태는 전부 고정 주소, 동기화 없음,
        난수는 기본 생성기.  엔진의 개별 그래프는 **쓰지 않는다** -- 그래프 안에
        그래프를 뜰 수 없으므로 `eng.step` 을 직접 부르고, 대신 엔진이 그래프에
        요구하는 두 가지(branchless 리셋, 기본 생성기)를 여기서 걸어 준다.
        """
        self.eng.reset_mode = "branchless"
        self.eng.gen = None
        body = self._body
        if self.compile:
            # `mode="reduce-overhead"` 는 **쓰면 안 된다** -- 그것이 내부적으로
            # CUDA 그래프를 뜨므로 아래 우리 캡처와 부딪힌다.  커널 융합만
            # 받고 감싸는 것은 우리가 한다.
            body = torch.compile(self._body,
                                 mode="max-autotune-no-cudagraphs",
                                 dynamic=False)
            warmup = max(warmup, 5)    # 첫 몇 번은 컴파일·오토튠이다
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(warmup):
                body()
        torch.cuda.current_stream().wait_stream(s)
        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph):
            self._gout = body()
        self.reset(seed=None)          # 워밍업이 어지럽힌 상태를 되돌린다

    def recapture(self) -> None:
        """커널 구성이 달라졌을 때 다시 뜬다 (롤아웃 경계에서 불러라).

        보상 가중치 변경에는 필요 없다 -- `reward_t.BatchReward` 와
        `league.BlendedReward` 의 가중치는 텐서라 `refresh()` 가 제자리로 바꾸고,
        그래프는 그 주소를 읽는다.
        """
        if self.graph_mode == "full":
            self._graph = None
            self._capture()

    @torch.no_grad()
    def step(self, actions: torch.Tensor):
        """`actions` (B,) long.  돌려주는 것은 전부 `device` 위의 텐서다.

            obs    (B, obs_dim)  다음 결정에 쓸 쌓인 관측 -- **고정 버퍼다**
                   (v1 49*4, v2 325+18)
            rew    (B,)       `reward_t` 의 출력 버퍼.  들고 있지 말고 복사해라
            done   (B,)  bool
            aux    outcome (B,) int64 / timeout (B,) bool
                   term_obs (B, 49*4) 또는 None -- 잘린 판의 부트스트랩용
        """
        self._step_pre(actions)
        if self._graph is not None:
            self._graph.replay()
            out = self._gout
        else:
            out = self._body()
        return self._step_post(out)

    def _step_pre(self, actions: torch.Tensor) -> None:
        """`step` 의 앞 -- 내 행동을 싣고 상대 행동을 만든다 (그래프 밖 또는 롤아웃 그래프 안).

        `train_gpu._StepGraph` 가 이것 + `_body` + `_step_post` 를 **한 그래프**로 뜬다 --
        그래서 여기와 `_step_post` 에는 텐서 값에 따른 파이썬 분기가 없어야 한다.
        """
        self._act_in.copy_(actions)
        if self.cont:
            # 판 기록에는 기수 칸 하나만 (-1 ~ 1)
            self._act_log.copy_(self._act_in[:, 0].clamp(-1.0, 1.0))
            self._acts = self._act_log
        else:
            self._acts = self._act_in
        self._step_foe()

    def _step_foe(self) -> None:
        """상대 행동 (리그 / 내장 슬롯) -> `_foe_del_in` · `_foe_act_in`.  내 행동과 무관하다 --
        롤아웃 그래프가 학습자 순전파와 **나란히** 돌린다 (`train_gpu._StepGraph`)."""
        if self.league is not None:
            # 리그가 좌석마다 다른 상대를 한 번에 돌린다 (`StackedActor` 의 bmm).
            # 그래프 **밖**에서 만든다 -- 좌석 배치가 사이클마다 바뀌므로
            # 안에 넣으면 그때마다 재캡처해야 한다.
            # ace 좌석은 그래프 안에서 덮는다 (`_ace_graph`, __init__ 주석).
            if self._ace_graph:
                self._refresh_ace()
            fd = self.league.foe_deltas(self.eng.S, self.foe_stack,
                                        ace=not self._ace_graph)
            self._foe_del_in.copy_(fd)
            self._foe_act_in.copy_(self._deltas_to_index(fd))
        elif self.foe_obs is not None:
            self._foe_act_in.copy_(self._foe_actions())
            d0, d1 = self._decode(self._foe_act_in)
            self._foe_del_in[:, 0].copy_(d0)
            self._foe_del_in[:, 1].copy_(d1)
        # `static` 은 `_foe_del_in` 이 0 인 채로 두면 그대로 델타 0 이다.
        # 궤적에 남길 상대 행동.  ace 는 인덱스를 거치지 않으므로 -1 (= null)
        self._facts = (self._foe_act_in if self.foe_obs is not None
                       else self._minus1)

    def _step_post(self, out: dict, pos: torch.Tensor | None = None):
        """`step` 의 뒤 -- 판 장부·리그 전적.  `pos` (디바이스 (1,) long) 를 주면 판 기록을
        리스트 대신 롤아웃 고리 버퍼의 `pos` 칸에 쓴다 (그래프 안, `flush_rings` 가 옮긴다)."""
        info, rew = out["info"], out["rew"]

        # **그래프가 내는 텐서는 복제해서 내보낸다.**  전부 그래프 풀의 것이라
        # 다음 재생에 덮어써진다.  아래 `_accumulate` 는 판 기록을 롤아웃이 끝날
        # 때까지 들고 있으므로, 복제하지 않으면 **쌓아 둔 128 개가 전부 마지막
        # 스텝의 값**이 된다 -- 실제로 40M 스텝을 돌리고 판 기록이 0 줄로 나왔다.
        done = out["done"].clone()
        outcome = out["outcome"].clone()
        term = self.pterm

        self._accumulate(info, rew, done, outcome, info["health"], pos=pos)

        if self.league is not None:
            # 전적 보고.  **여기에 동기화가 없다** -- 리그는 좌석별 합계를
            # `index_add_` 로 GPU 에 쌓아 두고 롤아웃 끝의 `drain()` 에서 한 번만
            # 내린다.  `done.any()` 한 줄이면 branchless 리셋으로 아낀 것이
            # 스텝마다 도로 나간다.
            #
            # 🔴 **체력을 같이 넘긴다** -- 리그가 시간초과를 체력차로 판정승 /
            # 판정패 / 무승부로 가른다 (`League.DECISION_EDGE`).  `info["health"]`
            # 는 `combat.step` 이 **auto-reset 전에** 떠 둔 사본이라 그 판의
            # 마지막 체력이다 (`self.eng.health` 를 그대로 주면 끝난 판이 이미
            # 1.0 으로 되돌아가 있어 전부 무승부로 찍힌다).
            self.league.report(outcome, done, tainted=self._taint,
                               health=info["health"])
            self._taint &= ~done          # 판이 끝나면 오염 표시를 지운다

        if pos is None:
            self._last_done = done
        else:
            self._last_done.copy_(done)           # 그래프 안 -- 주소를 안 바꾼다
        timeout = outcome == C.TIMEOUT
        return self.pstack, rew, done, dict(outcome=outcome, timeout=timeout,
                                           term_obs=term)

    # -------------------------------------------------------------- 판 기록

    def _replay_pick(self, spec, bounds):
        """궤적을 남길 환경.  `None` 없음 / 정수 하나 / `"seats"` 좌석마다 하나.

        좌석마다 고를 때는 **판 기록 표본 안에서** 고른다.  궤적 파일에는 상대
        이름이 없고 뷰어가 같은 판의 기록 줄(`episodes_*.jsonl` 의 `replay` 칸)로
        이어 붙이기 때문이다 -- 기록되지 않는 환경의 궤적은 상대를 알 수 없는
        궤적이 된다.  그래서 표본이 비면 궤적도 안 남긴다.
        """
        if spec is None:
            return None
        if isinstance(spec, str):
            if spec != "seats":
                raise ValueError(f"replay_env {spec!r}")
            if not self.log_envs:
                return None
            idx, sel = self._log_idx.tolist(), []
            for s in range(len(bounds) - 1):
                lo, hi = int(bounds[s]), int(bounds[s + 1])
                for v in idx:                  # `_log_idx` 는 오름차순이다
                    if lo <= v < hi:
                        sel.append(v)
                        break
            if not sel:
                return None
            return torch.tensor(sorted(set(sel)), device=self.device,
                                dtype=torch.int64)
        spec = int(spec)
        if spec < 0:
            return None
        return torch.tensor([spec], device=self.device, dtype=torch.int64)

    def _acc_rows(self, rew, t, in_wez, wez1, rng, trk, Sf, health, outcome, done):
        """판 장부의 행마다 부분 (판끼리 섞지 않는다 -- `gpu/kgen` 이 커널 하나로 생성한다).  누적을 갱신하고,
        판 기록 줄 `row` (n, 16) · 궤적 앞 20 칸 `fra` (n, 20) · 착취자 합계 재료 `xs` (n, 10) 를 낸 뒤 끝난 판의
        누적을 비운다.  `row` 의 11 번 칸 = 환경 번호 (`_env_f`), `fra` 는 궤적 줄의 행마다 칸 전부 (앞 20 + 내 행동 ·
        상대 델타 넷 -- `_accumulate` 가 모은 뒤 가운데에 조종면 8 칸을 끼운다)."""
        dt = self.dtype
        self.ep_ret += rew
        self.ep_steps += 1
        self.ep_wez += in_wez.to(dt) * self.dt
        torch.maximum(self.ep_long, trk, out=self.ep_long)
        torch.minimum(self.ep_min_r, rng, out=self.ep_min_r)
        self.ep_first.copy_(torch.where(in_wez & (self.ep_first < 0), t, self.ep_first))
        # 최저 고도 [ft] · 실제 선회율 [deg/s] (속도 벡터 방위각 변화, 판 첫 스텝은 빼고)
        torch.minimum(self.ep_min_alt, Sf[:, 0, 2] / 0.3048, out=self.ep_min_alt)
        torch.maximum(self.ep_max_alt, Sf[:, 0, 2] / 0.3048, out=self.ep_max_alt)
        self.ep_alt_s.add_(Sf[:, 0, 2] / 0.3048); self.ep_alt_n.add_(1.0)
        hd = torch.atan2(Sf[:, 0, 7], Sf[:, 0, 6])
        tr = C.wrap_pi(hd - self.ep_hprev).abs() * (180.0 / math.pi / self.dt)
        tr = torch.where(self.ep_steps > 1, tr, torch.zeros_like(tr))
        torch.maximum(self.ep_max_tr, tr, out=self.ep_max_tr)
        self.ep_hprev.copy_(hd)
        _lo = torch.nan_to_num(self.ep_min_alt, posinf=0.0)
        _hi = torch.nan_to_num(self.ep_max_alt, neginf=0.0)
        _mn = self.ep_alt_s / self.ep_alt_n.clamp_min(1.0)
        outs = []
        if self._log_all is not None:
            outs.append(torch.stack((
                t, outcome.to(dt),
                health[:, 0], health[:, 1],
                self.ep_steps.to(dt), self.ep_ret,
                self.ep_wez, self.ep_first, self.ep_long,
                torch.nan_to_num(self.ep_min_r, posinf=0.0),
                self.slot_of.to(dt), self._env_f,
                _lo, self.ep_max_tr, _hi, _mn), dim=1))
        if self._rp_all is not None:
            u = lambda x: x.unsqueeze(1)                          # noqa: E731
            a0, f0, a1, f1 = self._rp_cmd()
            outs.append(torch.cat((u(t), Sf[:, 0, :6], Sf[:, 1, :6], u(health[:, 0]), u(health[:, 1]),
                                   u(in_wez.to(dt)), u(wez1.to(dt)), u(trk), u(a0), u(f0), u(a1), u(f1)), dim=1))
        if self._exp_acc is not None:
            m = done.to(dt)
            outs.append(torch.stack((
                self.ep_ret * m, self.ep_steps.to(dt) * m, m,
                _lo * m, _hi * m, _mn * m, self.ep_max_tr * m,
                self.ep_max_tr * m, torch.where(done, _lo, torch.full_like(_lo, float("inf"))),
                torch.where(done, _hi, torch.full_like(_hi, float("-inf")))), dim=1))
        # 끝난 판의 누적은 비운다 (값은 `x * keep` / `where(done, c, x)` 와 같다)
        keep = (~done).to(dt)
        self.ep_ret.mul_(keep)
        self.ep_wez.mul_(keep)
        self.ep_long.mul_(keep)
        self.ep_steps.masked_fill_(done, 0)
        self.ep_first.masked_fill_(done, -1.0)
        self.ep_min_r.masked_fill_(done, float("inf"))
        self.ep_min_alt.masked_fill_(done, float("inf"))
        self.ep_max_alt.masked_fill_(done, float("-inf"))
        self.ep_alt_s.masked_fill_(done, 0.0)
        self.ep_alt_n.masked_fill_(done, 0.0)
        self.ep_max_tr.masked_fill_(done, 0.0)
        return outs

    def _rp_cmd(self):
        """궤적 줄의 내 행동 · 상대 델타 (기수 칸, 상대 기수, 속도 칸, 상대 속도) -- 행마다 (n,) 넷.  연속 = 자른 행동 x 눈금,
        잘게 자른 격자 = 칸을 푼 델타, 9 칸 = 칸 번호 (속도 둘은 NaN)."""
        dt = self.dtype
        if self.cont:
            return ((self._act_in[:, 0].clamp(-1.0, 1.0) * N.CONT_SCALE[0]).to(dt), self._foe_del_in[:, 0].to(dt),
                    (self._act_in[:, 1].clamp(-1.0, 1.0) * N.CONT_SCALE[1]).to(dt), self._foe_del_in[:, 1].to(dt))
        if self.quant:
            d0, d1 = self._decode(self._act_in)
            if self._ovr_on:
                # 출력층이 다른 착취자 구간은 자기 격자로 푼 델타 (`_pre_engine` 과 같은 값) -- 칸 0 을 풀면 늘 (-30, -20) 이다
                d0 = torch.where(self._ovr_m, self._ovr[:, 0].to(d0.dtype), d0)
                d1 = torch.where(self._ovr_m, self._ovr[:, 1].to(d1.dtype), d1)
            return d0.to(dt), self._foe_del_in[:, 0].to(dt), d1.to(dt), self._foe_del_in[:, 1].to(dt)
        nan = torch.full_like(self._foe_del_in[:, 0], float("nan")).to(dt)
        return self._acts.to(dt), self._facts.to(dt), nan, nan

    #: `_acc_rows` 가 상태로 읽고 쓰는 `GpuVec` 속성 (`gpu/kgen` 의 `only`)
    ACC_STATE = ("ep_ret", "ep_steps", "ep_wez", "ep_long", "ep_min_r", "ep_first", "ep_min_alt", "ep_max_alt",
                 "ep_alt_s", "ep_alt_n", "ep_hprev", "ep_max_tr", "slot_of", "_env_f", "_act_in", "_foe_del_in",
                 "_hgrid", "_vgrid", "_ovr", "_ovr_m")

    def _accumulate(self, info, rew, done, outcome, health, pos=None) -> None:
        """판 장부.  **전부 제자리**다 (롤아웃 그래프 `train_gpu._StepGraph` 가 캡처할 수 있게).

        행마다 부분은 `_acc_rows` (생성 커널 하나), 판끼리 모으는 부분 (판 기록 · 궤적 환경 고르기, 착취자 칸
        `index_add_` · `index_reduce_`) 은 여기 torch 로.  `pos` 가 있으면 판 기록·궤적 줄을 리스트에 붙이는 대신
        고리 버퍼 `_ring_*[pos]` 에 쓴다 (롤아웃 끝의 `flush_rings` 가 리스트로 옮긴다 -- `drain_*` 는 그대로)."""
        eng = info["eng"]
        outs = list(self._acc_rows(rew, info["t"], eng["in_wez"][:, 0], eng["in_wez"][:, 1], eng["r"][:, 0],
                                   info["track"][:, 0], info["S_final"], health, outcome, done))
        if self._log_all is not None:
            L = self._log_all                 # 좌석마다 고르게 뽑은 환경 번호
            row = outs.pop(0)[L]              # 11 번 칸 (환경 번호) 은 `_acc_rows` 가 이미 채웠다
            dn = done[L]
            k = self._n_log_main
            if pos is not None:
                self._ring_ep.index_copy_(0, pos, row.unsqueeze(0))
                self._ring_ep_done.index_copy_(0, pos, dn.unsqueeze(0))
            else:
                if k:
                    self._ep_buf.append(row[:k])
                    self._ep_done.append(dn[:k])
                if row.shape[0] > k:
                    self._xep_buf.append(row[k:])
                    self._xep_done.append(dn[k:])

        if self._rp_all is not None:
            i = self._rp_all                  # (R,) -- 좌석마다 대표 환경 하나
            fra = outs.pop(0)[i]              # (R, 22) = 앞 18 + [내 기수 칸, 상대 기수, 내 속도 칸, 상대 속도]
            if self._ap_cmd is not None:
                # `(n*2, 4)` -> `(R, 8)`.  좌석 순서가 곧 [내 것 4, 상대 것 4] 다.
                now = self._ap_cmd.view(self.n, 2, 4)[i].reshape(-1, 8)
                # 끝나는 프레임은 이미 리셋된 값이라 직전 것을 쓴다 (동기화 없음).
                self._rp_ctl.copy_(torch.where(done[i].unsqueeze(1), self._rp_ctl, now))
            # 🔴 11-29 (사용자: "내 행동 30, 0 -- 0 만 낸다"): 전에는 `:22` 로 잘라 조종면 8 칸이 속도 두 칸 **뒤**에 붙어
            # 속도 칸에 상대 러더 · 스로틀이 찍혔다.  `REPLAY_COLS` = 앞 18 + 기수 둘 (18, 19) + 조종면 8 (20~27) + 속도 둘 (28, 29).
            fr = torch.cat((fra[:, :20], self._rp_ctl, fra[:, 20:]), dim=1)   # (R, C) -- `REPLAY_COLS` 순서
            dn = done[i]
            r = self._n_rp_main
            if pos is not None:
                self._ring_rp.index_copy_(0, pos, fr.unsqueeze(0))
                self._ring_rp_done.index_copy_(0, pos, dn.unsqueeze(0))
            else:
                if r:
                    self._rp_buf.append(fr[:r])
                    self._rp_done.append(dn[:r])
                if fr.shape[0] > r:
                    self._xrp_buf.append(fr[r:])
                    self._xrp_done.append(dn[r:])

        # --- 착취자 좌석의 판 합계 (비우기 **전** 값 -- `_acc_rows` 가 낸다) -------------
        # 🔴 동기화 없음: `done` 을 float 마스크로 곱해 제자리로 더하기만 한다.
        if self._exp_acc is not None:
            xs = outs.pop(0)
            self._exp_acc.index_add_(0, self._exp_bucket, xs[:, 0:3])
            self._exp_alt.index_add_(0, self._exp_bucket, xs[:, 3:7])
            self._exp_tr.index_reduce_(0, self._exp_bucket, xs[:, 7], "amax")
            self._exp_lo.index_reduce_(0, self._exp_bucket, xs[:, 8], "amin")
            self._exp_hi.index_reduce_(0, self._exp_bucket, xs[:, 9], "amax")

    # ------------------------------------------------ 롤아웃 그래프용 고리 버퍼

    def alloc_rings(self, T: int, rp_cols: int) -> None:
        """롤아웃 그래프(`train_gpu._StepGraph`) 가 스텝마다 판 기록을 쓸 `(T, ...)` 버퍼.
        `rp_cols` 는 궤적 한 줄의 폭 (`_accumulate` 의 `fr` 폭)."""
        if getattr(self, "_ring_T", 0) >= T and getattr(self, "_ring_rp_cols", -1) == rp_cols:
            return
        f = dict(device=self.device, dtype=self.dtype)
        La = 0 if self._log_all is None else int(self._log_all.numel())
        R = 0 if self._rp_all is None else int(self._rp_all.numel())
        self._ring_ep = torch.zeros(T, La, len(EP_COLS), **f)
        self._ring_ep_done = torch.zeros(T, La, device=self.device, dtype=torch.bool)
        self._ring_rp = torch.zeros(T, R, rp_cols, **f)
        self._ring_rp_done = torch.zeros(T, R, device=self.device, dtype=torch.bool)
        self._ring_T = T
        self._ring_rp_cols = rp_cols

    def ring_tensors(self) -> list:
        return [getattr(self, k, None) for k in ("_ring_ep", "_ring_ep_done", "_ring_rp",
                                                 "_ring_rp_done")]

    def flush_rings(self, t0: int, t1: int) -> None:
        """고리 버퍼의 스텝 `[t0, t1)` 을 판 기록 리스트로 옮긴다 (`_accumulate` 가 붙였을 것과
        같은 줄, 같은 순서).  복제 한 번씩 -- 다음 롤아웃이 고리를 덮어도 리스트는 안전하다."""
        if t1 <= t0:
            return
        k = self._n_log_main
        if self._log_all is not None:
            ep = self._ring_ep[t0:t1].clone()
            epd = self._ring_ep_done[t0:t1].clone()
            for j in range(t1 - t0):
                if k:
                    self._ep_buf.append(ep[j, :k])
                    self._ep_done.append(epd[j, :k])
                if ep.shape[1] > k:
                    self._xep_buf.append(ep[j, k:])
                    self._xep_done.append(epd[j, k:])
        if self._rp_all is not None:
            r = self._n_rp_main
            rp = self._ring_rp[t0:t1].clone()
            rpd = self._ring_rp_done[t0:t1].clone()
            for j in range(t1 - t0):
                if r:
                    self._rp_buf.append(rp[j, :r])
                    self._rp_done.append(rpd[j, :r])
                if rp.shape[1] > r:
                    self._xrp_buf.append(rp[j, r:])
                    self._xrp_done.append(rpd[j, r:])

    @torch.no_grad()
    def drain_episodes(self):
        """롤아웃이 끝난 뒤 **한 번** 부른다.  여기서만 GPU -> CPU 로 내린다.

        돌려주는 것: (판 기록 numpy (N, len(EP_COLS)), 궤적 프레임 리스트)
        옮기는 양은 `log_envs x 롤아웃 길이 x 11` 짜리 한 덩어리뿐이라,
        4096 x 128 롤아웃에서도 수백 KB 다 (관측 전체는 400 MB 다).
        """
        rows = None
        if self._ep_buf:
            buf = torch.stack(self._ep_buf)                 # (T, L, C)
            msk = torch.stack(self._ep_done)                # (T, L)
            rows = buf[msk].cpu().numpy()
            self._ep_buf.clear(); self._ep_done.clear()
        frames = None
        if self._rp_buf:
            # (T, R, C) 와 (T, R).  R 은 궤적 줄기 수 = `self.replay_env` 의 길이다
            # (좌석마다 하나).  **줄기별로 갈라서 읽어야 한다** -- 한 줄로 펴면
            # 좌석 48 개의 프레임이 뒤섞인 궤적이 하나 나온다.
            frames = (torch.stack(self._rp_buf).cpu().numpy(),
                      torch.stack(self._rp_done).cpu().numpy())
            self._rp_buf.clear(); self._rp_done.clear()
        return rows, frames

    @torch.no_grad()
    def drain_exp_episodes(self):
        """착취자 줄기의 판 기록·궤적.  `drain_episodes` 와 **모양이 같다.**

        🔴 **이것은 Main 의 집계에 들어가지 않는다.**  부르는 쪽
        (`train_gpu._Episodes.push_exp`)이 `runs/<Main>/exp_<성향>/` 아래
        **따로** 떨구고, `rollout/*` 도 `counts` 도 여기서 나오지 않는다.
        `drain_episodes()` 의 반환을 안 바꾸려고 메서드를 가른다 -- 그 함수는
        셀프테스트·벤치가 같이 부른다.

        양은 성향 하나에 환경 하나라, 성향 3 종이면 롤아웃당 `3 x T x 28` 이다
        (실측 96 스텝이면 8 KB 대).  여기가 이 경로의 유일한 GPU->CPU 이동이고
        `drain_episodes()` 와 **같은 롤아웃 경계**에서 불린다.
        """
        rows = None
        if self._xep_buf:
            buf = torch.stack(self._xep_buf)
            msk = torch.stack(self._xep_done)
            rows = buf[msk].cpu().numpy()
            self._xep_buf.clear(); self._xep_done.clear()
        frames = None
        if self._xrp_buf:
            frames = (torch.stack(self._xrp_buf).cpu().numpy(),
                      torch.stack(self._xrp_done).cpu().numpy())
            self._xrp_buf.clear(); self._xrp_done.clear()
        return rows, frames

    @torch.no_grad()
    def take_exp_stats(self) -> dict[str, tuple[float, float, float]]:
        """착취자 구간의 판 합계.  **읽으면 비운다** (`League.take_outcomes` 규약).

        돌려주는 것: `{성향: (리턴 합, 스텝 합, 판 수)}`.  **평균이 아니라 합과
        판 수**다 -- 부르는 쪽이 나눠야 판 수를 같이 찍게 된다.

        여기 리턴은 `BlendedReward` 가 **그 좌석의 가중치**로 낸 보상의 누적이다
        (`PROFILES[성향]["w"]`).  Main 보상이 아니다.  롤아웃 끝에 **한 번만**
        부른다 -- 이 한 줄이 이 경로의 유일한 GPU->CPU 동기화다.
        """
        if self._exp_acc is None:
            return {}
        v = self._exp_acc.to("cpu").tolist()
        self._exp_acc.zero_()
        return {nm: (float(v[j][0]), float(v[j][1]), float(v[j][2]))
                for j, nm in enumerate(self._exp_stat_names)}

    def take_exp_alt(self) -> dict[str, tuple]:
        """착취자별 고도 · 선회 `{성향: (평균 최저, 평균 최고, 평균 고도, 가장 낮은 판, 가장 높은 판 [ft], 평균 최대 선회율, 가장 크게 돈 판 [deg/s])}`.  읽으면 비운다.
        `take_exp_stats` 와 같은 롤아웃 끝에 부른다 (판 수는 그쪽 세 번째 값)."""
        if getattr(self, "_exp_alt", None) is None:
            return {}
        n = self._exp_acc[:, 2].clamp_min(1.0)
        a = (self._exp_alt / n.unsqueeze(1)).to("cpu").tolist()
        lo, hi, tr = self._exp_lo.to("cpu").tolist(), self._exp_hi.to("cpu").tolist(), self._exp_tr.to("cpu").tolist()
        self._exp_alt.zero_(); self._exp_lo.fill_(float("inf")); self._exp_hi.fill_(float("-inf")); self._exp_tr.zero_()
        return {nm: (a[j][0], a[j][1], a[j][2], lo[j], hi[j], a[j][3], tr[j]) for j, nm in enumerate(self._exp_stat_names)}

    @torch.no_grad()
    def take_nan_count(self) -> int:
        """플랜트가 만난 NaN/inf 입력 수.  **읽으면 비운다.**

        `autopilot.NMaxTable.nan_count()` 를 여기로 끌어낸다.  그 계수기는 2026-09-17
        (이터 225) 과 2026-09-18 (이터 4,570) 의 CUDA 크래시

            IndexKernel.cu:111  Assertion `-sizes[i] <= index && index < sizes[i]`

        를 고치면서 달아 놓은 것인데 **아무도 부르지 않았다** (`grep -rn nan_count gpu/`
        가 정의 한 줄뿐이었다).  관측(`obs._finite`)과 보상이 NaN 을 걸러 내므로
        **플랜트 안의 NaN 은 다른 어떤 곡선에도 안 보인다** -- 이 수가 유일한 눈이다.

        🔴 **그래프 안에서 부르지 마라.**  `.item()` 한 줄이
        `cudaErrorStreamCaptureInvalidated` 다.  `take_exp_stats()` 와 같은 규약으로
        **롤아웃 경계에서 한 번만** 부른다 (`train_gpu` 의 그 자리).

        동역학이 `turn_rate` 면 `NMaxTable` 이 없다 -- 그때는 0 이다 (배선이 끊긴
        것과 구분이 안 되므로 `has_nan_probe` 로 같이 본다).
        """
        t = getattr(getattr(getattr(self.eng, "dyn", None), "ap", None),
                    "n_max", None)
        if t is None or not hasattr(t, "nan_count"):
            return 0
        return int(t.nan_count(reset=True))

    @property
    def has_nan_probe(self) -> bool:
        """`take_nan_count()` 가 진짜 계수기를 읽고 있나 (0 의 뜻을 가른다)."""
        t = getattr(getattr(getattr(self.eng, "dyn", None), "ap", None),
                    "n_max", None)
        return t is not None and hasattr(t, "nan_count")

    def memory_mb(self) -> float:
        return self.eng.memory_mb()


# ---------------------------------------------------------------- 자체 점검

def _check_stack_convention(n: int = 8, steps: int = 7) -> int:
    """GPU 스태킹이 `my_network.FrameStacker` 와 **같은 벡터**를 내는지 본다.

    규약이 갈라지면 같은 가중치가 학습과 채점에서 다른 입력을 받는다.  숫자로
    확인하지 않으면 그 버그는 곡선에 안 보인다.
    """
    import numpy as np

    import my_network
    dim = 5
    rng = np.random.default_rng(0)
    obs = rng.standard_normal((steps, n, dim)).astype(np.float32)
    done = rng.random((steps, n)) < 0.25

    ref = np.zeros((steps, n, dim * FRAME_STACK), dtype=np.float32)
    packs = [my_network.FrameStacker() for _ in range(n)]
    for t in range(steps):
        for i in range(n):
            if t > 0 and done[t - 1, i]:
                packs[i].reset()
            ref[t, i] = packs[i].push(obs[t, i])

    v = GpuVec.__new__(GpuVec)
    v.dim = dim
    v._tmp = torch.zeros(n, dim * (FRAME_STACK - 1))
    got = torch.zeros(n, dim * FRAME_STACK)
    out = np.zeros_like(ref)
    for t in range(steps):
        d = None if t == 0 else torch.as_tensor(done[t - 1])
        v._roll_into(got, got, torch.as_tensor(obs[t]), d)
        out[t] = got.numpy()
    err = float(np.abs(out - ref).max())
    print(f"프레임 스태킹 규약 대조 -- 최대오차 {err:.3e} "
          f"({steps} 스텝 x {n} 환경, 판 경계 {int(done[:-1].sum())} 회)")
    return int(err > 0)


def _check_episode_boundary(device: str = "cuda", n: int = 64,
                            t_max: float = 3.0, graph="full",
                            obs_version: int = 1) -> int:
    """판 경계에서 세 가지가 동시에 맞아야 한다.  하나라도 어긋나면 곡선에 안 보인다.

      1. 새 판의 첫 관측은 스택 앞 3 프레임이 **0** 이다 (`VecFrameStack` 규약)
      2. 보상이 읽는 조준시간은 이 스텝 갱신 **전** 값이다 (`observe()` 규약)
      3. 새 판의 `prev` 는 **리셋 상태**로 심어져 있다 (`Shaped.reset` 규약).
         안 심으면 첫 스텝의 포텐셜 쉐이핑이 통째로 0 이 된다.

    `t_max` 를 3 초로 줄여 60 스텝마다 전 판이 한꺼번에 끝나게 만든다 -- 경계를
    보려고 40 만 스텝을 돌릴 이유가 없다.
    """
    # 두 번 돈다 (`selftest` 가 그렇게 부른다).  `graph="full"` 이라야 **그래프
    # 풀 텐서를 복제하지 않고 쌓는** 고장이 보이고, `graph="off"` 라야 조준시간
    # 규약을 감시자로 잡을 수 있다 (replay 는 파이썬을 안 지나가므로 감시자가
    # 안 걸린다).
    if device != "cuda":
        graph = "off"
    v = GpuVec(n, device=device, opponent="static", t_max=t_max, seed=7,
               graph=graph, log_envs=n, replay_env=0, bootstrap=True,
               obs_version=obs_version)
    if v.n_stack == 1:
        # v2 -- 스택이 없으므로 "앞 3 프레임 0" 대신 **이력 채널 0** 을 본다:
        # 관측의 각속도·가속도·행동 이력·v1 선회율 (`FIRST_ZERO_IDX`) + 특권 명령 이력.
        _z = list(v.OM.M.FIRST_ZERO_IDX) + list(range(v.dim, v.dim + (10 if v.v9 else 15)))
        zero_idx = torch.tensor(_z, device=v.device)
    else:
        zero_idx = torch.arange(3 * v.dim, device=v.device)
    v.reset(seed=7)
    a = torch.zeros(n, device=v.device, dtype=torch.int64)
    bad = [0, 0, 0]
    boundaries = 0
    for _ in range(140):
        before = v.eng.track.clone()
        seen = {}
        orig = v.rw.step

        def spy(S=None, health=None, track=None, outcome=None, **kw):
            seen["track"] = track
            return orig(S, health, track, outcome, **kw)

        v.rw.step = spy
        _, _, done, _ = v.step(a)
        v.rw.step = orig
        if "track" in seen:                # 그래프 경로에서는 안 걸린다
            bad[1] += int(not torch.equal(seen["track"], before))
        # 판이 끝난 **그 스텝**의 결과를 본다.  한 스텝만 늦게 보면 이미 새 판의
        # 두 번째 프레임이 들어와 있어 앞 3 칸이 0 이 아니다 (검사가 틀린 것이지
        # 구현이 틀린 것이 아니다 -- 처음에 그렇게 짜서 한 번 속았다).
        if bool(done.any()):
            boundaries += int(done.sum())
            bad[0] += int((v.stack[:, zero_idx][done] != 0).any())
            # 판 첫 스텝은 보상이 0 이다 (`my_reward` 머리말) -- 끝난 판**만** prev 가
            # 비고, 나머지는 그대로 남아 있어야 한다.
            bad[2] += int((v.rw.has_prev != ~done).any())
    rows, _ = v.drain_episodes()
    got = 0 if rows is None else len(rows)
    print(f"판 경계 불변식 (관측 v{v.obs_version}, graph={v.graph_mode}) -- "
          f"경계 {boundaries} 회 / 140 스텝 x {n} 환경")
    for i, name in enumerate(("스택 0 패딩" if v.n_stack > 1 else "이력 채널 0",
                              "조준시간 = 갱신 전",
                              "새 판만 prev 비움")):
        mark = ("통과" if not bad[i] else f"실패 {bad[i]}")
        if i == 1 and v.graph_mode != "off":
            mark = "건너뜀 (eager 실행에서 잰다)"
        print(f"    {name:<20} {mark}")
    ok = got == boundaries
    print(f"    {'판 기록 줄 수':<20} {'통과' if ok else f'실패 -- {got} 줄'}"
          f"  ({got} / {boundaries})")
    return sum(bad) + (not ok)


def _check_graph_matches_eager(device: str = "cuda", n: int = 128,
                               steps: int = 150, obs_version: int = 1) -> int:
    """같은 입력에 대해 **그래프 경로와 eager 경로가 같은 값**을 내는지 본다.

    `_body` 를 한 벌만 쓰므로 원리상 같아야 하지만, 그래프에서만 틀리는 고장이
    따로 있다 -- 캡처 때 새로 할당된 텐서를 다음 replay 가 안 갱신하거나(재대입),
    출력 버퍼를 복사 안 하고 들고 있거나.  그런 것은 **값으로만** 잡힌다.

    판 경계 **전까지만** 잰다.  경계를 넘으면 스폰 난수를 소비하는데, 그래프
    경로는 기본 생성기를(캡처가 사용자 생성기를 못 잡는다) eager 경로는 엔진
    전용 생성기를 쓰므로 거기서부터는 다른 판이 된다 -- 비교가 성립하지 않는다.
    경계 동작은 `_check_episode_boundary` 가 두 모드에서 각각 본다.
    """
    if device != "cuda":
        print("그래프-eager 대조 -- cuda 가 아니라 건너뜀")
        return 0

    def mk(g):
        return GpuVec(n, device=device, opponent="static", t_max=200.0,
                      seed=5, graph=g, log_envs=0, replay_env=None,
                      bootstrap=True, obs_version=obs_version)

    ve, vg = mk("off"), mk("full")
    ve.reset(seed=5)
    vg.reset(seed=5)
    g = torch.Generator(device=device).manual_seed(99)
    worst = {"obs": 0.0, "rew": 0.0, "term": 0.0}
    bad = 0
    for _ in range(steps):
        a = torch.randint(0, 9, (n,), generator=g, device=device)
        oe, re_, de, xe = ve.step(a)
        og, rg, dg, xg = vg.step(a)
        worst["obs"] = max(worst["obs"], float((oe - og).abs().max()))
        worst["rew"] = max(worst["rew"], float((re_ - rg).abs().max()))
        worst["term"] = max(worst["term"],
                            float((xe["term_obs"] - xg["term_obs"]).abs().max()))
        bad += int(not torch.equal(de, dg)) + int(
            not torch.equal(xe["outcome"], xg["outcome"]))
    print(f"그래프-eager 대조 (관측 v{obs_version}) -- {steps} 스텝 x {n} 환경 (판 경계 전)")
    for k, e in worst.items():
        print(f"    {k:<6} 최대오차 {e:.3e}   {'통과' if e == 0.0 else '실패'}")
    print(f"    {'done/outcome':<12} {'통과' if not bad else f'실패 {bad}'}")
    return int(any(e != 0.0 for e in worst.values())) + int(bad > 0)


def _check_obs_direct(device: str = "cuda", n: int = 512, steps: int = 200,
                      obs_version: int = 2) -> int:
    """융합 관측이 스택에 바로 쓰는 경로(`_direct`) 가 옛 경로(복사 + 반올림 왕복)와 **비트까지**
    같은가 -- 학습자 스택·상대 스택·부트스트랩 버퍼·보상·done, 판 경계와 시간초과를 여러 번 넘긴다.

    두 벌을 **차례로** 돌린다 (그래프 경로는 기본 생성기를 쓰므로 번갈아 돌리면 난수가 섞인다).
    """
    import os
    if device != "cuda":
        print("관측 바로 쓰기 대조 -- cuda 가 아니라 건너뜀")
        return 0
    rec = {}
    for tag, flag in (("old", "0"), ("new", "1")):
        old_env = os.environ.get("AIRCOMBAT_OBS_DIRECT")
        os.environ["AIRCOMBAT_OBS_DIRECT"] = flag
        try:
            torch.manual_seed(7)
            v = GpuVec(n, device=device, opponent="self", t_max=4.0, seed=7, graph="full",
                       log_envs=0, replay_env=None, bootstrap=True, obs_version=obs_version)
        finally:
            if old_env is None:
                os.environ.pop("AIRCOMBAT_OBS_DIRECT", None)
            else:
                os.environ["AIRCOMBAT_OBS_DIRECT"] = old_env
        if v._direct != (flag == "1"):
            print(f"관측 바로 쓰기 대조 -- `_direct` 가 {v._direct} (기대 {flag == '1'})   실패")
            return 1
        v.reset(seed=7)
        g = torch.Generator(device=device).manual_seed(11)
        out = []
        for _ in range(steps):
            a = torch.randint(0, 9, (n,), generator=g, device=device)
            o, r, d, x = v.step(a)
            # 부트스트랩 관측은 끝난 판 행만 뜻이 있다 (바로 쓰기 경로는 다른 행을 안 쓴다)
            out.append((o.clone(), v.foe_stack.clone(), x["term_obs"][d].clone(), r.clone(),
                        d.clone(), x["outcome"].clone()))
        rec[tag] = out
        del v
    worst, edges, touts = 0.0, 0, 0
    for a, b in zip(rec["old"], rec["new"]):
        for ta, tb in zip(a, b):
            if not torch.equal(ta, tb):
                worst = max(worst, float((ta.float() - tb.float()).abs().max()) or float("inf"))
        edges += int(a[4].sum())
        touts += int((a[5] == C.TIMEOUT).sum())
    ok = worst == 0.0 and edges > 0 and touts > 0
    print(f"관측 바로 쓰기 대조 (v{obs_version}) -- {steps} 스텝 x {n} 환경, 판 경계 {edges}, 시간초과 {touts}: "
          f"스택·상대 스택·부트스트랩·보상·done 최대차 {worst:.1e} (0 이어야 한다)   "
          f"{'통과' if ok else '실패'}")
    return int(not ok)


def _check_reward_geom(device: str = "cuda", n: int = 1024, steps: int = 150) -> int:
    """보상 포텐셜이 엔진의 `info["eng"]` (같은 상태의 `look_batch`) 를 다시 쓴 값이, 보상 쪽에서
    새로 잰 값과 **비트까지** 같은가 -- 판 경계(시간초과 · 격추)를 여러 번 넘긴다."""
    v = GpuVec(n, device=device, opponent="ace", t_max=3.0, seed=4, graph="off", log_envs=0,
               replay_env=None, bootstrap=True, obs_version=2)
    v.reset(seed=4)
    rw = v.rw
    orig = rw.step
    bad, calls, used = [0], [0], [0]

    def spy(S, health, track, outcome, raw=False, eng=None):
        used[0] += int(eng is not None)
        t1, _h1, pg1, pe1 = rw.raw_terms(S, health, outcome, eng)
        t0, _h0, pg0, pe0 = rw.raw_terms(S, health, outcome, None)
        bad[0] += sum(int(not torch.equal(t0[k], t1[k])) for k in t0)
        bad[0] += int(not torch.equal(pg0, pg1)) + int(not torch.equal(pe0, pe1))
        calls[0] += 1
        return orig(S, health, track, outcome, raw=raw, eng=eng)
    rw.step = spy
    g = torch.Generator(device=device).manual_seed(1)
    edges = 0
    for _ in range(steps):
        _o, _r, d, _x = v.step(torch.randint(0, 9, (n,), device=device, generator=g))
        edges += int(d.sum())
    ok = bad[0] == 0 and used[0] == calls[0] == steps and edges > 0
    print(f"보상 기하 재사용 -- {steps} 스텝 x {n} 판, 판 경계 {edges}: 엔진 기하를 쓴 보상과 다시 잰 보상 "
          f"불일치 {bad[0]}   {'통과' if ok else '실패'}")
    return int(not ok)


def _check_priv(device: str = "cuda", n: int = 256, steps: int = 120,
                obs_version: int = 2) -> int:
    """v2 가치망 특권 18 칸이 **참값**인가 -- 그래프 안의 ace, 그래프 밖, 자가대전 좌석.

    명령 이력은 그 스텝에 상대가 실제로 낸 원시 델타를 따로 받아 적어 대조하고
    (판이 끝나면 0), 목표 오차는 엔진 `dyn.tg` 를 직접 읽어 다시 잰 값과 댄다.
    `t_max` 4 초로 판 경계를 여러 번 밟는다.
    """
    bad = 0
    g = torch.Generator(device=device).manual_seed(5)

    class _Rand:
        def __call__(self, x, deterministic=False):
            return (torch.randint(0, 9, (x.shape[0],), device=x.device, generator=g),
                    None)

    for opp, graph in (("ace", "off"), ("ace", "full"), ("self", "off")):
        if graph == "full" and device != "cuda":
            continue
        v = GpuVec(n, device=device, opponent=opp, t_max=4.0, seed=3, graph=graph,
                   log_envs=0, replay_env=None, bootstrap=True, obs_version=obs_version)
        if opp == "self":
            v.set_opponents([_Rand()])
        v.reset(seed=3)
        d = v.dim
        ref = torch.zeros(n, 5, 3, device=v.device, dtype=v.dtype)
        e_h = e_t = 0.0
        edges = nz = 0
        for _ in range(steps):
            fd = C.ace_deltas(v.eng.S)[:, 1].clone() if opp == "ace" else None
            a = torch.randint(0, 9, (n,), device=v.device, generator=g)
            _, _, done, _ = v.step(a)
            if fd is None:
                fd = v._foe_del_in.clone()
            ref = torch.cat(((fd / v._cmd_scale).unsqueeze(1), ref[:, :-1]), 1)
            ref = ref * (~done).to(ref.dtype)[:, None, None]
            got = v.stack[:, d:d + 15].reshape(n, 5, 3)
            e_h = max(e_h, float((got - ref).abs().max()))
            psi_c, v_c, a_c, kv, ka = v._tgt
            o = v.eng.S[:, 1]
            want = torch.tanh(torch.stack((
                torch.remainder(psi_c - o[:, 5] + math.pi, 2 * math.pi) - math.pi,
                v_c * kv - o[:, 6:9].norm(dim=-1) / 0.514444,
                a_c * ka - o[:, 2] / 0.3048), -1)
                / torch.tensor((math.pi / 6, 20.0, 1000.0), device=v.device))
            e_t = max(e_t, float((v.stack[:, d + 15:d + 18] - want).abs().max()))
            edges += int(done.sum())
            nz += int((ref.abs().sum((1, 2)) > 0).sum())
        # 목표 오차는 학습자 스택에서 **fp16 으로 반올림된** 값이다 (`_push`) -- 1 에 가까운
        # tanh 값에서 fp16 한 칸이 4.9e-4 다.  명령 이력은 격자값/눈금이라 fp16 에서도 정확하다.
        ok = e_h == 0.0 and e_t < 1e-3 and edges > 0 and nz > 0
        bad += int(not ok)
        print(f"특권 입력 참값 (v{obs_version}, 상대 {opp}, graph={graph}) -- 명령 이력 최대오차 "
              f"{e_h:.3e}, 목표 오차 최대오차 {e_t:.3e}, 판 경계 {edges}, "
              f"이력이 찬 판·스텝 {nz}   {'통과' if ok else '실패'}")
    return bad


if __name__ == "__main__":
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    fails = _check_stack_convention()
    for _v in (1, 2, 3):
        fails += _check_episode_boundary(dev, graph="off", obs_version=_v)
        fails += _check_episode_boundary(dev, graph="full", obs_version=_v)
        fails += _check_graph_matches_eager(dev, obs_version=_v)
    for _v in (2, 3):
        fails += _check_priv(dev, obs_version=_v)
        fails += _check_obs_direct(dev, obs_version=_v)
    fails += _check_reward_geom(dev)
    print("=== 통과 ===" if not fails else f"=== 실패 {fails} 건 ===")
    raise SystemExit(fails)
