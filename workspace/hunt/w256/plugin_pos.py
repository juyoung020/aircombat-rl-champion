"""본학습 w128 보상 플러그인 (11-19 이어받기부터): 위치 싸움 + 선회율 우위 활용.  가중치 파일 plugin: 1.0.

사용자 결정 (11-19): "선회율 높을 때 치면서 나는 안 맞을 각으로", "제대로 된 리워드로 이어서".
궤적 근거: 검증 상대전 무승부 · 판정패는 정면 · 근접 교차에서 맞교환 뒤 같은 최고 속도 꼬리 추격(못 따라잡음)이거나,
체력이 앞선 채 근접 교차에서 등을 보여 역전당한 판이었다.

  무승부 벌점      결판 안 난 판(체력 같은 시간초과 · 동시 격추)  -0.5            (plugin_win 그대로)
  사각 사격 가점   1.5 km 안, 상대 ATA > 45 도일 때 넣은 피해 x 0.2         (plugin_win 그대로)
  위치 우위        내 원뿔에만 상대가 있으면 +W_POS x (1 + 선회율 우위 w),
                   상대 원뿔에만 내가 있으면 -W_POS, 둘 다 / 둘 다 아니면 0   (스텝마다)
  앞서면 지키기    내 체력이 앞선 채 상대 원뿔 안이면 -W_GUARD                (스텝마다)
  선착 조준 셰이핑 잠재 함수 Phi = K_AIM x [거리 <= 4 km] x tanh((T_상대 - T_나) / 2 초),  r += gamma Phi' - Phi
                   T = (기수각 - 30 도) / 최대 선회율  -- 원뿔 밖이면 넣기까지 걸리는 초, 안이면 경계까지 여유(음수).
                   (11-19 사용자 "선회율 높을 때 치면서 나는 안 맞을 각으로", "제곱 말고 더 좋은 함수" -> 누가 먼저 조준하나)
                   잠재 함수 꼴이라 최적 정책(승패)을 바꾸지 않고 방향만 잡는다.  판 끝(결판)에선 Phi' = 0.
  위협 회피 하강   상대가 나를 겨누는 동안 고도를 내리면 스텝마다 + W_DIVE x 위협 x (이번 스텝 내려간 ft), 올라올 땐 0.
                   위협 = clamp(1 - 상대 ATA / 60 도, 0, 1) x [거리 <= 3 km]  -- 꼬리 잡힘이든 정면 교차든 상대 기수가 나를 향하면.
                   19,100 ft 아래에선 0 (실격선 1,000 ft 앞에서 멈춤, 굴러 떨어지면 실격 패).  300 ft 를 다 위협 속에서 내리면 약 +0.1.
                   (11-19 사용자 "그림자 다이브 -- 꼬리 잡혔을 때만이 아니라 정면전 회피에도 쓴다", docs/대회_관전_통찰.md 실측:
                    1.5 초 주기 +-30 도 반전 + 가속이면 300~400 ft 통제 하강.)  빠져나간 뒤 역으로 겨누는 건 선착 조준 · 위치 우위 항이 준다.
  위치 우위의 선회율 배수 w = clamp((내 최대 선회율 - 상대) / 0.05 rad/s, 0, 1).
  최대 선회율 = g sqrt(n_max^2 - 1) / v, n_max = autopilot.NMaxTable(속도, 고도) (팀 C energy 와 같은 계산).

크기 (판 2,400 스텝, 승패 ±1):  위치 우위는 한쪽 원뿔 상태가 길어야 수 초(곧 격추)라 판당 약 ±0.1 ~ 0.3,
선착 조준 셰이핑은 망원합이라 판당 최대 약 ±K_AIM.  전부 승패보다 작다.
상태: (직전 Phi, 직전 고도) (판마다 reset 으로 0).  텐서 연산 · 제자리 갱신만 (CUDA 그래프 안전).
"""
import math
import torch

MUTUAL = 3
TIMEOUT = 4
W_DRAW = 0.5
W_BLIND = 0.2
BLIND = math.radians(45.0)
RANGE_M = 1500.0
W_POS = 2e-3
W_GUARD = 2e-3
K_AIM = 0.3
AIM_TAU = 2.0
W_DIVE = 3e-4
ALT_REF_FT = 20000.0
DIVE_FLOOR_FT = 19100.0
THREAT_DEG = math.radians(60.0)
THREAT_M = 3000.0
CONE = math.radians(30.0)
NEAR_M = 4000.0
TR_SCALE = 0.05
GAMMA = None
_NMAX = None
KT = 0.514444


def init(n, device, dtype):
    global _NMAX, GAMMA
    import autopilot
    import my_network as N
    _NMAX = autopilot.NMaxTable(device, dtype)
    GAMMA = float(N.GAMMA)
    return torch.zeros(n, 2, device=device, dtype=dtype)     # [직전 Phi, 직전 고도 ft]


def reset(state, keep):
    state.mul_(keep.unsqueeze(-1))


def terms(ctx):
    z = ctx.zero
    one = torch.ones_like(z)
    hp = ctx.hp.to(z.dtype)
    oc = ctx.outcome
    ended = (oc != 0)
    # 무승부 벌점 · 사각 사격 가점 (plugin_win)
    r_draw = -W_DRAW * ((oc == MUTUAL) | (oc == TIMEOUT)).to(z.dtype)
    dmg = (ctx.prev_opp_h - ctx.h[:, 1]).clamp(min=0.0) * hp
    blind = ((ctx.eng["ata"][:, 1] > BLIND) & (ctx.eng["r"][:, 0] <= RANGE_M)).to(z.dtype)
    r_blind = W_BLIND * dmg * blind
    # 선회율 우위 w (0 ~ 1)
    v = torch.sqrt((ctx.S[:, :, 6:9] ** 2).sum(-1)).clamp_min(1.0)
    nm = _NMAX((v / KT).reshape(-1), (ctx.S[:, :, 2] / 0.3048).reshape(-1)).reshape(-1, 2)
    om = 9.80665 * torch.sqrt((nm * nm - 1.0).clamp_min(0.0)) / v
    w = ((om[:, 0] - om[:, 1]) / TR_SCALE).clamp(0.0, 1.0)
    # 위치 우위 · 앞서면 지키기
    mine = ctx.eng["in_wez"][:, 0]
    his = ctx.eng["in_wez"][:, 1]
    r_pos = W_POS * (torch.where(mine & ~his, one + w, z) - torch.where(his & ~mine, one, z)) * hp
    ahead = (ctx.h[:, 0] > ctx.h[:, 1]).to(z.dtype)
    r_guard = -W_GUARD * ahead * his.to(z.dtype) * hp
    # 선착 조준 셰이핑 (잠재 함수): 원뿔에 넣기까지 걸리는 시간 차
    near = (ctx.eng["r"][:, 0] <= NEAR_M).to(z.dtype)
    # 원뿔 밖: 원뿔에 넣기까지 걸리는 초 (+), 원뿔 안: 경계까지 남은 여유 초 (-).  (11-19 이터 11,0xx 부터 음수 허용 --
    # headon 전 궤적: 둘 다 원뿔 안에서 상대는 2~8 도, 나는 20 도 언저리로 겨누다 거리 300 m 에서 나만 원뿔 밖으로 밀려 판정패.
    # 원뿔 안에서 0 으로 멈추면 정확히 겨눌 이유가 없었다.)
    t_aim = (ctx.eng["ata"] - CONE) / om.clamp(min=1e-3)
    phi = near * K_AIM * torch.tanh((t_aim[:, 1] - t_aim[:, 0]) / AIM_TAU)
    phi_next = torch.where(ended, z, phi)
    r_ang = (GAMMA * phi_next - ctx.state[:, 0]) * hp
    # 위협 회피 하강
    alt = ctx.S[:, 0, 2] / 0.3048
    threat = (1.0 - ctx.eng["ata"][:, 1] / THREAT_DEG).clamp(0.0, 1.0) * (ctx.eng["r"][:, 0] <= THREAT_M).to(z.dtype)
    down = (ctx.state[:, 1] - alt).clamp(min=0.0) * (alt >= DIVE_FLOOR_FT).to(z.dtype)
    r_dive = W_DIVE * threat * down * hp
    ctx.state[:, 0].copy_(phi_next)
    ctx.state[:, 1].copy_(alt)
    return r_draw + r_blind + r_pos + r_guard + r_ang + r_dive
