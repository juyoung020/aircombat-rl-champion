"""본학습 x512 (관측 판 8) 보상 플러그인.  가중치 파일 plugin: 1.0.  (11-19 사용자 "추천안대로 넣어줘")

서브에이전트 분석 (w256 · h1_2147 결정론 40 판, 학습 3,000 판, docs/대회_관전_통찰.md) 근거:
  - 첫 교차에서 아래에 있는 쪽이 이긴다 (h1_2147 이 335~620 ft 아래로 들어간 10 판 8 승, w256 은 고도차 +-40 ft 16 판 0 승).
  - 교차 끝 리드각이 39~60 도로 벌어져 우리만 원뿔 밖 -- 선착 조준을 기수각으로 재서 못 잡았다.
  - 교차 뒤 꼬리에서 20~100 kt 느리게 55~80 초, 체력이 뒤져도 다시 안 붙는다.
  - 위협 회피 하강은 3 km 안(교차 2.7 초 전)에서만 켜져 교차 전에 고도차를 못 만들었다 -> 뺐다.

  무승부 벌점      결판 안 난 판 -0.5                                                         (그대로)
  사각 사격 가점   1.5 km 안, 상대 ATA > 45 도일 때 넣은 피해 x 0.2                            (그대로)
  위치 우위        내 원뿔에만 상대 +W_POS, 상대 원뿔에만 나 -W_POS (스텝마다).  선회율 배수는 뺐다 (느리게 나는 데 점수가 갔다).
  앞서면 지키기    체력 앞선 채 상대 원뿔 안 -W_GUARD                                          (그대로)
  잠재 함수 Phi = 셋의 합,  r += gamma Phi' - Phi  (판 끝 Phi' = 0 -- 승패 목표는 안 바뀐다)
    (1) 선착 조준  0.3 x [4 km 안] x tanh((T_상대 - T_나) / 2 초)
        T = (각 - 30 도) / 최대 선회율,  각 = 기수각 + s (리드각 - 기수각),  s = clamp((2,500 m - 거리) / 1,000 m, 0, 1)
        -- 1.5 km 안은 사격 판정 그대로 리드각, 2.5 km 밖은 기수각, 사이는 섞는다 (경계에서 점수 벌이 방지).
    (2) 아래로 들어가기  0.2 x [8 km 안] x 안전 x clamp(상대 - 나 고도차 / 150 m, 0, 1)
        안전 = clamp((내 고도 - 19,100 ft) / 200 ft, 0, 1)  -- 실격선 근처에선 0.
    (3) 다시 붙기  0.4 x [내 체력 <= 상대 + 0.02] x clamp((8,000 m - 거리) / 6,500 m, 0, 1)   (11-20: 0.15 / 6 km 에서 키움)
  후반 동점 압박 (상태 감점, 11-20)  50 초 뒤 내 체력이 앞서지 않으면 스텝마다 -5e-4 (판당 최대 -0.7).  (처음 60 초 / -3e-4)
        근거 (이터 20,900 궤적): 검증 상대 무승부는 전부 첫 정면 교차에서 서로 원뿔 2.4 초씩 똑같이 맞교환 (체력 0.52/0.52 등),
        교차 뒤 3 km 안 시간이 거의 없고 후반엔 50~80 kt 더 빠른데도 다시 안 붙었다.  한 대만 더 맞히면 판정승인데 안 했다.
최대 선회율 = g sqrt(n_max^2 - 1) / v, n_max = autopilot.NMaxTable(속도, 고도).
상태: (직전 Phi, 판 경과 스텝) (판마다 reset 으로 0).  텐서 연산 · 제자리 갱신만 (CUDA 그래프 안전).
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
CONE = math.radians(30.0)
NEAR_M = 4000.0
LEAD_IN_M, LEAD_BLEND_M = 2500.0, 1000.0
K_LOW, LOW_NEAR_M, LOW_REF_M = 0.2, 8000.0, 150.0          # 11-21 c512 11,6xx: 0.4 기각 (headon 0:9 -> 0:33, 과거 41:31 -> 27:44) -- 되돌림
SAFE_LO_FT, SAFE_SPAN_FT = 19200.0, 200.0     # 11-21 x512 60,6xx 과감하게 (사용자 "실격선에 닿아도 된다, 무리를 해야"): 19,400 / 300 -> 19,200 / 200.  옛: 19,400 / 300     # 11-20 21:20: 19,100 / 200 -> 19,400 / 300 (아래 보상이 19,700 에서 줄기 시작, 19,400 에서 0)
W_FLOOR, FLOOR_FT, FLOOR_SPAN_FT = 3e-3, 19150.0, 150.0   # 11-21 60,6xx 과감하게: 예측 19,150 아래부터 감점, 19,000 에서 최대 -3e-3 (실격 자체는 엔진이 패로 처리).  옛: 2e-3 / 19,400 / 400   # 11-20 21:20: 19,400 ft 아래면 스텝마다 -2e-3 x clamp((19,400 - 고도) / 400) -- CPU 검증 60 판 중 실격패 2 (8 패 중 2), 최저 19,200 아래 30 판
K_RE, RE_FAR_M, RE_SPAN_M, RE_EDGE = 0.4, 8000.0, 6500.0, 0.02
#: 슬라이스 (11-20 21:50, 사용자 "슬라이스를 훨씬 더 잘 써야겠네"): 3 km 안 · 내 기수각 > 30 도 (꺾어야 할 때) 에
#: 실제 수평 선회율이 수평 선회 한계 (n_max 표) 를 넘은 비율만큼 스텝마다 +W_SLICE x clamp(초과 / 한계, 0, 1).
#: 실측 (it48,000 vs turnfight): 우리 최대 16.4 deg/s = 하강 -70 ft/s 에서 7.0 g (수평 한계 6.3 g, 13.7 deg/s), turnfight 는 수평 13.5.
W_SLICE, SLICE_NEAR_M = 5e-3, 3000.0        # 11-21 x512 58,6xx: 3e-3 -> 5e-3, 대신 3 초 뒤 예측 고도로 잠근다 (아래 PRED_*)
#: 예측 고도 잠금 (11-21 서브에이전트 추천 2): 슬라이스 보상 · 바닥 감점을 지금 고도가 아니라 3 초 뒤 예측 고도
#: (하강 중일 때만 vz x 3 초) 로 본다.  CPU 16 판 중 실격패 1 (최저 18,993 ft) · 6 판 최저 19,050~19,150 ft --
#: 슬라이스 +3e-3 이 19,100 ft 바닥 감점 -1.5e-3 보다 커서 실격선 바로 위에서도 내려가며 꺾는 게 이득이었다.
PRED_S, PRED_LO_FT, PRED_SPAN_FT = 3.0, 19150.0, 200.0   # 11-21 60,6xx 과감하게: 슬라이스 · 다이브 보상이 예측 19,350 까지 전부, 19,150 에서 0.  옛: 19,500 / 300
#: 그림자 다이브 (11-21, 사용자 "그림자 다이브도 써야"): 꼬리를 잡혔을 때 (상대가 4 km 안 뒤쪽에서 나를 45 도 안으로
#: 겨눔, 내 ATA > 90 도) 내려가는 만큼 +W_DIVE x clamp(-vz/70 ft/s, 0, 1) x 예측 고도 안전 (safe_p).  그렇게 내려간 뒤
#: 10 초 안에 역전 (내 ATA < 45 도 · 상대 ATA > 90 도 · 3 km 안) 하면 한 번 +W_REV.  출발 일부를 꼬리 배치로
#: (`AIRCOMBAT_TAIL_START_P`, gpu/combat.py) 해서 이 상황을 자주 만든다.
W_DIVE, W_REV, DIVE_MEM_S = 2e-3, 0.2, 20.0
#: 꼬리 잡혔을 때만 주는 회피 보상 (11-21 사용자 "뒤에 잡혔을 때만 따로, 다이브든 선회든 어떻게든 회피해서 다시 공격
#: 자리를 잡되 딜이 안 박혀야 좋다"):
#:   잡힘      = 4 km 안 · 상대 ATA < 45 도 · 내 ATA > 90 도.  잡히는 순간 20 초 창을 열고 그때 체력을 적어 둔다.
#:   r_esc    창 안에서 상대 ATA 가 커진 만큼 (상대 조준에서 빠져나감, 방법 무관) +W_ESC x clamp(d상대ATA / 4.5 도, -1, 1)
#:            -- 다시 겨눠지면 같은 만큼 빠지므로 돌고 돌아 쌓을 수 없다.
#:   r_rev    창 안에서 역전 (내 ATA < 45 · 상대 ATA > 90 · 3 km 안) 하면 한 번 +W_REV x (1 - 창 동안 맞은 체력 / 0.25)
#:            -- 안 맞고 빠져나와 잡을수록 크고, 0.25 넘게 맞았으면 0.
W_ESC, REV_HIT_SPAN = 2e-3, 0.25
#: 수직 원뿔 빠지기 (11-22 사용자 "원뿔 안에 들어가서 쓱 밑으로 피하는 방법"): 2.5 km 안에서 상대 기수가 수평으로는
#: 나를 30 도 안에 넣는데 (|ata_signed| < 30) 3D 로는 30 도 밖 (기수 피치 + 고도차로 원뿔 아래로 빠짐) 이면 스텝마다 +W_VSH.
#: 피해 판정은 3D 기수각이라 이 자리는 맞지 않는다 -- 그림자 다이브의 결과 자체를 바로 준다.  예측 고도 안전 (safe_p) 을 곱한다.
W_VSH, VSH_NEAR_M = 3e-3, 2500.0
#: 조준 경주 (11-21 c512 13,100): 1.5 km 안에서 스텝마다 +W_LOCK x (내 조준 유지 - 상대 조준 유지), 둘 다 [0, 1 s] 로 자름.
#: headon 정면 교차가 서로 원뿔 2.5 초 대칭 맞교환 무승부 · 근소패 (2:25) -- 대칭이면 0, 먼저 잠그거나 상대 잠금을 끊으면 +.
W_LOCK, LOCK_NEAR_M = 2e-3, 1500.0              # 11-21 c512 22,000: 5e-3 기각 (headon 0:32 -> 0:33~38, 효과 없음) -- 되돌림
#: 근접 조준 유지 (11-21 c512 23,500): 1.5 km 안에서 스텝마다 -W_TRK x clamp(리드각 / 30 도, 0, 1.5).
#: headon 궤적: 23.05 초 동시에 WEZ 진입 후 거리 1,224 -> 538 m 동안 우리 리드각 9.6 -> 29.4 도 (상대 2~4 도 유지) -> 0.75 초 먼저 이탈, 체력 0.49 / 0.75.
W_TRK, TRK_NEAR_M = 0.0, 1500.0          # 11-21 c512 25,600: 5e-3 기각 (headon 첫 두 구간만 패 43 -> 11 -> 3, 다시 22~32; 검증 승 49 -> 25, aggro 43:5 -> 17:22) -- 끔
W_LATE, LATE_S = 3e-4, 60.0                                           # 11-21 x512 65,0xx: 서브에이전트 추천 1 -- 옛 최고 구간 꼴로 (5e-4 / 50 초 / 3 km 밖 -> 3e-4 / 60 초 / 거리 무관).  energy 무승부 = 30~60 초에 너무 빨리 쫓음
LATE_FAR_M = 3000.0                                                   # 11-21: 후반 압박은 이 거리 밖에서만
#: 꼬리 잡기 (11-27 사용자 "처음 싸움을 회피하게, 상대 꼬리를 잡으려 하게"):
#:   tail  4 km 안 · 내 ATA < 45 도 · 상대 ATA > 120 도 (상대 뒤 6 시) 면 스텝마다 +W_TAIL
#:   ho    판 처음 HO_S 초 동안 서로 원뿔 안 (정면 맞교환) 이면 스텝마다 -W_HO, 그 동안 맞은 피해 x K_HO_DMG 추가 감점
W_TAIL, TAIL_NEAR_M, TAIL_OP = 3e-3, 4000.0, math.radians(120.0)
W_HO, HO_S, K_HO_DMG = 4e-3, 40.0, 0.5
#:   tailed  (11-28 사용자 "꼬리 잡히면 벌점") 4 km 안 · 상대 ATA < 45 도 · 내 ATA > 120 도 (상대가 내 6 시) 면 스텝마다 -W_TAILED
W_TAILED = 3e-3
GAMMA = None
_NMAX = None
#: 항별 배수 (11-27 k66 목표 조정기: "리워드도 효과 없는 거 알아서 빼고 넣고") -- plugin_mul.json {항: 배수} 를
#: 롤아웃 경계에서 `refresh()` 가 읽어 장치 텐서에 제자리로 넣는다 (CUDA 그래프는 이 텐서를 읽는다).
MUL_NAMES = ("draw", "blind", "pos", "guard", "aim", "low", "re", "late", "floor", "slice", "lock", "dive", "esc", "rev", "vsh", "tail", "ho", "tailed")
MUL_FILE = __import__("pathlib").Path(__file__).with_name("plugin_mul.json")
_MUL = None
_MUL_STAMP = None


def refresh():
    global _MUL_STAMP
    import json
    if _MUL is None:
        return []
    try:
        st = MUL_FILE.stat(); stamp = (st.st_size, st.st_mtime_ns)
    except OSError:
        stamp = None
    if stamp == _MUL_STAMP:
        return []
    _MUL_STAMP = stamp
    d = json.loads(MUL_FILE.read_text(encoding="utf-8")) if stamp else {}
    new = [float(d.get(k, 1.0)) for k in MUL_NAMES]
    old = _MUL.tolist()
    _MUL.copy_(torch.tensor(new, dtype=_MUL.dtype))
    return [f"plugin.{k} {a:g}->{b:g}" for k, a, b in zip(MUL_NAMES, old, new) if a != b]
KT = 0.514444


def init(n, device, dtype):
    global _NMAX, GAMMA
    import autopilot
    import my_network as N
    _NMAX = autopilot.NMaxTable(device, dtype)
    GAMMA = float(N.GAMMA)
    global _MUL, _MUL_STAMP
    if _MUL is None or _MUL.device.type != torch.device(device).type:
        _MUL = torch.ones(len(MUL_NAMES), device=device, dtype=dtype); _MUL_STAMP = None
        refresh()
    return torch.zeros(n, 6, device=device, dtype=dtype)     # [직전 Phi, 판 경과 스텝, 직전 진행 방위 rad, 회피 창 스텝, 잡힐 때 내 체력, 직전 상대 ATA]


def reset(state, keep):
    state.mul_(keep.unsqueeze(-1))


def terms(ctx):
    z = ctx.zero
    one = torch.ones_like(z)
    hp = ctx.hp.to(z.dtype)
    oc = ctx.outcome
    ended = (oc != 0)
    eng = ctx.eng
    r = eng["r"][:, 0]
    # 무승부 벌점 · 사각 사격 가점
    r_draw = -W_DRAW * ((oc == MUTUAL) | (oc == TIMEOUT)).to(z.dtype)
    dmg = (ctx.prev_opp_h - ctx.h[:, 1]).clamp(min=0.0) * hp
    blind = ((eng["ata"][:, 1] > BLIND) & (r <= RANGE_M)).to(z.dtype)
    r_blind = W_BLIND * dmg * blind
    # 위치 우위 · 앞서면 지키기
    mine, his = eng["in_wez"][:, 0], eng["in_wez"][:, 1]
    r_pos = W_POS * (torch.where(mine & ~his, one, z) - torch.where(his & ~mine, one, z)) * hp
    ahead = (ctx.h[:, 0] > ctx.h[:, 1]).to(z.dtype)
    r_guard = -W_GUARD * ahead * his.to(z.dtype) * hp
    # 최대 선회율 · 속도
    v = torch.sqrt((ctx.S[:, :, 6:9] ** 2).sum(-1)).clamp_min(1.0)                  # (B, 2) m/s
    alt_ft = ctx.S[:, :, 2] / 0.3048
    nm = _NMAX((v / KT).reshape(-1), alt_ft.reshape(-1)).reshape(-1, 2)
    om = 9.80665 * torch.sqrt((nm * nm - 1.0).clamp_min(0.0)) / v
    # (1) 선착 조준 -- 1.5 km 안은 리드각
    s = ((LEAD_IN_M - eng["r"]) / LEAD_BLEND_M).clamp(0.0, 1.0)                      # (B, 2)
    ang = eng["ata"] + s * (eng["ata_lead"] - eng["ata"])
    t_aim = (ang - CONE) / om.clamp(min=1e-3)
    M = {k: _MUL[i] for i, k in enumerate(MUL_NAMES)}
    phi = M["aim"] * K_AIM * (r <= NEAR_M).to(z.dtype) * torch.tanh((t_aim[:, 1] - t_aim[:, 0]) / AIM_TAU)
    # (2) 아래로 들어가기
    dz = ctx.S[:, 1, 2] - ctx.S[:, 0, 2]
    safe = ((alt_ft[:, 0] - SAFE_LO_FT) / SAFE_SPAN_FT).clamp(0.0, 1.0)
    phi = phi + M["low"] * K_LOW * (r <= LOW_NEAR_M).to(z.dtype) * safe * (dz / LOW_REF_M).clamp(0.0, 1.0)
    vz_ft = ctx.S[:, 0, 8] / 0.3048
    alt_p = alt_ft[:, 0] + PRED_S * vz_ft.clamp(max=0.0)                             # 3 초 뒤 예측 고도 (내려갈 때만)
    safe_p = ((alt_p - PRED_LO_FT) / PRED_SPAN_FT).clamp(0.0, 1.0)
    r_floor = -W_FLOOR * ((FLOOR_FT - alt_p) / FLOOR_SPAN_FT).clamp(0.0, 1.0) * hp
    # 슬라이스 -- 실제 수평 선회율 (진행 방위 변화) 이 수평 한계를 넘은 만큼
    hd = torch.atan2(ctx.S[:, 0, 6], ctx.S[:, 0, 7])
    w_act = torch.remainder(hd - ctx.state[:, 2] + math.pi, 2.0 * math.pi).sub(math.pi).abs() * 20.0
    excess = ((w_act - om[:, 0]) / om[:, 0].clamp(min=1e-3)).clamp(0.0, 1.0)
    turn = (r <= SLICE_NEAR_M) & (eng["ata"][:, 0] > CONE) & (ctx.state[:, 1] >= 1.0)
    r_slice = W_SLICE * excess * turn.to(z.dtype) * safe_p * hp
    # 그림자 다이브
    a_me, a_op = eng["ata"][:, 0], eng["ata"][:, 1]
    chased = (r <= 4000.0) & (a_op < math.pi / 4) & (a_me > math.pi / 2)
    sink = (-vz_ft / 70.0).clamp(0.0, 1.0)
    r_dive = W_DIVE * chased.to(z.dtype) * sink * safe_p * hp
    mem0 = ctx.state[:, 3]
    start = chased & (mem0 <= 0)
    h0 = torch.where(start, ctx.h[:, 0], ctx.state[:, 4])
    mem = torch.where(chased, torch.full_like(z, DIVE_MEM_S * 20.0), (mem0 - 1.0).clamp(min=0.0))
    win = (mem0 > 0) | chased
    d_op = (a_op - ctx.state[:, 5]) / math.radians(4.5)
    r_esc = W_ESC * win.to(z.dtype) * (mem0 > 0).to(z.dtype) * d_op.clamp(-1.0, 1.0) * hp
    rev = win & (r <= 3000.0) & (a_me < math.pi / 4) & (a_op > math.pi / 2)
    keep_h = (1.0 - (h0 - ctx.h[:, 0]).clamp(min=0.0) / REV_HIT_SPAN).clamp(0.0, 1.0)
    r_rev = W_REV * rev.to(z.dtype) * keep_h * hp
    los_op = torch.atan2(ctx.S[:, 0, 0] - ctx.S[:, 1, 0], ctx.S[:, 0, 1] - ctx.S[:, 1, 1])     # 상대 -> 나 수평 방위
    h_op = torch.remainder(los_op - ctx.S[:, 1, 5] + math.pi, 2.0 * math.pi).sub(math.pi).abs()  # 상대 수평 기수각
    vsh = (r <= VSH_NEAR_M) & (h_op < CONE) & (a_op > CONE) & (alt_ft[:, 0] < alt_ft[:, 1])
    r_vsh = W_VSH * vsh.to(z.dtype) * safe_p * hp
    ctx.state[:, 3].copy_(torch.where(rev | ended, z, mem))
    ctx.state[:, 4].copy_(h0)
    ctx.state[:, 5].copy_(a_op)
    ctx.state[:, 2].copy_(hd)
    # (3) 다시 붙기 (뒤지거나 같을 때)
    need = (ctx.h[:, 0] <= ctx.h[:, 1] + RE_EDGE).to(z.dtype)
    phi = phi + M["re"] * K_RE * need * ((RE_FAR_M - r) / RE_SPAN_M).clamp(0.0, 1.0)
    phi_next = torch.where(ended, z, phi)
    r_phi = (GAMMA * phi_next - ctx.state[:, 0]) * hp
    ctx.state[:, 0].copy_(phi_next)
    # 후반 동점 압박
    # 11-21 c512: 3 km 밖에 있을 때만 (전에는 거리 무관 -- 붙어 싸워도 피해도 감점이 같아, 3.2~3.9 km 에서 나란히
    # 최고 속도로 날다 체력 1.00 무승부 (turtle 50 판 중 48) 를 배웠다)
    late = (ctx.state[:, 1] >= LATE_S * 20.0) & (ctx.h[:, 0] <= ctx.h[:, 1])          # 11-21 65,0xx: 거리 조건 뺌 (옛 최고 구간 꼴)
    r_late = -W_LATE * late.to(z.dtype) * hp
    ctx.state[:, 1].add_(1.0)
    lead = eng["ata_lead"][:, 0]
    r_trk = -W_TRK * (lead / CONE).clamp(0.0, 1.5) * (r <= TRK_NEAR_M).to(z.dtype) * hp
    r_lock = z
    if getattr(ctx, "track", None) is not None:
        trk = ctx.track.to(z.dtype).clamp(0.0, 1.0)
        r_lock = W_LOCK * (trk[:, 0] - trk[:, 1]) * (r <= LOCK_NEAR_M).to(z.dtype) * hp
    a_me2, a_op2 = eng["ata"][:, 0], eng["ata"][:, 1]
    r_tail = W_TAIL * ((r <= TAIL_NEAR_M) & (a_me2 < math.pi / 4) & (a_op2 > TAIL_OP)).to(z.dtype) * hp
    r_tailed = -W_TAILED * ((r <= TAIL_NEAR_M) & (a_op2 < math.pi / 4) & (a_me2 > TAIL_OP)).to(z.dtype) * hp
    early = (ctx.state[:, 1] < HO_S * 20.0).to(z.dtype)
    taken = (ctx.prev_own_h - ctx.h[:, 0]).clamp(min=0.0) * hp
    r_ho = -early * (W_HO * (mine & his).to(z.dtype) * hp + K_HO_DMG * taken)
    return (M["tailed"] * r_tailed + M["tail"] * r_tail + M["ho"] * r_ho + M["draw"] * r_draw + M["blind"] * r_blind + M["pos"] * r_pos + M["guard"] * r_guard + r_phi + M["late"] * r_late
            + M["floor"] * r_floor + M["slice"] * r_slice + M["lock"] * r_lock + r_trk + M["dive"] * r_dive + M["esc"] * r_esc
            + M["rev"] * r_rev + M["vsh"] * r_vsh)
