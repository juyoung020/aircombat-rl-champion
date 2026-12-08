"""룰베이스 BT v5 (2026-12-02) -- 새 대회 규칙(5판 고정 대진 · 조준x후방 기총 · 고도 띠 · 30초 도주) 맞춤 조종사.

학습된 가중치나 외부 표 없이 교전 기하(`info`)만으로 `(d_heading, d_speed, d_alt)` 를 낸다 (`d_alt = 0.0`).
같은 수식 · 같은 상수로 GPU 배치판 (`gpu/script_bots.py` 의 `BatchBT5`) 이 그대로 돌아간다.

    import my_bt5                                   # `aircombat_gym.wvr.baselines.BY_NAME` 에 "bt5" 등록
    python student/gpu/bt5_verify.py                # CPU <-> GPU 단계별 대조 + CUDA 그래프 대조

행동 트리 (위에서부터, 먼저 맞는 가지):

    0. 안전 (경계 · 도주 방지 · 고도 띠)
       - 경기장 경계 5 km 안이면 중심으로 선회
       - 대회 도주 조건(r>3km, r_dot>0, ata>90, aa>90, 2초 유예)을 자체 계수해 14 초에 도달하면
         상대 쪽으로 강제 반전해 30 초 도주패를 원천 차단
       - d_alt = 0.0 으로 20,000 ft 고정 + 고도 띠(19,350 ~ 20,650 ft) 밖이면 기수 델타를 선형 감쇠
    1. 방어 브레이크 (DEFEND_BREAK) -- 추격당할 때 (chase swapped 등)
       - 꼬리 쪽 위협 시 한쪽 방향을 래치(+-180 도 떨림 방지)하고 최대 선회(+-30 도)
       - 근거리 고속 접근이면 감속(410 kt)해 오버슈트 유도, 그 외는 코너 속도(500 kt)로 30 도 콘 탈출 후 역습
    2. 6 시 안장 사격 (SADDLE_GUN) -- 새 기총 규칙(거리 감쇠 없음 · 후방 6.7 배) 극대화
       - 1,550 m 안 · 상대 후방(aa <= 75 도)이면 리드 조준 + 미분 감쇠로 조준 오차를 0 도 근처에 고정
       - 상대 속도와 거리(목표 900 m)에 맞춰 속도를 조절해 150 m 오버슈트도 1,500 m 이탈도 막고 1.0/s 로 격추
    3. 꼬리 추격 (TAIL_CHASE) -- chase 2 km 출발 해결
       - 1,550 ~ 5,500 m · 상대 후방이면 풀 스로틀(650 kt)로 1,500 m 사정권에 빠르게 진입
       - 상대가 급선회를 시작하면 코너 속도(500~540 kt)로 낮춰 선회 안쪽을 자름
    4. 오프셋 교차 (MERGE_OFFSET) -- head-on · abeam 10 km 출발
       - 정면 스냅샷(0.15/s)을 피하고 교차 전 선회 공간을 벌도록 한쪽으로 비껴 접근하다가,
         교차 직전(2.3 km) 코너 속도(500 kt)로 안쪽 리드 턴을 걸어 6 시를 선점
    5. 근접 선회전 (TURNFIGHT) -- 기본
       - 코너 속도(500 kt, 10.45 도/초) 리드 추격; 후방 +-150 도 밖이면 래치 방향으로 흔들림 없이 선회
"""
from __future__ import annotations

import math

# --- 환경 상수 (aircombat_gym 과 수동 동기) -----------------------------------------------------------------------------
MUZZLE_MS = 1050.0
KT_TO_MS = 0.514444
FT = 0.3048
ARENA_R_M = 50_000.0
DECISION_HZ = 20.0
DT = 1.0 / DECISION_HZ
D_HEADING_MAX = 30.0
D_SPEED_MAX = 20.0
WEZ_R_MIN = 150.0
WEZ_R_MAX = 1500.0
WEZ_ATA_DEG = 30.0
HOLD = 1e-3                    # 0.0 은 autopilot 의 이전 목표를 얼린다 -- 직진/속도 유지용 최소 델타
HOLD_V = 1e-3
DEG = 180.0 / math.pi
HALF_PI = 0.5 * math.pi

# --- 안전 가드 ----------------------------------------------------------------------------------------------------------
BOUND_MARGIN_M = 5000.0        # 경계까지 이 거리 안이면 중심으로 선회

# 대회 도주 규칙 (`templates/project_wvr/fleeing.py`) 자체 계수 + 조기 반전
FLEE_RANGE_M = 3000.0
FLEE_GRACE_S = 2.0
FLEE_TRIG_S = 14.0             # 30 초 한계 훨씬 전에 강제 반전 시작
FLEE_CLEAR_ATA_DEG = 75.0      # 이 각도 안으로 머리를 돌린 채
FLEE_CLEAR_S = 2.5             # 2.0 초 유예보다 길게 유지해 환경 도주 시계를 0 으로 초기화

# 고도 띠 가드 (20,000 +- 1,000 ft 실격 방지)
ALT_GUARD_LO = 19350.0
ALT_GUARD_FLOOR = 19150.0
ALT_GUARD_HI = 20650.0
ALT_GUARD_CEIL = 20850.0

# --- 1. 방어 브레이크 (DEFEND_BREAK) ------------------------------------------------------------------------------------
DEF_ENTER_R = 3200.0           # 추격 위협 진입 거리 [m]
DEF_ENTER_AA = 115.0           # 상대 기수가 나를 향함 (aa > 115 도 <=> 상대 ata < 65 도)
DEF_ENTER_ATA = 95.0           # 상대가 내 3-9 선 뒤쪽
DEF_WEZ_AA = 80.0              # 상대가 WEZ 안에 나를 넣었을 때 방어 발동 최소 aa [도]
DEF_EXIT_R = 3600.0
DEF_EXIT_AA = 95.0
DEF_EXIT_ATA = 80.0
DEF_CLEAR_AA = 80.0            # 이 아래로 aspect 를 꺾었으면 방어 해제 -> 선회전/추격
DEF_CLEAR_ATA = 70.0
DEF_CLEAR_R = 3800.0
DEF_MIN_S = 2.0                # 브레이크 최소 유지 시간 [s]
DEF_OVERSHOOT_R = 1450.0       # 이 거리 안에서 고속 접근 시 감속해 오버슈트 유도
DEF_OVERSHOOT_RDOT = -35.0
DEF_OVERSHOOT_AA = 125.0
V_DEF_KT = 500.0               # 기본 방어 선회 속도 (코너 속도)
V_DEF_BRAKE_KT = 410.0         # 오버슈트 유도 감속 속도
REAR_LATCH_DEG = 150.0         # 상대가 이 각도 뒤면 좌/우 선회 방향을 래치 (+-180 도 떨림 방지)
NEAR_180_DEG = 165.0           # 거의 정후방일 때 중심 쪽 우선 판단 문턱

# --- 2. 6 시 안장 사격 (SADDLE_GUN) -------------------------------------------------------------------------------------
SADDLE_R_MAX = 1550.0
SADDLE_AA_MAX = 75.0
SADDLE_ATA_MAX = 55.0
TRACK_GAIN = 2.4               # k_psi = 20 이라 2.4 면 오차 1 도 -> 뱅크 48 도, 떨림 없이 정밀 추적
TRACK_TAU = 0.12               # 리드 오차 미분 감쇠 [s]
SADDLE_R_TGT = 900.0           # 목표 사격 거리 [m] (거리 감쇠 없으므로 900 m 유지가 오버슈트 없이 최적)
SADDLE_K_R = 0.25              # 거리 오차 [m] -> 상대 대비 속도 보정 [kt/m]
SADDLE_BRAKE_R = 550.0         # 이 안 + 빠른 접근이면 풀 감속
SADDLE_BRAKE_RDOT = -25.0
SADDLE_PUSH_R = 1220.0         # 이 밖 + 벌어지려 하면 추월 가속
SADDLE_PUSH_RDOT = -12.0
SADDLE_PUSH_DV = 85.0
SADDLE_TURN_LEAD = 18.0        # 상대가 급선회 중이면 과속 방지
SADDLE_TURN_AA = 45.0
V_MIN_SADDLE_KT = 370.0
V_SADDLE_TURN_MAX = 520.0
V_SADDLE_MAX = 630.0

# --- 3. 꼬리 추격 (TAIL_CHASE) ------------------------------------------------------------------------------------------
CHASE_R_MAX = 5500.0
CHASE_AA_MAX = 65.0
CHASE_ATA_MAX = 65.0
CHASE_FAST_R = 2000.0          # 이 밖에서 직선 추격이면 풀 애프터버너
CHASE_TURN_AA = 40.0
CHASE_TURN_LEAD = 20.0
CHASE_CORNER_R = 2200.0
CHASE_CLOSE_DV = 95.0          # 1,550 m 진입 시 목표 초과 속도 [kt]
V_CHASE_KT = 650.0
V_CHASE_TURN_KT = 540.0
PURSUIT_GAIN = 3.5

# --- 4. 오프셋 교차 (MERGE_OFFSET) --------------------------------------------------------------------------------------
MERGE_LEAD_R = 2300.0          # 이 거리 안으로 들어오면 리드 턴(선회전) 진입
MERGE_R_MID = 4200.0
MERGE_R_FAR = 7500.0
MERGE_AA_MIN = 82.0            # 상대가 꼬리를 보이면 추격/선회전, 옆/정면이면 오프셋 교차
MERGE_UNLOCK_R = 6800.0
BETA_LEAD = 4.0                # 교차 직전 비낌 각도 [도]
BETA_MID = 28.0                # 중간 거리 횡변위 확보 [도]
BETA_FAR = 16.0                # 원거리 접근 비낌 [도]
MERGE_GAIN = 3.0
MERGE_SPEED_R = 4200.0
V_APPROACH_KT = 530.0          # 원거리 접근 속도
V_MERGE_KT = 500.0             # 교차 진입 속도 (코너 속도)

# --- 5. 근접 선회전 (TURNFIGHT) -----------------------------------------------------------------------------------------
V_CORNER_KT = 500.0            # JSBSim 실측 최고 선회율 속도 (10.45 도/초)
V_TIGHT_KT = 435.0             # 초근접 교차 반경 축소 속도
TIGHT_R = 850.0
TIGHT_ATA = 40.0
TIGHT_RDOT = -20.0
TURN_GAIN = 3.6
V_GAIN = 2.0                   # 속도 오차 [kt] -> d_speed 비례 이득 (10 kt 이상이면 +-20 포화)

# 모드 코드 (진단 · CPU/GPU 대조용)
M_BOUNDARY, M_FLEE, M_DEFEND, M_SADDLE, M_CHASE, M_MERGE, M_TURN = range(7)
MODE_NAMES = ("BOUNDARY", "FLEE", "DEFEND", "SADDLE", "CHASE", "MERGE", "TURN")


def _wrap(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _clip(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else hi if v > hi else v


def _or_hold(v: float, hold: float) -> float:
    return hold if v == 0.0 else v


def _interp2(x0: float, x1: float, y0: float, y1: float, x: float) -> float:
    if x <= x0:
        return y0
    if x >= x1:
        return y1
    return y0 + (y1 - y0) * ((x - x0) / (x1 - x0))


def _interp3(x0: float, x1: float, x2: float, y0: float, y1: float, y2: float, x: float) -> float:
    if x <= x0:
        return y0
    if x >= x2:
        return y2
    if x <= x1:
        return y0 + (y1 - y0) * ((x - x0) / (x1 - x0))
    return y1 + (y2 - y1) * ((x - x1) / (x2 - x1))


def _angle_to(dx: float, dy: float, dz: float, nx: float, ny: float, nz: float) -> float:
    r = math.sqrt(dx * dx + dy * dy + dz * dz)
    n = math.sqrt(nx * nx + ny * ny + nz * nz)
    if r < 1e-6 or n < 1e-6:
        return 0.0
    return math.acos(_clip((dx * nx + dy * ny + dz * nz) / (r * n), -1.0, 1.0))


def info_from_obs(obs) -> dict:
    """`info` 없이 39 채널 관측만 주어졌을 때 동일한 기하 딕셔너리를 복원한다."""
    mx, my, mh, mvx, mvy, mvz = (float(obs[i]) for i in range(6))
    mth, mpsi = float(obs[10]), float(obs[11])
    fx, fy, fh, fvx, fvy, fvz = (float(obs[15 + i]) for i in range(6))
    fth, fpsi = float(obs[25]), float(obs[26])

    dx, dy, dz = fx - mx, fy - my, fh - mh
    r = math.sqrt(dx * dx + dy * dy + dz * dz)
    if r < 1e-6:
        ata = aa = ata_signed = ata_lead = r_dot = 0.0
        lead_signed = _wrap(-mpsi)
        in_wez = opp_in_wez = False
    else:
        nx, ny, nz = math.sin(mpsi), math.cos(mpsi), math.sin(mth)
        fnx, fny, fnz = math.sin(fpsi), math.cos(fpsi), math.sin(fth)
        ata = _angle_to(dx, dy, dz, nx, ny, nz)
        aa = _angle_to(dx, dy, dz, fnx, fny, fnz)
        ata_signed = _wrap(math.atan2(dx, dy) - mpsi)
        rvx, rvy, rvz = fvx - mvx, fvy - mvy, fvz - mvz
        r_dot = (dx * rvx + dy * rvy + dz * rvz) / r
        tof = r / MUZZLE_MS
        ax, ay, az = dx + rvx * tof, dy + rvy * tof, dz + rvz * tof
        ata_lead = _angle_to(ax, ay, az, nx, ny, nz)
        lead_signed = _wrap(math.atan2(ax, ay) - mpsi)
        in_wez = (ata_lead * DEG <= WEZ_ATA_DEG) and (WEZ_R_MIN <= r <= WEZ_R_MAX)

        oax, oay, oaz = -dx - rvx * tof, -dy - rvy * tof, -dz - rvz * tof
        opp_ata_lead = _angle_to(oax, oay, oaz, fnx, fny, fnz)
        opp_in_wez = (opp_ata_lead * DEG <= WEZ_ATA_DEG) and (WEZ_R_MIN <= r <= WEZ_R_MAX)

    own_speed = math.sqrt(mvx * mvx + mvy * mvy + mvz * mvz) / KT_TO_MS
    opp_speed = math.sqrt(fvx * fvx + fvy * fvy + fvz * fvz) / KT_TO_MS
    return dict(
        ata=ata, ata_signed=ata_signed, ata_lead=ata_lead, lead_signed=lead_signed, aa=aa,
        range=r, range_rate=r_dot, in_wez=in_wez, opp_in_wez=opp_in_wez,
        own_speed=own_speed, opp_speed=opp_speed, own_alt=mh / FT,
        dist_to_boundary=ARENA_R_M - math.hypot(mx, my),
        bearing_center=math.atan2(-mx, -my) - mpsi,
    )


class RuleBT5:
    """BT v5 본체.  `act_info(info)` 는 (기수 델타 [도], 속도 델타 [kt])."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.step = 0
        self.flee_run = 0.0
        self.flee_gap = 0.0
        self.flee_rec = False
        self.flee_ok_t = 0.0
        self.def_active = False
        self.def_timer = 0.0
        self.def_side = 0.0
        self.merge_side = 0.0
        self.prev_lead = 0.0
        self.mode = M_TURN

    def act_info(self, info: dict) -> tuple[float, float]:
        t_val = info.get("t")
        if t_val is not None and float(t_val) == 0.0 and self.step > 0:
            self.reset()

        self.step += 1
        dt = 0.0 if self.step == 1 else DT

        ata = float(info["ata"])
        ata_signed = float(info["ata_signed"])
        lead_signed = float(info["lead_signed"])
        aa = float(info["aa"])
        r = float(info["range"])
        r_dot = float(info["range_rate"])
        opp_in_wez = bool(info["opp_in_wez"])
        own_speed = float(info["own_speed"])
        opp_speed = float(info["opp_speed"])
        own_alt = float(info["own_alt"])
        dist_b = float(info["dist_to_boundary"])
        bc = _wrap(float(info["bearing_center"]))

        ata_deg = ata * DEG
        ata_s_deg = ata_signed * DEG
        lead_deg = lead_signed * DEG
        aa_deg = aa * DEG

        # --- 0. 도주 시계 추적 (arena.py:_flee_step 과 동일) -----------------------------------------------------------
        flee_on = (r > FLEE_RANGE_M) and (r_dot > 0.0) and (ata > HALF_PI) and (aa > HALF_PI)
        if flee_on:
            self.flee_run = self.flee_run + self.flee_gap + dt
            self.flee_gap = 0.0
        elif self.flee_run > 0.0:
            self.flee_gap = self.flee_gap + dt
            if self.flee_gap > FLEE_GRACE_S:
                self.flee_run = 0.0
                self.flee_gap = 0.0

        if self.flee_run >= FLEE_TRIG_S:
            self.flee_rec = True
        if self.flee_rec and (not flee_on) and (ata_deg < FLEE_CLEAR_ATA_DEG):
            self.flee_ok_t = self.flee_ok_t + dt
        else:
            self.flee_ok_t = 0.0
        if self.flee_ok_t >= FLEE_CLEAR_S:
            self.flee_rec = False
            self.flee_ok_t = 0.0

        # --- 리드 각속도 (안장 정밀 추적 미분 감쇠) --------------------------------------------------------------------
        if self.step == 1:
            d_lead_deg = 0.0
        else:
            d_lead_deg = _clip(_wrap(lead_signed - self.prev_lead) * DEG * DECISION_HZ, -120.0, 120.0)
        self.prev_lead = lead_signed

        # --- 1. 방어 브레이크 상태 갱신 + 후방 선회 방향 래치 ----------------------------------------------------------
        def_threat = ((r < DEF_ENTER_R) and (aa_deg > DEF_ENTER_AA) and (ata_deg > DEF_ENTER_ATA)) or (
            opp_in_wez and (aa_deg > DEF_WEZ_AA)
        )
        def_keep = (r < DEF_EXIT_R) and (aa_deg > DEF_EXIT_AA) and (ata_deg > DEF_EXIT_ATA)
        def_clear = (aa_deg < DEF_CLEAR_AA) or (ata_deg < DEF_CLEAR_ATA) or (r > DEF_CLEAR_R)
        def_enter = (not self.def_active) and def_threat

        if def_enter:
            self.def_timer = DEF_MIN_S
        else:
            self.def_timer = max(0.0, self.def_timer - dt)

        self.def_active = (def_enter or (self.def_active and (def_keep or self.def_timer > 0.0))) and (not def_clear)

        near_180 = abs(ata_s_deg) > NEAR_180_DEG
        if near_180 and abs(bc) > 0.15:
            pick_side = 1.0 if bc >= 0.0 else -1.0
        else:
            pick_side = 1.0 if ata_signed >= 0.0 else -1.0
        if (self.def_side == 0.0) or ((not self.def_active) and (not def_enter) and (ata_deg < REAR_LATCH_DEG)):
            self.def_side = pick_side

        # --- 4. 오프셋 교차 쪽 래치 ------------------------------------------------------------------------------------
        if (self.merge_side == 0.0) or (r > MERGE_UNLOCK_R):
            self.merge_side = 1.0 if ata_signed >= 0.0 else -1.0

        # --- 우선순위 분기 ---------------------------------------------------------------------------------------------
        in_boundary = dist_b < BOUND_MARGIN_M
        in_flee = self.flee_rec
        in_def = self.def_active
        in_saddle = (r <= SADDLE_R_MAX) and (aa_deg <= SADDLE_AA_MAX) and (ata_deg <= SADDLE_ATA_MAX)
        in_chase = (r > SADDLE_R_MAX) and (r <= CHASE_R_MAX) and (aa_deg <= CHASE_AA_MAX) and (ata_deg <= CHASE_ATA_MAX)
        in_merge = (r > MERGE_LEAD_R) and (aa_deg > MERGE_AA_MIN)

        if in_boundary:
            self.mode = M_BOUNDARY
            dh = _or_hold(_clip(bc * DEG * TURN_GAIN, -D_HEADING_MAX, D_HEADING_MAX), HOLD)
            v_tgt = V_CORNER_KT
        elif in_flee:
            self.mode = M_FLEE
            turn_s = self.def_side if ata_deg > REAR_LATCH_DEG else (1.0 if ata_signed >= 0.0 else -1.0)
            dh = turn_s * D_HEADING_MAX
            v_tgt = V_CORNER_KT
        elif in_def:
            self.mode = M_DEFEND
            dh = self.def_side * D_HEADING_MAX
            force_over = (r < DEF_OVERSHOOT_R) and (r_dot < DEF_OVERSHOOT_RDOT) and (aa_deg > DEF_OVERSHOOT_AA)
            v_tgt = V_DEF_BRAKE_KT if force_over else V_DEF_KT
        elif in_saddle:
            self.mode = M_SADDLE
            dh = _or_hold(_clip((lead_deg + TRACK_TAU * d_lead_deg) * TRACK_GAIN, -D_HEADING_MAX, D_HEADING_MAX), HOLD)
            v_base = opp_speed + (r - SADDLE_R_TGT) * SADDLE_K_R
            if (r > SADDLE_PUSH_R) and (r_dot > SADDLE_PUSH_RDOT):
                v_base = max(v_base, opp_speed + SADDLE_PUSH_DV)
            hard_turn = (abs(lead_deg) > SADDLE_TURN_LEAD) or (aa_deg > SADDLE_TURN_AA)
            v_hi = V_SADDLE_TURN_MAX if hard_turn else V_SADDLE_MAX
            too_close = (r < SADDLE_BRAKE_R) and (r_dot < SADDLE_BRAKE_RDOT)
            v_tgt = V_MIN_SADDLE_KT if too_close else _clip(v_base, V_MIN_SADDLE_KT, v_hi)
        elif in_chase:
            self.mode = M_CHASE
            dh = _or_hold(_clip(lead_deg * PURSUIT_GAIN, -D_HEADING_MAX, D_HEADING_MAX), HOLD)
            foe_turning = (aa_deg > CHASE_TURN_AA) or (abs(lead_deg) > CHASE_TURN_LEAD)
            if foe_turning:
                v_tgt = V_CHASE_TURN_KT if r > CHASE_CORNER_R else V_CORNER_KT
            else:
                v_near = _clip(opp_speed + CHASE_CLOSE_DV, V_CORNER_KT, V_CHASE_KT)
                v_tgt = _interp2(SADDLE_R_MAX, CHASE_FAST_R, v_near, V_CHASE_KT, r)
        elif in_merge:
            self.mode = M_MERGE
            beta = _interp3(MERGE_LEAD_R, MERGE_R_MID, MERGE_R_FAR, BETA_LEAD, BETA_MID, BETA_FAR, r)
            err = lead_deg - self.merge_side * beta
            dh = _or_hold(_clip(err * MERGE_GAIN, -D_HEADING_MAX, D_HEADING_MAX), HOLD)
            v_tgt = V_APPROACH_KT if r > MERGE_SPEED_R else V_MERGE_KT
        else:
            self.mode = M_TURN
            if ata_deg > REAR_LATCH_DEG:
                dh = self.def_side * D_HEADING_MAX
            else:
                dh = _or_hold(_clip(lead_deg * TURN_GAIN, -D_HEADING_MAX, D_HEADING_MAX), HOLD)
            tight = (r < TIGHT_R) and (ata_deg > TIGHT_ATA) and (r_dot < TIGHT_RDOT)
            v_tgt = V_TIGHT_KT if tight else V_CORNER_KT

        # --- 속도 델타 -------------------------------------------------------------------------------------------------
        dv = _or_hold(_clip((v_tgt - own_speed) * V_GAIN, -D_SPEED_MAX, D_SPEED_MAX), HOLD_V)

        # --- 고도 띠 안전 감쇠 -----------------------------------------------------------------------------------------
        dh_lim = D_HEADING_MAX
        if own_alt < ALT_GUARD_LO:
            dh_lim = min(dh_lim, _interp2(ALT_GUARD_FLOOR, ALT_GUARD_LO, HOLD, D_HEADING_MAX, own_alt))
        if own_alt > ALT_GUARD_HI:
            dh_lim = min(dh_lim, _interp2(ALT_GUARD_HI, ALT_GUARD_CEIL, D_HEADING_MAX, HOLD, own_alt))
        dh = _or_hold(_clip(dh, -dh_lim, dh_lim), HOLD)

        return dh, dv

    def act(self, info=None, obs=None) -> tuple[float, float]:
        if info is None:
            info = info_from_obs(obs)
        return self.act_info(info)


# =====================================================================================================================
# 교수님 스크립트 봇 자리에 (`baselines.BY_NAME["bt5"]`)
# =====================================================================================================================

def _register() -> None:
    from aircombat_gym.wvr.baselines import BY_NAME, Bot

    class BT5(Bot):
        """`RuleBT5` 를 교수님 `BY_NAME` 좌석에 등록 (`d_alt = 0.0`)."""

        name = "bt5"

        def __init__(self) -> None:
            self.bt = RuleBT5()

        def reset(self) -> None:
            self.bt.reset()

        def act(self, info=None, obs=None):
            d_heading, d_speed = self.bt.act(info, obs)
            return d_heading, d_speed, 0.0

    BY_NAME.setdefault(BT5.name, BT5)  # type: ignore[arg-type]


try:
    _register()
except ImportError:
    pass
