"""관측 v3 (389 차원) 검증.  v2 판은 `test_observation_v2.py` 다.

    python test/test_observation_v3.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from aircombat_gym.core import envelope as ENV
from aircombat_gym.wvr import obs as O

import my_observation_v2 as V2
import my_observation_v3 as M
from my_observation_v3 import DIM, FIRST_ZERO_IDX, NAMES, State
from test_observation_v2 import ON_TARGET, _Tracking, raw

DT = 1.0 / 20.0
I = {n: i for i, n in enumerate(NAMES)}
H20K_M = 20000.0 * 0.3048          # 스폰 고도 (NED 아래가 + 라 위치 z 는 -H20K_M)


def snap(**kw) -> dict[str, float]:
    return State(DT).channels(raw(**kw))


def run(st: State, seconds: float, **kw) -> np.ndarray:
    o = raw(**kw)
    v = st(o) if st._first else None
    for _ in range(int(round(seconds / DT))):
        v = st(o)
    return v


# ---------------------------------------------------------------- 모양 · v2 불변

def test_names_and_dim():
    assert len(NAMES) == DIM == State.dim == 389
    assert len(set(NAMES)) == DIM
    assert NAMES[:V2.DIM] == V2.NAMES          # v2 칸은 순서까지 그대로
    assert len(snap()) == DIM
    assert (M.FIN0, M.LMEM0, M.TURN0, M.ALT0, M.OPPH0, M.INIT0) == (343, 349, 357, 361, 367, 387)


def test_v2_block_is_exactly_v2():
    """앞 343 칸은 v2 `State` 를 따로 돌린 것과 **비트 단위로** 같다 (판 점프 포함)."""
    a, b = State(DT), V2.State(DT)
    rng = np.random.default_rng(3)
    base = np.zeros(3)
    for k in range(160):
        if k == 90:
            base = np.array([9000.0, 0.0, 0.0])
        base = base + np.array([200.0 * DT, 0.0, 0.0])
        kw = dict(own=(base, (20 * math.sin(k / 9), 2, 3 * k * DT), (200, 5, 0)),
                  opp=(base + (700, 300 * math.cos(k / 13), 0), (-10 + k, 1, 180 - k * DT),
                       (-150, 20, 0)))
        va, vb = a(raw(**kw)), b(raw(**kw))
        act = int(rng.integers(9))
        a.note_action(act)
        b.note_action(act)
        assert np.array_equal(va[:V2.DIM], vb), k


def test_no_absolute_heading_channel():
    bad = [n for n in M.NEW_NAMES if any(k in n for k in ("yaw", "psi", "north", "east"))]
    assert not bad, bad


# ---------------------------------------------------------------- 입력 계약

ALLOWED = {f"{w}_{k}" for w in ("own", "opp")
           for k in ("x", "y", "h", "phi", "theta", "psi", "vx", "vy", "vz")}


def test_uses_only_the_nine_server_values():
    """389 칸 전부가 서버 9 값에서만 나온다 -- 부족해도 초과해도 실패.

    `p, q, r`(각속도) 와 `nx, ny, nz`(하중배수) 는 로컬 시뮬에만 있고 교전 서버에서 0 이다.
    v3 의 양력 여유는 속도 차분 G 미터, 상대 행동 추정은 롤각의 차분으로 만든다.
    """
    orig, boxes = O.unpack, []

    def spy(x):
        d = _Tracking(orig(x))
        boxes.append(d)
        return d

    O.unpack = spy
    try:
        st = State(DT, 120.0)
        for k in range(60):
            st(raw(own=((200.0 * k * DT, 0, -H20K_M), (10.0 * math.sin(k / 5), 1, 0),
                        (200, 0, 0)),
                   opp=((600, 50.0 * k * DT, -H20K_M), (30.0 * math.sin(k / 3), 0, 170),
                        (-180, 20, 0))))
            st.note_action(k % 9)
        st.channels(raw(**ON_TARGET))
    finally:
        O.unpack = orig
    used = set().union(*(b.read for b in boxes))
    forbidden = used - ALLOWED
    assert not forbidden, f"서버에 없는 채널을 읽었다: {sorted(forbidden)}"
    assert used == ALLOWED, f"안 쓴 채널: {sorted(ALLOWED - used)}"


def test_ignores_rates_load_and_health():
    """각속도 · 하중배수 · 환경 체력을 바꿔도 389 칸이 한 비트도 안 바뀐다."""
    a, b = raw(**ON_TARGET), raw(**ON_TARGET)
    b[O.index("own_health")] = 0.1
    b[O.index("opp_health")] = 0.2
    for name in ("own_p", "own_q", "own_r", "opp_p", "opp_q", "opp_r",
                 "own_nx", "own_ny", "own_nz", "opp_nx", "opp_ny", "opp_nz"):
        b[O.index(name)] = 3.0
    sa, sb = State(DT, 120.0), State(DT, 120.0)
    for _ in range(40):
        sa(a)
        sb(b)
    assert np.array_equal(sa(a), sb(b))


def test_alt_penalty_threshold_matches_reward():
    """관측의 19,000 ft 는 보상 벌점 문턱과 수동 동기다 (관측은 보상 모듈을 임포트하지 않는다)."""
    import my_reward
    assert M.ALT_PENALTY_FT == my_reward.ALT_PENALTY_FT
    assert M.V_MIN_KT == ENV.V_MIN_KT


def test_envelope_is_read_not_copied():
    """포락선은 `envelope` 에서 읽는다 -- 값이 원본 함수와 같다."""
    for v in (200.0, 250.0, 300.0, 333.0, 487.5, 500.0, 612.0, 700.0, 750.0):
        for h in (3000.0, 5000.0, 12345.0, 19000.0, 20000.0, 26000.0, 30000.0, 35000.0):
            assert M.n_max(v, h) == ENV.n_max(v, h)
            assert math.isclose(M.turn_rate_deg_s(v, h), ENV.level_turn_rate_deg_s(v, h),
                                rel_tol=1e-12)
            assert math.isclose(M.max_bank_deg(v, h), ENV.max_bank_deg(v, h), rel_tol=1e-12)


# ---------------------------------------------------------------- 판 첫 스텝 · 판 경계

def test_first_step_has_zero_history():
    st = State(DT)
    o = st(raw(own=((0, 0, -6000), (30, 5, 40), (150, 20, -3)),
               opp=((900, 300, -6100), (-20, 0, 200), (-100, 30, 0))))
    assert np.all(o[list(FIRST_ZERO_IDX)] == 0.0)


def test_history_is_cleared_by_position_jump():
    st = State(DT)
    for k in range(60):
        st(raw(own=((200.0 * k * DT, 0, 0), (5.0 * k * DT, 0, 3.0 * k * DT), (200 + k, 0, 0)),
               opp=((900.0, 30.0 * k * DT, 0), (-4.0 * k * DT, 0, 0), (100, 0, 0))))
        st.note_action(k % 9)
    assert np.any(st.opp_hist != 0.0) and np.any(st.clock != 0.0)
    o = st(raw(own=((9000.0, 0, 0), (0, 0, 0), (250, 0, 0)),
               opp=((9500.0, 0, 0), (0, 0, 180), (-100, 0, 0))))
    assert st.new_episode and st.steps == 0
    assert np.all(o[list(FIRST_ZERO_IDX)] == 0.0)
    assert math.isclose(o[I["init_speed_own"]],
                        2.0 * (250.0 - M.V_LO_MS) / (M.V_HI_MS - M.V_LO_MS) - 1.0, abs_tol=1e-6)


def test_accumulators_do_not_leak_between_episodes():
    a, b = State(DT), State(DT)
    run(a, 2.0, **ON_TARGET)
    a.note_action(8)
    a.reset()
    run(a, 0.5, **ON_TARGET)
    run(b, 0.5, **ON_TARGET)
    assert np.array_equal(a(raw(**ON_TARGET)), b(raw(**ON_TARGET)))


def test_rotation_about_vertical_changes_nothing():
    """장면 전체를 수직축으로 돌려도 389 칸이 그대로다 -- 새 칸도 절대 방위를 안 읽는다."""
    rng = np.random.default_rng(5)

    def scene(k, turn):
        c, s = math.cos(math.radians(turn)), math.sin(math.radians(turn))
        rot = lambda n, e: (c * n - s * e, s * n + c * e)            # noqa: E731
        out = []
        for base, yaw0, rate, spd, roll in (((0, 0), 10.0, 3.0, 220.0, 20.0),
                                            ((900, 400), 200.0, -2.0, 180.0, -35.0)):
            yaw = yaw0 + rate * k * DT
            n = base[0] + spd * math.cos(math.radians(yaw)) * k * DT
            e = base[1] + spd * math.sin(math.radians(yaw)) * k * DT
            vn, ve = spd * math.cos(math.radians(yaw)), spd * math.sin(math.radians(yaw))
            (n, e), (vn, ve) = rot(n, e), rot(vn, ve)
            out.append(((n, e, -6000.0 - 3.0 * k), (roll + 2.0 * k, 2.0, yaw + turn),
                        (vn, ve, -1.5)))
        return dict(own=out[0], opp=out[1])

    for turn in rng.uniform(-180, 180, 4):
        a, b = State(DT), State(DT)
        for k in range(14):
            va, vb = a(raw(**scene(k, 0.0))), b(raw(**scene(k, turn)))
            a.note_action(k % 9)
            b.note_action(k % 9)
        err = np.abs(va - vb)
        worst = int(err.argmax())
        assert err.max() < 2e-4, (turn, NAMES[worst], float(err.max()))
        assert np.any(va[M.OPPH0:M.INIT0] != 0.0)          # 추정 칸도 실제로 켜진 상태에서


# ---------------------------------------------------------------- A. 결판

def test_kill_margin_at_start_and_while_locked():
    """판 첫 스텝: 여유 = 판 길이 - (잠금 1 초 + 체력 1 / 0.33).  조준 중이면 줄어든다."""
    need = M.TRACK_LOCK_S + 1.0 / M.FLAT_DAMAGE
    c = State(DT, 10.0).channels(raw(**ON_TARGET))
    assert math.isclose(c["kill_margin_own"], math.tanh((10.0 - need) / M.KILL_REF_S), abs_tol=1e-6)
    st = State(DT, 10.0)
    o = run(st, 0.5, **ON_TARGET)              # 둘 다 WEZ 안 -- 조준 0.5 초, 피해 없음
    left = 10.0 - 0.5
    want = math.tanh((left - (M.TRACK_LOCK_S - 0.5) - 1.0 / M.FLAT_DAMAGE) / M.KILL_REF_S)
    assert math.isclose(o[I["kill_margin_own"]], want, abs_tol=1e-5)
    assert math.isclose(o[I["kill_margin_opp"]], want, abs_tol=1e-5)


def test_stall_clocks():
    """WEZ 안이면 0, 벗어나면 초 단위로 자란다.  피해 시계는 잠금 뒤 피해가 들어가야 0."""
    st = State(DT)
    o = run(st, 0.5, **ON_TARGET)
    assert o[I["since_wez_own"]] == 0.0 and o[I["since_wez_opp"]] == 0.0
    assert math.isclose(o[I["since_hit_dealt"]], M.clock_code(0.5), abs_tol=1e-6)
    o = run(st, 1.0, **ON_TARGET)              # 조준 1.5 초 -- 잠금 뒤 피해가 들어간다
    assert o[I["since_hit_dealt"]] == 0.0 and o[I["since_hit_taken"]] == 0.0
    off = dict(own=ON_TARGET["own"], opp=((300.0, 3000.0, 0), (0, 0, 0), (100, 0, 0)))
    o = run(st, 2.0, **off)
    for k in ("since_wez_own", "since_wez_opp", "since_hit_dealt", "since_hit_taken"):
        assert math.isclose(o[I[k]], M.clock_code(2.0), abs_tol=1e-6), k
    assert M.clock_code(0.0) == 0.0 and M.clock_code(M.CLOCK_MAX_S * 3) == 1.0


def test_long_memory_is_debiased():
    """거리 2,000 m 로 고정이면 긴 기억은 첫 표본부터 그 거리다 (0 쪽으로 안 끌린다)."""
    st = State(DT)
    kw = dict(own=((0, 0, 0), (0, 0, 0), (200, 0, 0)),
              opp=((2000.0, 0, 0), (0, 0, 180), (-200, 0, 0)))
    o = st(raw(**kw))
    assert o[I["lmem8_range"]] == 0.0 and o[I["lmem30_range"]] == 0.0
    for n in (1, 5, 40):
        while st.steps < n:
            o = st(raw(**kw))
        for tau in ("8", "30"):
            assert math.isclose(o[I[f"lmem{tau}_range"]], V2._range_code(2000.0), abs_tol=1e-6)
            assert math.isclose(o[I[f"lmem{tau}_ata_own"]], 1.0, abs_tol=1e-6)     # 정면
            assert math.isclose(o[I[f"lmem{tau}_ata_opp"]], 1.0, abs_tol=1e-6)     # 그도 정면


def _orbit(st: State, steps: int, w_dps, r: float = 1000.0) -> np.ndarray:
    """나는 제자리, 상대가 나를 중심으로 w [deg/s] 로 돈다 (+ 면 위에서 봐 시계 방향)."""
    az, o = 0.0, None
    for k in range(steps):
        w = w_dps(k) if callable(w_dps) else w_dps
        if k:
            az += w * DT
        n, e = r * math.cos(math.radians(az)), r * math.sin(math.radians(az))
        o = st(raw(own=((0, 0, 0), (0, 0, 0), (200, 0, 0)),
                   opp=((n, e, 0), (0, 0, 0), (100, 0, 0))))
    return o


def test_los_turn_steady_circle_and_scissors():
    """같은 쪽으로 계속 돌면 순 = 절대, 정상값 w x 30 초.  번갈아 돌면 순만 0 근처."""
    n, w = 400, 8.0
    e = math.exp(-DT / M.LOS_TURN_TAU_S)
    want = w * DT * (1.0 - e ** (n - 1)) / (1.0 - e)
    for sgn in (1.0, -1.0):
        st = State(DT)
        o = _orbit(st, n, sgn * w)
        assert math.isclose(st.los_turn[0], sgn * want, rel_tol=1e-6)
        assert math.isclose(st.los_turn[1], want, rel_tol=1e-6)
        assert math.isclose(o[I["los_turn_net"]], math.tanh(sgn * want / M.LOS_TURN_REF_DEG),
                            abs_tol=1e-6)
    st = State(DT)
    _orbit(st, n, lambda k: w if (k // 20) % 2 == 0 else -w)
    assert abs(st.los_turn[0]) < 0.1 * st.los_turn[1]


def test_point_time():
    """원뿔 안이면 0.  정후방 180 도에 시선이 안 돌면 150 도 / 최대 선회율.  시선이 더
    빨리 도망하면 1."""
    c = snap(**ON_TARGET)
    assert c["t_point_own"] == 0.0 and c["t_point_opp"] == 0.0
    v = 250.0
    c = snap(own=((0, 0, -H20K_M), (0, 0, 0), (v, 0, 0)),
             opp=((-800.0, 0, -H20K_M), (0, 0, 0), (v, 0, 0)))
    w = M.turn_rate_deg_s(v / M.KT_MS, 20000.0)
    assert math.isclose(c["t_point_own"], math.tanh(150.0 / (w * M.POINT_REF_S)), abs_tol=1e-5)
    assert c["t_point_opp"] == 0.0                       # 그는 나를 정면에 두고 있다
    # 오른쪽 옆에서 남쪽으로 400 m/s 로 지나간다 -- 시선이 76 deg/s 로 뒤로 도망
    c = snap(own=((0, 0, -H20K_M), (0, 0, 0), (100, 0, 0)),
             opp=((0, 300.0, -H20K_M), (0, 0, 180), (-300, 0, 0)))
    assert c["t_point_own"] == 1.0
    # 같은 자리에서 북쪽으로 지나가면 내 기수 쪽으로 온다 -- 금방 넣는다
    c = snap(own=((0, 0, -H20K_M), (0, 0, 0), (100, 0, 0)),
             opp=((0, 300.0, -H20K_M), (0, 0, 0), (500, 0, 0)))
    assert 0.0 < c["t_point_own"] < 0.5


# ---------------------------------------------------------------- B. 고도 벌점 대비

def test_altitude_speed_and_lift_margins():
    """20,000 ft · 450 kt 수평 등속: 벌점 문턱까지 1,000 ft, 300 kt 까지 150 kt, 양력 여유
    = n_max(450 kt, 20,000 ft) - 1 g."""
    v = 450.0 * M.KT_MS
    c = snap(own=((0, 0, -H20K_M), (0, 0, 0), (v, 0, 0)),
             opp=((2000, 0, -(18000.0 * 0.3048)), (0, 0, 180), (-v, 0, 0)))
    assert math.isclose(c["alt_pen_own"], math.tanh(1000.0 / M.ALT_PEN_REF_FT), abs_tol=1e-5)
    assert math.isclose(c["alt_pen_opp"], math.tanh(-1000.0 / M.ALT_PEN_REF_FT), abs_tol=1e-5)
    assert math.isclose(c["spd_margin_own"], math.tanh(150.0 / M.SPD_MARGIN_REF_KT), abs_tol=1e-5)
    want = math.tanh((ENV.n_max(450.0, 20000.0) - 1.0) / M.LIFT_REF_G)
    assert math.isclose(c["lift_margin_own"], want, abs_tol=1e-4)
    slow = snap(own=((0, 0, -H20K_M), (0, 0, 0), (280.0 * M.KT_MS, 0, 0)))
    assert slow["spd_margin_own"] < 0.0                   # 300 kt 아래도 본다 (v2 는 -1 로 잘림)


# ---------------------------------------------------------------- C. 상대 행동 추정

def test_opp_estimate_is_one_step_late_and_reads_roll_and_thrust():
    """상대가 오른쪽으로 롤을 가속하며 10 m/s^2 로 가속하면 칸 0 (= t-2) 이 (+1, +1).
    판 첫 두 스텝은 추정이 없다 (0).  칸은 매 스텝 한 칸씩 밀린다."""
    st = State(DT)
    outs = []
    for k in range(5):
        t = k * DT
        phi = 0.5 * 200.0 * t * t                           # 롤 가속 200 deg/s^2
        vn = 200.0 + 10.0 * t
        outs.append(st(raw(own=((0, 0, -H20K_M), (0, 0, 0), (200, 0, 0)),
                           opp=((3000.0 + 200.0 * t + 5.0 * t * t, 0, -H20K_M), (phi, 0, 0),
                                (vn, 0, 0)))))
    h0, s0 = I["opp_act_t-2_hdg"], I["opp_act_t-2_spd"]
    assert outs[0][h0] == outs[1][h0] == 0.0 and outs[1][s0] == 0.0
    assert outs[2][h0] == 1.0 and outs[2][s0] == 1.0
    assert outs[3][I["opp_act_t-3_hdg"]] == 1.0 and outs[3][I["opp_act_t-3_spd"]] == 1.0
    # 수평 등속이면 (0, 0)
    st = State(DT)
    for k in range(5):
        o = st(raw(own=((0, 0, -H20K_M), (0, 0, 0), (200, 0, 0)),
                   opp=((3000.0 + 200.0 * k * DT, 0, -H20K_M), (0, 0, 0), (200, 0, 0))))
    assert o[h0] == 0.0 and o[s0] == 0.0
    assert set(np.unique(o[M.OPPH0:M.INIT0])) <= {-1.0, 0.0, 1.0}


# ---------------------------------------------------------------- D. 판 시작

def test_init_speeds_are_constant_within_episode():
    st = State(DT)
    o0 = st(raw(own=((0, 0, 0), (0, 0, 0), (250, 0, 0)), opp=((900, 0, 0), (0, 0, 0), (167, 0, 0))))
    for k in range(1, 30):
        o = st(raw(own=((250.0 * k * DT, 0, 0), (0, 0, 0), (250 + 3 * k, 0, 0)),
                   opp=((900, 0, 0), (0, 0, 0), (167 - k, 0, 0))))
    assert o[I["init_speed_own"]] == o0[I["init_speed_own"]]
    assert o[I["init_speed_opp"]] == o0[I["init_speed_opp"]]
    assert o[I["own_speed"]] != o0[I["own_speed"]]


# ---------------------------------------------------------------- 견고성

def test_channels_is_read_only():
    st = State(DT)
    run(st, 1.0, **ON_TARGET)
    st.note_action(3)
    keys = ("clock", "lmem", "lmem_w", "los_turn", "opp_hist", "v0", "rate", "acc", "hist")
    before = {k: getattr(st, k).copy() for k in keys}
    for _ in range(5):
        st.channels(raw(**ON_TARGET))
    assert all(np.array_equal(before[k], getattr(st, k)) for k in keys)


def test_shape_range_and_finiteness():
    st = State(DT)
    rng = np.random.default_rng(0)
    for k in range(400):
        o = st(raw(own=(rng.uniform(-5e3, 5e3, 3), rng.uniform(-180, 180, 3),
                        rng.uniform(-400, 400, 3)),
                   opp=(rng.uniform(-5e3, 5e3, 3), rng.uniform(-180, 180, 3),
                        rng.uniform(-400, 400, 3))))
        st.note_action(k % 9)
        assert o.shape == (DIM,) and o.dtype == np.float32
        assert np.all(np.isfinite(o)) and np.all(o >= -1.0) and np.all(o <= 1.0)


def test_survives_corrupt_input():
    st = State(DT)
    for bad in (float("nan"), float("inf"), float("-inf")):
        for name in O.STATE_NAMES:
            v = raw()
            v[O.index(name)] = bad
            o = st(v)
            assert np.all(np.isfinite(o)), (bad, name)
            assert np.all(o >= -1.0) and np.all(o <= 1.0)


def test_degenerate_inputs():
    st = State(DT)
    same = dict(own=((0, 0, 0), (0, 0, 0), (0, 0, 0)), opp=((0, 0, 0), (0, 0, 0), (0, 0, 0)))
    for _ in range(4):
        assert np.all(np.isfinite(st(raw(**same))))
    vertical = dict(own=((0, 0, 0), (0, 89.9, 0), (0, 0, -200)),
                    opp=((0, 0, -500), (0, 0, 0), (0, 0, 200)))
    for _ in range(4):
        assert np.all(np.isfinite(st(raw(**vertical))))


if __name__ == "__main__":
    fns = [(n, f) for n, f in sorted(globals().items())
           if n.startswith("test_") and callable(f)]
    bad = 0
    for name, fn in fns:
        try:
            fn()
            print(f"  PASS  {name}")
        except AssertionError as e:
            bad += 1
            print(f"  FAIL  {name}  {e}")
    print(f"\n{len(fns) - bad}/{len(fns)} 통과")
    raise SystemExit(1 if bad else 0)
