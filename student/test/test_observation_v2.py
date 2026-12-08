"""관측 v2 (343 차원) 검증.  v1 판은 `test_observation.py` 다.

    python test/test_observation_v2.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aircombat_gym.wvr import obs as O

import my_observation_v2 as M
from my_observation import action_deltas
from my_observation_v2 import (DIM, FIRST_ZERO_IDX, FLAT_DAMAGE, HIST_IDX,
                               NAMES, TIME_TAU_S, TRACK_LOCK_S, WEZ_R_MIN_M,
                               State)

DT = 1.0 / 20.0
I = {n: i for i, n in enumerate(NAMES)}


def raw(own=((0, 0, 0), (0, 0, 0), (100, 0, 0)),
        opp=((500, 0, 0), (0, 0, 0), (100, 0, 0))) -> np.ndarray:
    """(위치, 자세, 속도) 두 쌍(NED/deg) -> 39 채널 원시 관측(ENU/rad).  v1 테스트와 같다."""
    v = np.zeros(O.STATE_DIM, dtype=np.float32)
    for who, (pos, rot, vel) in (("own", own), ("opp", opp)):
        n, e, dn = pos
        v[O.index(f"{who}_x")], v[O.index(f"{who}_y")], v[O.index(f"{who}_h")] = e, n, -dn
        for name, a in zip(("phi", "theta", "psi"), rot):
            v[O.index(f"{who}_{name}")] = math.radians(a)
        vn, ve, vd = vel
        v[O.index(f"{who}_vx")], v[O.index(f"{who}_vy")], v[O.index(f"{who}_vz")] = ve, vn, -vd
    return v


def snap(**kw) -> dict[str, float]:
    return State(DT).channels(raw(**kw))


def run(st: State, seconds: float, **kw) -> None:
    o = raw(**kw)
    if st._first:
        st(o)
    for _ in range(int(round(seconds / DT))):
        st(o)


def _action(dh: float, dv: float) -> int:
    return next(a for a in range(9) if action_deltas(a) == (dh, dv))


ON_TARGET = dict(own=((0, 0, 0), (0, 0, 0), (100, 0, 0)),
                 opp=((WEZ_R_MIN_M + 100.0, 0, 0), (0, 0, 180), (-100, 0, 0)))


# ---------------------------------------------------------------- 모양

def test_names_match_dim():
    assert len(NAMES) == DIM == State.dim == 343
    assert len(set(NAMES)) == DIM
    assert len(snap()) == DIM
    assert M.N_SCALAR == 41 and len(M.VEC_NAMES) == 141 and len(HIST_IDX) == 20
    assert len(M.V1_NAMES) == 21 and len(M.TACT) == 9 and len(M.PHYS) == 34
    assert len(M.ATT_NAMES) == 59 and len(M.MEM_NAMES) == 18


def test_no_absolute_heading_channel():
    """이름에 yaw/heading/psi 가 없다 (v1 규칙)."""
    bad = [n for n in NAMES if any(k in n for k in ("yaw", "psi", "north", "east"))]
    assert not bad, bad


def test_rotation_about_vertical_changes_nothing():
    """장면 전체를 수직축으로 돌려도 192 채널이 **하나도** 안 바뀐다.

    절대 방위가 어디에도 새지 않는다는 것의 직접 증거다 -- 이력 채널(각속도·가속도)
    까지 보려고 몇 스텝을 굴린다.
    """
    rng = np.random.default_rng(5)

    def scene(k, turn):
        """k 번째 스텝.  두 기체가 선회하며 움직인다.  `turn` 도만큼 통째로 돈다."""
        c, s = math.cos(math.radians(turn)), math.sin(math.radians(turn))
        rot = lambda n, e: (c * n - s * e, s * n + c * e)            # noqa: E731
        out = []
        for base, yaw0, rate, spd in (((0, 0), 10.0, 3.0, 220.0),
                                      ((900, 400), 200.0, -2.0, 180.0)):
            yaw = yaw0 + rate * k * DT
            n = base[0] + spd * math.cos(math.radians(yaw)) * k * DT
            e = base[1] + spd * math.sin(math.radians(yaw)) * k * DT
            vn, ve = spd * math.cos(math.radians(yaw)), spd * math.sin(math.radians(yaw))
            (n, e), (vn, ve) = rot(n, e), rot(vn, ve)
            out.append(((n, e, -6000.0 - 3.0 * k), (20.0 + k, 2.0, yaw + turn),
                        (vn, ve, -1.5)))
        return dict(own=out[0], opp=out[1])

    for turn in rng.uniform(-180, 180, 4):
        a, b = State(DT), State(DT)
        for k in range(6):
            va, vb = a(raw(**scene(k, 0.0))), b(raw(**scene(k, turn)))
            a.note_action(k % 9)
            b.note_action(k % 9)
        err = np.abs(va - vb)
        worst = int(err.argmax())
        assert err.max() < 2e-4, (turn, NAMES[worst], float(err.max()))


# ---------------------------------------------------------------- 입력 계약

ALLOWED = {f"{w}_{k}" for w in ("own", "opp")
           for k in ("x", "y", "h", "phi", "theta", "psi", "vx", "vy", "vz")}


class _Tracking(dict):
    read: set

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        object.__setattr__(self, "read", set())

    def __getitem__(self, k):
        self.read.add(k)
        return super().__getitem__(k)


def test_uses_only_the_nine_server_values():
    """192 채널 전부가 서버 9 개 값에서만 나와야 한다 (v1 과 같은 검사).

    특히 **각속도 `p, q, r` 과 하중배수 `nx, ny, nz` 를 읽으면 안 된다** -- 로컬
    시뮬에는 있지만 실제 교전 서버에서 0 이다.  v2 의 각속도·가속도는 자세·속도의
    시간차분으로 만든다.
    """
    orig, boxes = M.O.unpack, []

    def spy(x):
        d = _Tracking(orig(x))
        boxes.append(d)
        return d

    M.O.unpack = spy
    try:
        st = State(DT, 120.0)
        for k in range(40):
            st(raw(**ON_TARGET))
            st.note_action(k % 9)
        st.channels(raw(**ON_TARGET))
    finally:
        M.O.unpack = orig
    used = set().union(*(b.read for b in boxes))
    forbidden = used - ALLOWED
    assert not forbidden, f"서버에 없는 채널을 읽었다: {sorted(forbidden)}"
    assert used == ALLOWED, f"안 쓴 채널: {sorted(ALLOWED - used)}"


def test_hp_does_not_read_environment_health():
    a, b = raw(**ON_TARGET), raw(**ON_TARGET)
    b[O.index("own_health")] = 0.1
    b[O.index("opp_health")] = 0.2
    for name in ("own_p", "own_q", "own_r", "opp_p", "own_nz", "opp_ny"):
        b[O.index(name)] = 3.0
    sa, sb = State(DT, 120.0), State(DT, 120.0)
    for _ in range(20):
        sa(a)
        sb(b)
    assert np.array_equal(sa(a), sb(b))


# ---------------------------------------------------------------- 무기 모델 (v1 과 같다)

def test_hp_needs_track_lock_before_damage():
    st = State(DT)
    st(raw(**ON_TARGET))
    run(st, TRACK_LOCK_S * 0.9, **ON_TARGET)
    assert st.dmg_to_opp == 0.0
    run(st, 1.0, **ON_TARGET)
    assert st.dmg_to_opp > 0.0


def test_hp_damage_rate_matches_flat_damage():
    st = State(DT)
    st(raw(**ON_TARGET))
    run(st, TRACK_LOCK_S + 2.0, **ON_TARGET)
    assert math.isclose(st.dmg_to_opp, FLAT_DAMAGE * 2.0,
                        abs_tol=FLAT_DAMAGE * DT * 1.5)
    c = st.channels(raw(**ON_TARGET))
    assert math.isclose(c["hp_opp"], 1.0 - st.dmg_to_opp, abs_tol=1e-6)
    assert math.isclose(c["hp_diff"], c["hp_own"] - c["hp_opp"], abs_tol=1e-6)


def test_hp_track_resets_when_solution_breaks():
    st = State(DT)
    st(raw(**ON_TARGET))
    off = dict(opp=((300.0, 3000.0, 0), (0, 0, 0), (100, 0, 0)))
    for _ in range(6):
        run(st, TRACK_LOCK_S * 0.9, **ON_TARGET)
        run(st, 0.2, **off)
    assert st.dmg_to_opp == 0.0


def test_wez_channel_matches_v1():
    """WEZ 여유 채널은 v1 14 · 15 와 같은 값이다."""
    import my_observation as V1
    rng = np.random.default_rng(1)
    for _ in range(200):
        kw = dict(own=(rng.uniform(-2e3, 2e3, 3), rng.uniform(-60, 60, 3),
                       rng.uniform(-300, 300, 3)),
                  opp=(rng.uniform(-2e3, 2e3, 3), rng.uniform(-60, 60, 3),
                       rng.uniform(-300, 300, 3)))
        a, b = snap(**kw), V1.State(DT).channels(raw(**kw))
        for k in ("wez_own", "wez_opp", "lift_align", "lift_side",
                  "cmd_heading_err", "cmd_speed_err", "t_remaining"):
            assert math.isclose(a[k], b[k], abs_tol=2e-6), (k, a[k], b[k])
        assert math.isclose(a["range_rate"], b["closure"], abs_tol=2e-6)
        assert math.isclose(a["ata_cos"], b["los_own_fwd"], abs_tol=2e-5)


def test_track_channels_show_lock_progress_both_sides():
    st = State(DT)
    st(raw(**ON_TARGET))
    run(st, TRACK_LOCK_S * 0.5, **ON_TARGET)
    c = st.channels(raw(**ON_TARGET))
    assert math.isclose(c["track_own"], 0.5, abs_tol=DT)
    assert math.isclose(c["track_opp"], 0.5, abs_tol=DT)


# ---------------------------------------------------------------- 기하

def test_tail_position():
    """상대 바로 뒤에서 그를 겨누면 ATA = AA = 0."""
    c = snap(own=((0, 0, 0), (0, 0, 0), (200, 0, 0)),
             opp=((600, 0, 0), (0, 0, 0), (200, 0, 0)))
    assert math.isclose(c["ata_cos"], 1.0, abs_tol=1e-6)
    assert math.isclose(c["aa_cos"], 1.0, abs_tol=1e-6)
    assert abs(c["ata_sin"]) < 2e-3 and abs(c["aa_sin"]) < 2e-3


def test_head_on():
    """정면이면 ATA 0, AA 180."""
    c = snap(own=((0, 0, 0), (0, 0, 0), (200, 0, 0)),
             opp=((600, 0, 0), (0, 0, 180), (-200, 0, 0)))
    assert math.isclose(c["ata_cos"], 1.0, abs_tol=1e-6)
    assert math.isclose(c["aa_cos"], -1.0, abs_tol=1e-6)


def test_los_azimuth_and_elevation():
    right = snap(opp=((0, 500.0, 0), (0, 0, 0), (100, 0, 0)))
    assert math.isclose(right["los_az_sin"], 1.0, abs_tol=1e-6)
    assert math.isclose(right["los_el_sin"], 0.0, abs_tol=1e-6)
    above = snap(opp=((500.0, 0, -500.0), (0, 0, 0), (100, 0, 0)))
    assert math.isclose(above["los_el_sin"], math.sqrt(0.5), abs_tol=1e-5)
    assert math.isclose(above["los_az_cos"], 1.0, abs_tol=1e-6)


def test_gravity_in_body():
    """수평이면 body 중력이 (0,0,1), 오른쪽으로 90 도 롤하면 (0,1,0)."""
    level = snap()
    assert math.isclose(level["grav@own_z"], 1.0, abs_tol=1e-6)
    rolled = snap(own=((0, 0, 0), (90, 0, 0), (100, 0, 0)))
    assert math.isclose(rolled["grav@own_y"], 1.0, abs_tol=1e-6)
    assert abs(rolled["grav@own_z"]) < 1e-6


def test_heading_frame_is_relative():
    """내 기수 수평 좌표계: 오른쪽 90 도에 있는 상대는 기수가 어디든 y = +1."""
    for yaw in (0.0, 73.0, -150.0):
        c, s = math.cos(math.radians(yaw + 90)), math.sin(math.radians(yaw + 90))
        o = snap(own=((0, 0, 0), (0, 0, yaw), (100, 0, 0)),
                 opp=((500 * c, 500 * s, 0), (0, 0, 0), (100, 0, 0)))
        assert math.isclose(o["los@hdg_y"], 1.0, abs_tol=1e-5), yaw


def test_alpha_and_velocity_bank():
    """기수가 속도벡터보다 5 도 들리면 받음각 +5 도.  30 도 롤이면 속도축 뱅크 30 도."""
    c = snap(own=((0, 0, 0), (0, 5, 0), (200, 0, 0)))
    assert math.isclose(c["alpha_own"], math.tanh(5.0 / M.ALPHA_REF_DEG), abs_tol=1e-5)
    b = snap(own=((0, 0, 0), (30, 0, 0), (200, 0, 0)))
    assert math.isclose(b["own_vbank_sin"], 0.5, abs_tol=1e-5)
    assert math.isclose(b["own_vbank_cos"], math.sqrt(3) / 2, abs_tol=1e-5)


def test_rel_vel_in_los_frame_is_the_range_rate():
    """시선 좌표계 x 성분 = 거리 변화율 (눈금만 다르다)."""
    c = snap(own=((0, 0, 0), (0, 0, 0), (100, 0, 0)),
             opp=((800, 300, 0), (0, 0, 40), (-50, 70, 0)))
    dp = np.array([800.0, 300.0, 0.0])
    rdot = float(dp @ np.array([-150.0, 70.0, 0.0])) / float(np.linalg.norm(dp))
    assert math.isclose(c["rel_vel@los_x"], math.tanh(rdot / M.REL_VEL_REF_MS), abs_tol=1e-5)


# ---------------------------------------------------------------- 시간 미분

def test_first_step_has_zero_history():
    """판의 첫 관측: 각속도·가속도·행동 이력이 0."""
    st = State(DT)
    o = st(raw(own=((0, 0, 0), (30, 5, 40), (150, 20, -3))))
    assert np.all(o[list(FIRST_ZERO_IDX)] == 0.0)


def test_yaw_rate_sign_and_size():
    """오른쪽으로 10 deg/s 요잉하면 body r 이 +0.1745 rad/s (눈금 전)."""
    st = State(DT)
    for k in range(3):
        st(raw(own=((0, 0, 0), (0, 0, 10.0 * k * DT), (100, 0, 0))))
    assert math.isclose(st.rate[0, 2], math.radians(10.0), rel_tol=1e-5)
    assert abs(st.rate[0, 0]) < 1e-9 and abs(st.rate[0, 1]) < 1e-9
    c = st.channels(raw(own=((0, 0, 0), (0, 0, 10.0 * 2 * DT), (100, 0, 0))))
    assert math.isclose(c["own_rate@own_z"],
                        math.tanh(math.radians(10.0) / M.RATE_REF_RAD_S), abs_tol=1e-6)


def test_roll_rate_through_180_has_no_spike():
    """롤이 +-180 을 넘어가도 각속도가 튀지 않는다 (log-SO3)."""
    st = State(DT)
    for k in range(4):
        phi = 176.0 + 40.0 * k * DT            # 176, 178, 180(= -180), -178
        phi = (phi + 180.0) % 360.0 - 180.0
        st(raw(own=((0, 0, 0), (phi, 0, 0), (100, 0, 0))))
    # 원시 관측이 float32 라 각도에 1e-7 rad 가 얹히고, 0.05 초로 나누면 2e-6 rad/s 다.
    assert math.isclose(st.rate[0, 0], math.radians(40.0), rel_tol=1e-5), st.rate[0]


def test_acceleration_along_heading():
    """북쪽으로 가며 5 m/s^2 로 가속하면 hdg 좌표계 x 성분이 +."""
    st = State(DT)
    for k in range(3):
        st(raw(own=((0, 0, 0), (0, 0, 0), (200 + 5.0 * k * DT, 0, 0))))
    assert math.isclose(st.acc[0, 0], 5.0, rel_tol=1e-4)
    c = st.channels(raw(own=((0, 0, 0), (0, 0, 0), (200 + 10.0 * DT, 0, 0))))
    assert math.isclose(c["own_acc@hdg_x"], math.tanh(5.0 / M.ACC_REF_MS2), abs_tol=1e-4)


def test_action_history_most_recent_first():
    """`note_action` 한 수가 다음 관측 이력의 **맨 앞**이다 ( `push_action` 자리)."""
    st = State(DT)
    st(raw())
    seq = [(30.0, 0.0), (-30.0, 20.0), (0.0, -20.0)]
    for dh, dv in seq:
        st.note_action(_action(dh, dv))
        o = st(raw())
    h = o[list(HIST_IDX)].reshape(10, 2)
    want = [(0.0, -1.0), (-1.0, 1.0), (1.0, 0.0)] + [(0.0, 0.0)] * 7
    assert np.allclose(h, want), h


def test_history_is_cleared_by_position_jump():
    """채점기는 reset() 을 안 부른다.  위치가 튀면 이력·각속도·가속도까지 새 판이다."""
    st = State(DT)
    for k in range(30):
        st(raw(own=((200.0 * k * DT, 0, 0), (0, 0, 3.0 * k * DT), (200 + k, 0, 0)),
               opp=((900.0, 0, 0), (0, 0, 0), (100, 0, 0))))
        st.note_action(k % 9)
    assert not st.new_episode
    o = st(raw(own=((9000.0, 0, 0), (0, 0, 0), (200, 0, 0)),
               opp=((9500.0, 0, 0), (0, 0, 180), (-100, 0, 0))))
    assert st.new_episode and st.steps == 0
    assert np.all(o[list(FIRST_ZERO_IDX)] == 0.0)
    st(raw(own=((9010.0, 0, 0), (0, 0, 0), (200, 0, 0))))
    assert not st.new_episode


def test_accumulators_do_not_leak_between_episodes():
    a, b = State(DT), State(DT)
    run(a, 2.0, **ON_TARGET)
    a.note_action(8)
    a.reset()
    run(a, 0.5, **ON_TARGET)
    run(b, 0.5, **ON_TARGET)
    assert np.array_equal(a(raw(**ON_TARGET)), b(raw(**ON_TARGET)))


# ---------------------------------------------------------------- 오토파일럿 목표 (v1 과 같다)

def _at(yaw: float) -> np.ndarray:
    return raw(own=((0, 0, 0), (0, 0, yaw), (200, 0, 0)))


def test_cmd_error_zero_at_episode_start():
    o = State(DT)(_at(40.0))
    assert o[I["cmd_heading_err"]] == 0.0 and o[I["cmd_speed_err"]] == 0.0


def test_hold_action_freezes_target():
    st = State(DT)
    st(_at(0.0))
    st.note_action(_action(30.0, 0.0))
    st(_at(20.0))
    st.note_action(_action(0.0, 0.0))
    o = st(_at(25.0))
    assert math.isclose(o[I["cmd_heading_err"]], 5.0 / 30.0, abs_tol=1e-5)


def test_t_max_fallback_matches_the_task():
    from my_env_config import make_task
    assert State().t_max == make_task().t_max


def test_time_counts_down_to_zero():
    st = State(DT, 60.0)
    assert st.channels(raw())["t_remaining"] > 0.6
    run(st, 60.0)
    assert math.isclose(st.channels(raw())["t_remaining"], 0.0, abs_tol=1e-9)
    expect = 1.0 - math.exp(-60.0 / TIME_TAU_S)
    assert math.isclose(State(DT, 60.0).channels(raw())["t_remaining"], expect,
                        abs_tol=1e-6)


# ---------------------------------------------------------------- 견고성

def test_channels_is_read_only():
    st = State(DT)
    run(st, 1.0, **ON_TARGET)
    st.note_action(3)
    before = (st.dmg_to_opp, dict(st.track), st.steps, st._cmd,
              st.rate.copy(), st.acc.copy(), st.hist.copy())
    for _ in range(5):
        st.channels(raw(**ON_TARGET))
    after = (st.dmg_to_opp, dict(st.track), st.steps, st._cmd,
             st.rate.copy(), st.acc.copy(), st.hist.copy())
    assert all((np.array_equal(x, y) if isinstance(x, np.ndarray) else x == y)
               for x, y in zip(before, after))


def test_shape_range_and_finiteness():
    st = State(DT)
    rng = np.random.default_rng(0)
    for k in range(500):
        o = st(raw(own=(rng.uniform(-5e3, 5e3, 3), rng.uniform(-180, 180, 3),
                        rng.uniform(-400, 400, 3)),
                   opp=(rng.uniform(-5e3, 5e3, 3), rng.uniform(-180, 180, 3),
                        rng.uniform(-400, 400, 3))))
        st.note_action(k % 9)
        assert o.shape == (DIM,) and o.dtype == np.float32
        assert np.all(np.isfinite(o))
        assert np.all(o >= -1.0) and np.all(o <= 1.0)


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
    same = dict(own=((0, 0, 0), (0, 0, 0), (0, 0, 0)),
                opp=((0, 0, 0), (0, 0, 0), (0, 0, 0)))
    assert np.all(np.isfinite(st(raw(**same))))
    vertical = dict(own=((0, 0, 0), (0, 89.9, 0), (0, 0, -200)),
                    opp=((0, 0, -500), (0, 0, 0), (0, 0, 200)))
    assert np.all(np.isfinite(st(raw(**vertical))))


# ---------------------------------------------------------------- 늘린 블록 (A ~ D)

def test_v1_block_is_exactly_v1():
    """A 블록은 v1 `State` 를 따로 돌린 것과 **비트 단위로** 같다 (판 점프 포함)."""
    import my_observation as V1
    a, b = State(DT), V1.State(DT)
    rng = np.random.default_rng(3)
    for k in range(120):
        if k == 70:                                   # 새 판 (위치 점프)
            base = np.array([9000.0, 0.0, 0.0])
        elif k == 0:
            base = np.zeros(3)
        base = base + np.array([200.0 * DT, 0.0, 0.0])
        kw = dict(own=(base, (20 * math.sin(k / 9), 2, 3 * k * DT), (200, 5, 0)),
                  opp=(base + (700, 300 * math.cos(k / 13), 0), (-10, 1, 180 - k * DT),
                       (-150, 20, 0)))
        va, vb = a(raw(**kw)), b(raw(**kw))
        act = int(rng.integers(9))
        a.note_action(act)
        b.note_action(act)
        assert np.array_equal(va[M.V10:M.TACT0], vb[list(M.V1_IDX)]), k


def test_g_meter_level_and_rolled():
    """등속 수평이면 하중배수 (0, 0, 1).  오른쪽 90 도 롤로 등속이면 (0, -1, 0) --
    비력이 중력의 반대(위)이고, 위는 이 자세의 body -y (왼쪽 날개) 쪽이다."""
    for roll, want in ((0.0, (0.0, 0.0, 1.0)), (90.0, (0.0, -1.0, 0.0))):
        st = State(DT)
        for k in range(3):
            st(raw(own=((200.0 * k * DT, 0, 0), (roll, 0, 0), (200, 0, 0))))
        c = st.channels(raw(own=((400.0 * DT, 0, 0), (roll, 0, 0), (200, 0, 0))))
        got = (c["g_own_x"], c["g_own_y"], c["g_own_z"])
        exp = (math.tanh(want[0] / M.G_REF_X), math.tanh(want[1] / M.G_REF_Y),
               math.tanh(want[2] / M.G_REF_Z))
        assert np.allclose(got, exp, atol=1e-5), (roll, got, exp)


def test_turn_radius_straight_and_turning():
    st = State(DT)
    for k in range(3):
        st(raw(own=((200.0 * k * DT, 0, 0), (0, 0, 0), (200, 0, 0))))
    assert math.isclose(st.channels(raw(own=((400 * DT, 0, 0), (0, 0, 0), (200, 0, 0))))
                        ["turn_radius_own"], -1.0, abs_tol=1e-6)
    # 반경 1,500 m 등속 원운동: 속도 200 m/s, 각속도 200 / 1500 rad/s
    st, w = State(DT), 200.0 / 1500.0
    for k in range(4):
        th = w * k * DT
        st(raw(own=((1500 * math.sin(th), 1500 * (1 - math.cos(th)), 0),
                    (0, 0, math.degrees(th)),
                    (200 * math.cos(th), 200 * math.sin(th), 0))))
    assert abs(st.channels(raw(own=((1500 * math.sin(3 * w * DT),
                                     1500 * (1 - math.cos(3 * w * DT)), 0),
                                    (0, 0, math.degrees(3 * w * DT)),
                                    (200 * math.cos(3 * w * DT),
                                     200 * math.sin(3 * w * DT), 0))))
               ["turn_radius_own"]) < 0.02


def test_alt_cmd_err_reads_the_sink():
    """판 첫 고도가 목표다.  60 m 가라앉으면 +tanh(60/30)."""
    st = State(DT)
    st(raw(own=((0, 0, -6000.0), (0, 0, 0), (200, 0, 0))))
    o = st(raw(own=((200 * DT, 0, -5940.0), (0, 0, 0), (200, 0, 0))))
    assert math.isclose(o[I["alt_cmd_err"]], math.tanh(60.0 / M.ALT_ERR_REF_M), abs_tol=1e-5)


def test_prediction_and_threat():
    """같은 속도로 정면 600 m 앞: 1 초 뒤에도 정면, 상대 body 에서 나는 정후방."""
    c = snap(own=((0, 0, 0), (0, 0, 0), (200, 0, 0)),
             opp=((600, 0, 0), (0, 0, 0), (200, 0, 0)))
    assert math.isclose(c["pred1_own_x"], 1.0, abs_tol=1e-6)
    assert math.isclose(c["pred1_hdg_x"], 1.0, abs_tol=1e-6)
    assert math.isclose(c["pred1_threat_x"], -1.0, abs_tol=1e-6)
    assert math.isclose(c["pred2_dist"], c["range"], abs_tol=1e-6)


def test_cpa_head_on():
    """정면으로 400 m/s 접근, 800 m: 최근접 2 초 뒤, 거리 0."""
    c = snap(own=((0, 0, 0), (0, 0, 0), (200, 0, 0)),
             opp=((800, 0, 0), (0, 0, 180), (-200, 0, 0)))
    assert math.isclose(c["t_cpa"], math.tanh(2.0 / M.TCPA_REF_S), abs_tol=1e-5)
    assert math.isclose(c["d_cpa"], 1.0, abs_tol=1e-5)
    assert math.isclose(c["inv_ttc"], math.tanh(M.TTC_REF_S * 400.0 / 800.0), abs_tol=1e-5)


def test_tactical_scalars():
    """꼬리를 물고 600 m: 조준 정밀도 1, 상대 조준 -1 쪽, 추격 점수 = 2 (1 - 600/3000) - 1."""
    c = snap(own=((0, 0, -6096.0), (0, 0, 0), (200, 0, 0)),
             opp=((600, 0, -6096.0), (0, 0, 0), (200, 0, 0)))
    assert math.isclose(c["aim_own"], 1.0, abs_tol=1e-5)
    assert c["aim_opp"] < -0.99
    assert math.isclose(c["pursuit"], 2.0 * (1 - 600 / 3000) - 1.0, abs_tol=1e-5)
    assert math.isclose(c["alt_margin_own"], math.tanh(1.0), abs_tol=1e-5)
    assert c["dmg_dealt"] == -1.0


def test_attitude_vectors():
    """상대 기수를 내 기수 수평 좌표계로: 상대가 오른쪽 90 도로 날면 (0, 1, 0)."""
    c = snap(own=((0, 0, 0), (0, 0, 30), (100, 0, 0)),
             opp=((500, 0, 0), (0, 0, 120), (100, 0, 0)))
    assert np.allclose([c["opp_nose@hdg_x"], c["opp_nose@hdg_y"], c["opp_nose@hdg_z"]],
                       [0, 1, 0], atol=1e-5)
    # 양력 방향: 수평이면 위(-z)
    assert math.isclose(c["own_lift@hdg_z"], -1.0, abs_tol=1e-6)


def test_memory_is_an_exponential_average():
    """기억 칸: 거리 변화율이 -100 m/s 로 일정하면 0.5 s 평균은 n 스텝 뒤
    -100 (1 - (1-a)^n) 이다 (a = 1 - exp(-dt/0.5)).  판 첫 스텝은 0."""
    st = State(DT)
    n = 30
    for k in range(n + 1):
        o = st(raw(own=((200.0 * k * DT, 0, 0), (0, 0, 0), (200, 0, 0)),
                   opp=((2000.0 + 100.0 * k * DT, 0, 0), (0, 0, 0), (100, 0, 0))))
        if k == 0:
            assert o[I["mem0.5_range_rate"]] == 0.0
    a = 1.0 - math.exp(-DT / 0.5)
    want = -100.0 * (1.0 - (1.0 - a) ** n)
    assert math.isclose(o[I["mem0.5_range_rate"]], math.tanh(want / 250.0), abs_tol=1e-5)
    a2 = 1.0 - math.exp(-DT / 2.0)
    want2 = -100.0 * (1.0 - (1.0 - a2) ** n)
    assert math.isclose(o[I["mem2_range_rate"]], math.tanh(want2 / 250.0), abs_tol=1e-5)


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
