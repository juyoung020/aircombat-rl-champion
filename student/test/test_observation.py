"""관측 49차원 검증."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aircombat_gym.wvr import obs as O

from my_observation import (
    DIM, FLAT_DAMAGE, MUZZLE_MS, NAMES, TIME_TAU_S, TRACK_LOCK_S,
    WEZ_CONE_DEG, WEZ_R_MAX_M, WEZ_R_MIN_M, State,
    action_deltas, body_from_world,
)

DT = 1.0 / 20.0


def raw(own=((0, 0, 0), (0, 0, 0), (100, 0, 0)),
        opp=((500, 0, 0), (0, 0, 0), (100, 0, 0))) -> np.ndarray:
    """(위치, 자세, 속도) 두 쌍(NED/deg) -> 39채널 원시 관측(ENU/rad)."""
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
    """누적 없이 순간값만."""
    return State(DT).channels(raw(**kw))


def at_deg(deg: float, d: float = 500.0) -> dict[str, float]:
    """적을 내 기수에서 `deg` 만큼 오른쪽(E)으로 벌려 놓는다."""
    return snap(opp=((d * math.cos(math.radians(deg)),
                      d * math.sin(math.radians(deg)), 0), (0, 0, 0), (100, 0, 0)))


def run(st: State, seconds: float, **kw) -> None:
    """`seconds` 만큼 누적시킨다."""
    o = raw(**kw)
    if st._first:
        st(o)
    for _ in range(int(round(seconds / DT))):
        st(o)


def test_rotation_is_orthonormal():
    for rot in [(0, 0, 0), (30, -10, 120), (-90, 45, -170), (180, 0, 0)]:
        m = body_from_world(*rot)
        assert np.allclose(m @ m.T, np.eye(3), atol=1e-9), rot
        assert math.isclose(float(np.linalg.det(m)), 1.0, abs_tol=1e-9), rot


def test_body_axes_convention():
    """yaw=0 이면 기수가 +N, 우익이 +E, 배가 +D."""
    w2b = body_from_world(0, 0, 0)
    assert np.allclose(w2b @ np.array([1.0, 0, 0]), [1, 0, 0])
    assert np.allclose(w2b @ np.array([0, 1.0, 0]), [0, 1, 0])
    assert np.allclose(w2b @ np.array([0, 0, 1.0]), [0, 0, 1])


def test_enu_ned_roundtrip():
    """`raw()` 가 ENU 로 넣은 것을 `State` 가 NED 로 되돌린다."""
    d = O.unpack(raw(own=((100, 200, -300), (10, 20, 30), (40, 50, -60))))
    pos, rot, vel = State._plane(d, "own")
    assert np.allclose(pos, [100, 200, -300])
    assert np.allclose(rot, [10, 20, 30])
    assert np.allclose(vel, [40, 50, -60])


def test_quadrants():
    d = 500.0
    cases = {
        "내가 뒤를 잡음": ((0, (d, 0, 0), 0), (+1, -1)),
        "뒤를 잡힘":      ((0, (-d, 0, 0), 0), (-1, +1)),
        "정면 교전":      ((0, (d, 0, 0), 180), (+1, +1)),
        "분리 중":        ((0, (-d, 0, 0), 180), (-1, -1)),
    }
    for name, ((yaw_own, pos_opp, yaw_opp), (e_own, e_opp)) in cases.items():
        o = snap(own=((0, 0, 0), (0, 0, yaw_own), (100, 0, 0)),
                 opp=(pos_opp, (0, 0, yaw_opp), (100, 0, 0)))
        assert math.isclose(o["los_own_fwd"], e_own, abs_tol=1e-5), f"{name} own"
        assert math.isclose(o["los_opp_fwd"], e_opp, abs_tol=1e-5), f"{name} opp"


def test_right_and_left():
    right = snap(opp=((0, 500.0, 0), (0, 0, 0), (100, 0, 0)))
    left = snap(opp=((0, -500.0, 0), (0, 0, 0), (100, 0, 0)))
    assert math.isclose(right["los_own_right"], +1.0, abs_tol=1e-5)
    assert math.isclose(left["los_own_right"], -1.0, abs_tol=1e-5)


def test_roll_moves_target_within_body_frame():
    """고도차 0 이어도 롤하면 body frame 성분이 움직인다 -- 뱅크 정보."""
    tgt = ((0, 500.0, 0), (0, 0, 0), (100, 0, 0))
    level = snap(own=((0, 0, 0), (0, 0, 0), (100, 0, 0)), opp=tgt)
    rolled = snap(own=((0, 0, 0), (90, 0, 0), (100, 0, 0)), opp=tgt)


    assert math.isclose(level["los_own_right"], +1.0, abs_tol=1e-5)
    assert math.isclose(level["los_own_down"], 0.0, abs_tol=5e-3)

    assert math.isclose(rolled["los_own_right"], 0.0, abs_tol=5e-3)
    assert math.isclose(rolled["los_own_down"], -1.0, abs_tol=1e-5)


def test_aim_is_linear_so_the_30_deg_edge_keeps_resolution():
    """1 도 WEZ 전제의 압축을 뺐다.  sin 그대로라 30 도 경계에서 기울기가 0.87."""
    for deg in (0.0, 1.0, 15.0, 30.0, 60.0, 90.0):
        assert math.isclose(at_deg(deg)["los_own_right"],
                            math.sin(math.radians(deg)), abs_tol=1e-5), deg
    assert math.isclose(at_deg(-20.0)["los_own_right"],
                        -at_deg(20.0)["los_own_right"], abs_tol=1e-9)


def test_closure_sign():
    closing = snap(own=((0, 0, 0), (0, 0, 0), (100, 0, 0)),
                   opp=((800, 0, 0), (0, 0, 0), (-100, 0, 0)))
    opening = snap(own=((0, 0, 0), (0, 0, 0), (-100, 0, 0)),
                   opp=((800, 0, 0), (0, 0, 0), (100, 0, 0)))
    assert closing["closure"] < 0.0
    assert opening["closure"] > 0.0


def test_closure_keeps_tail_chase_resolution():
    """꼬리 추격의 50 m/s 가 0.2 -- tanh(50/250)."""
    o = snap(own=((0, 0, 0), (0, 0, 0), (0, 0, 0)),
             opp=((800, 0, 0), (0, 0, 0), (50, 0, 0)))
    assert math.isclose(o["closure"], math.tanh(0.2), abs_tol=1e-5)


def test_lead_offset_zero_on_collision_course():
    o = snap(own=((0, 0, 0), (0, 0, 0), (100, 0, 0)),
             opp=((800, 0, 0), (0, 0, 0), (-100, 0, 0)))
    assert math.isclose(o["lead_offset"], 0.0, abs_tol=1e-9)


def test_lead_offset_of_a_crossing_target():
    """800 m 앞을 200 m/s 로 가로지르면 조준점은 atan(200/1050) = 10.8 도 앞선다."""
    o = snap(own=((0, 0, 0), (0, 0, 0), (0, 0, 0)),
             opp=((800, 0, 0), (0, 0, 0), (0, 200, 0)))
    expect = math.degrees(math.atan2(200.0, MUZZLE_MS)) / WEZ_CONE_DEG
    assert math.isclose(o["lead_offset"], expect, abs_tol=1e-5)


def test_lead_offset_does_not_depend_on_range():
    near = snap(own=((0, 0, 0), (0, 0, 0), (0, 0, 0)),
                opp=((400, 0, 0), (0, 0, 0), (0, 200, 0)))
    far = snap(own=((0, 0, 0), (0, 0, 0), (0, 0, 0)),
               opp=((1200, 0, 0), (0, 0, 0), (0, 200, 0)))
    assert math.isclose(near["lead_offset"], far["lead_offset"], abs_tol=1e-5)


def test_opp_fwd_is_linear_in_angle():
    """상대 기수에서 나까지 30 도면 2/3, 90 도면 0, 정후방 -1."""
    for deg, expect in [(0.0, 1.0), (30.0, 2.0 / 3.0), (90.0, 0.0), (180.0, -1.0)]:
        me = (500.0 * math.cos(math.radians(deg)),
              500.0 * math.sin(math.radians(deg)), 0)
        o = snap(own=(me, (0, 0, 0), (100, 0, 0)),
                 opp=((0, 0, 0), (0, 0, 0), (100, 0, 0)))
        assert math.isclose(o["los_opp_fwd"], expect, abs_tol=1e-4), deg


def test_opp_right_and_down_like_own_side():
    """상대 body 프레임의 오른쪽 / 아래 성분.  정후방에서도 흔들리지 않는다."""
    level = ((0, 0, 0), (0, 0, 0), (100, 0, 0))
    right = snap(own=((0, 500.0, 0), (0, 0, 0), (100, 0, 0)), opp=level)
    left = snap(own=((0, -500.0, 0), (0, 0, 0), (100, 0, 0)), opp=level)
    rolled = snap(own=((0, 500.0, 0), (0, 0, 0), (100, 0, 0)),
                  opp=((0, 0, 0), (90, 0, 0), (100, 0, 0)))
    tail = snap(own=((-500.0, 0, 0), (0, 0, 0), (100, 0, 0)), opp=level)
    assert math.isclose(right["los_opp_right"], 1.0, abs_tol=1e-5)
    assert math.isclose(left["los_opp_right"], -1.0, abs_tol=1e-5)
    assert math.isclose(rolled["los_opp_down"], -1.0, abs_tol=1e-5)
    assert math.isclose(rolled["los_opp_right"], 0.0, abs_tol=5e-3)
    assert abs(tail["los_opp_right"]) < 1e-5 and abs(tail["los_opp_down"]) < 1e-5


def test_opponent_facing_channel():
    d = 500.0
    head_on = snap(opp=((d, 0, 0), (0, 0, 180), (100, 0, 0)))
    tail = snap(opp=((d, 0, 0), (0, 0, 0), (100, 0, 0)))
    assert math.isclose(head_on["los_opp_fwd"], +1.0, abs_tol=1e-5)
    assert math.isclose(tail["los_opp_fwd"], -1.0, abs_tol=1e-5)


ON_TARGET = dict(own=((0, 0, 0), (0, 0, 0), (100, 0, 0)),
                 opp=((WEZ_R_MIN_M + 100.0, 0, 0), (0, 0, 180), (-100, 0, 0)))


def test_hp_needs_track_lock_before_damage():
    """환경 회계 그대로: lock 이전에는 피해가 0 이다 (`envs/base.py:236-243`)."""
    st = State(DT)
    st(raw(**ON_TARGET))
    run(st, TRACK_LOCK_S * 0.9, **ON_TARGET)
    assert st.dmg_to_opp == 0.0
    run(st, 1.0, **ON_TARGET)
    assert st.dmg_to_opp > 0.0


def test_hp_track_resets_when_solution_breaks():
    """해법이 끊기면 track 이 0 부터 다시다.  0.9초 유지는 반복해도 값이 없다."""
    st = State(DT)
    st(raw(**ON_TARGET))
    off = dict(opp=((300.0, 3000.0, 0), (0, 0, 0), (100, 0, 0)))
    for _ in range(6):
        run(st, TRACK_LOCK_S * 0.9, **ON_TARGET)
        run(st, 0.2, **off)
    assert st.dmg_to_opp == 0.0


def test_hp_damage_rate_matches_flat_damage():
    """lock 이후에는 초당 FLAT_DAMAGE 만큼 정확히 깎인다."""
    st = State(DT)
    st(raw(**ON_TARGET))
    run(st, TRACK_LOCK_S + 2.0, **ON_TARGET)

    assert math.isclose(st.dmg_to_opp, FLAT_DAMAGE * 2.0,
                        abs_tol=FLAT_DAMAGE * DT * 1.5)


def test_hp_intact_outside_range():
    st = State(DT)
    far = dict(opp=((5000.0, 0, 0), (0, 0, 180), (100, 0, 0)))
    run(st, 5.0, **far)
    assert st.dmg_to_opp == 0.0


def test_wez_channel_crosses_zero_at_cone_edge():
    """사거리 안에서 리드각 30 도가 0.  안쪽 +, 바깥 -  (`engagement.py:155`)."""
    for deg, expect in [(0.0, 1.0), (15.0, 0.5), (30.0, 0.0),
                        (45.0, -0.5), (60.0, -1.0), (120.0, -1.0)]:
        assert math.isclose(at_deg(deg)["wez_own"], expect, abs_tol=1e-4), deg


def test_wez_channel_is_minus_one_out_of_range():
    for d, expect in [(WEZ_R_MIN_M - 1, -1.0), (WEZ_R_MIN_M + 1, 1.0),
                      (WEZ_R_MAX_M - 1, 1.0), (WEZ_R_MAX_M + 1, -1.0)]:
        assert math.isclose(at_deg(0.0, d)["wez_own"], expect, abs_tol=1e-4), d


def test_wez_channel_sign_is_the_damage_gate():
    """0 이상이면 딜 조건을 충족한다 -- HP 누적에 쓰는 `in_wez` 판정과 같다."""
    rng = np.random.default_rng(1)
    for _ in range(300):
        kw = dict(own=(rng.uniform(-2e3, 2e3, 3), rng.uniform(-60, 60, 3),
                       rng.uniform(-300, 300, 3)),
                  opp=(rng.uniform(-2e3, 2e3, 3), rng.uniform(-60, 60, 3),
                       rng.uniform(-300, 300, 3)))
        d = O.unpack(raw(**kw))
        g = State._geometry(State._plane(d, "own"), State._plane(d, "opp"))
        c = snap(**kw)
        assert (c["wez_own"] >= 0.0) == g["in_wez_own"], kw
        assert (c["wez_opp"] >= 0.0) == g["in_wez_opp"], kw


def test_wez_opp_mirrors_wez_own():
    """자리를 바꾸면 내 WEZ 와 상대 WEZ 가 서로 바뀐다."""
    a = ((0, 0, 0), (10, 5, 20), (150, 20, 0))
    b = ((600, 300, 0), (-30, 0, 200), (-100, 60, 0))
    assert math.isclose(snap(own=a, opp=b)["wez_own"],
                        snap(own=b, opp=a)["wez_opp"], abs_tol=1e-5)


def test_track_channels_show_lock_progress_both_sides():
    """정면 교전은 서로의 WEZ 안이다.  둘 다 1 초에 걸쳐 0 -> 1."""
    st = State(DT)
    st(raw(**ON_TARGET))
    run(st, TRACK_LOCK_S * 0.5, **ON_TARGET)
    c = st.channels(raw(**ON_TARGET))
    assert math.isclose(c["track_own"], 0.5, abs_tol=DT), c["track_own"]
    assert math.isclose(c["track_opp"], 0.5, abs_tol=DT), c["track_opp"]
    run(st, TRACK_LOCK_S, **ON_TARGET)
    c = st.channels(raw(**ON_TARGET))
    assert c["track_own"] == 1.0 and c["track_opp"] == 1.0


def test_track_channel_drops_to_zero_when_broken():
    st = State(DT)
    st(raw(**ON_TARGET))
    run(st, TRACK_LOCK_S * 0.9, **ON_TARGET)
    off = dict(opp=((300.0, 3000.0, 0), (0, 0, 0), (100, 0, 0)))
    run(st, 0.2, **off)
    assert st.channels(raw(**off))["track_own"] == 0.0


def test_lead_offset_sign_and_clip():
    """반대로 가로지르면 부호가 바뀌고, 30 도를 넘으면 잘린다."""
    def cross(v):
        return snap(own=((0, 0, 0), (0, 0, 0), (0, 0, 0)),
                    opp=((800, 0, 0), (0, 0, 0), (0, v, 0)))["lead_offset"]
    assert cross(200.0) > 0.0
    assert math.isclose(cross(-200.0), -cross(200.0), abs_tol=1e-6)
    assert cross(3000.0) == 1.0          # atan(3000/1050) = 71 도


def test_position_jump_starts_a_new_episode():
    """채점기는 판 시작을 알려주지 않는다.  위치가 튀면 새 판으로 보고 누적을 버린다."""
    st = State(DT)
    run(st, TRACK_LOCK_S + 1.0, **ON_TARGET)
    assert st.dmg_to_opp > 0.0 and not st.new_episode
    far = dict(own=((5000.0, 0, 0), (0, 0, 0), (100, 0, 0)),
               opp=((5250.0, 0, 0), (0, 0, 180), (-100, 0, 0)))
    st(raw(**far))
    assert st.new_episode
    assert st.dmg_to_opp == 0.0 and st.steps == 0
    st(raw(**far))
    assert not st.new_episode


def _action(dh: float, dv: float) -> int:
    return next(a for a in range(9) if action_deltas(a) == (dh, dv))


def _at(yaw: float) -> np.ndarray:
    """기수 `yaw` 도, 200 m/s, 원점.  위치가 안 바뀌므로 새 판으로 안 본다."""
    return raw(own=((0, 0, 0), (0, 0, yaw), (200, 0, 0)))


def test_action_deltas_match_env_decode():
    """행동 해석이 환경 `decode()` 와 같다."""
    from my_env_config import make_task
    env = make_task()
    for a in range(env.action_space.n):
        assert action_deltas(a) == env.decode(a)[:2], a


def test_cmd_error_zero_at_episode_start():
    """리셋 직후 목표 = 현재 (`aircraft.py:55-56`)."""
    o = State(DT)(_at(40.0))
    assert o[NAMES.index("cmd_heading_err")] == 0.0
    assert o[NAMES.index("cmd_speed_err")] == 0.0


def test_turn_action_puts_target_ahead():
    """델타가 0 이 아니면 목표 = 지금 + 델타 (`aircraft.py:66-69`)."""
    st = State(DT)
    st(_at(0.0))
    st.note_action(_action(30.0, 20.0))
    o = st(_at(0.0))
    assert math.isclose(o[NAMES.index("cmd_heading_err")], 1.0, abs_tol=1e-5)
    assert math.isclose(o[NAMES.index("cmd_speed_err")], 1.0, abs_tol=1e-5)


def test_hold_action_freezes_target():
    """0 델타는 목표를 다시 잡지 않고 얼린다 -- 그래서 이 채널이 필요하다."""
    st = State(DT)
    st(_at(0.0))
    st.note_action(_action(30.0, 0.0))            # 목표 30 도
    st(_at(20.0))
    st.note_action(_action(0.0, 0.0))             # 유지 -> 목표 30 도 그대로
    o = st(_at(25.0))
    assert math.isclose(o[NAMES.index("cmd_heading_err")], 5.0 / 30.0, abs_tol=1e-5)


def test_t_max_fallback_matches_the_task():
    """채점은 `Policy(weights)` 로 t_max 없이 만든다.  폴백이 태스크와 같아야 한다."""
    from my_env_config import make_task
    assert State().t_max == make_task().t_max


def test_bank_channels_are_a_point_on_the_circle():
    """뱅크각을 sin·cos 로 준다.  뒤집힌 자세도 구분되고 +-180 에서 안 튄다."""
    for deg, sin_, cos_ in [(0.0, 0.0, 1.0), (90.0, 1.0, 0.0), (-90.0, -1.0, 0.0),
                            (180.0, 0.0, -1.0), (30.0, 0.5, 0.866), (150.0, 0.5, -0.866)]:
        o = snap(own=((0, 0, 0), (deg, 0, 0), (100, 0, 0)))
        assert math.isclose(o["own_bank_sin"], sin_, abs_tol=1e-3), deg
        assert math.isclose(o["own_bank_cos"], cos_, abs_tol=1e-3), deg


def test_reset_clears_accumulators():
    st = State(DT)
    run(st, 2.0, **ON_TARGET)
    assert st.dmg_to_opp > 0.0
    st.reset()
    assert st.dmg_to_opp == 0.0 and st.dmg_to_own == 0.0
    assert st._yaw_hist == []


def test_accumulators_do_not_leak_between_episodes():
    """리셋을 부르면 이전 판의 HP·유형이 새 판으로 새지 않는다."""
    a, b = State(DT), State(DT)
    run(a, 2.0, **ON_TARGET)
    a.reset()
    run(a, 0.5, **ON_TARGET)
    run(b, 0.5, **ON_TARGET)
    assert np.allclose(a(raw(**ON_TARGET)), b(raw(**ON_TARGET)))


def test_shape_range_and_finiteness():
    st = State(DT)
    rng = np.random.default_rng(0)
    for _ in range(500):
        o = st(raw(own=(rng.uniform(-5e3, 5e3, 3), rng.uniform(-180, 180, 3),
                        rng.uniform(-400, 400, 3)),
                   opp=(rng.uniform(-5e3, 5e3, 3), rng.uniform(-180, 180, 3),
                        rng.uniform(-400, 400, 3))))
        assert o.shape == (DIM,) and o.dtype == np.float32
        assert np.all(np.isfinite(o))
        assert np.all(o >= -1.0 - 1e-6) and np.all(o <= 1.0 + 1e-6)


def test_survives_corrupt_input():
    """어떤 채널이 NaN/inf 여도 유한한 49차원이 나온다."""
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
    knife = dict(opp=((500.0, 0, 0), (90, 0, 0), (200, 0, 0)))
    assert np.all(np.isfinite(st(raw(**knife))))


def test_time_is_absolute_seconds_not_a_fraction():
    """같은 '90초 남음' 이면 판 길이와 무관하게 같은 값이어야 한다."""
    def after(t_max, secs):
        st = State(DT, t_max)
        run(st, secs)
        return st.channels(raw())["t_remaining"]
    expect = 1.0 - math.exp(-90.0 / TIME_TAU_S)
    for t_max in (180.0, 300.0, 600.0):
        assert math.isclose(after(t_max, t_max - 90.0), expect, abs_tol=1e-6), t_max


def test_time_counts_down_to_zero():
    st = State(DT, 60.0)
    assert st.channels(raw())["t_remaining"] > 0.6
    run(st, 60.0)
    assert math.isclose(st.channels(raw())["t_remaining"], 0.0, abs_tol=1e-9)
    run(st, 10.0)
    assert st.channels(raw())["t_remaining"] == 0.0


def test_time_resets_with_episode():
    st = State(DT, 120.0)
    run(st, 30.0)
    mid = st.channels(raw())["t_remaining"]
    st.reset()
    assert st.steps == 0
    assert st.channels(raw())["t_remaining"] > mid


def test_channels_is_read_only():
    """읽기 접근자가 누적을 건드리면 안 된다."""
    st = State(DT)
    run(st, 1.0, **ON_TARGET)
    before = (st.dmg_to_opp, st.dmg_to_own, dict(st.track), st.opp_turn, st.steps,
              st._cmd)
    for _ in range(5):
        st.channels(raw(**ON_TARGET))
    assert (st.dmg_to_opp, st.dmg_to_own, dict(st.track), st.opp_turn, st.steps,
            st._cmd) == before


ALLOWED = {f"{w}_{k}" for w in ("own", "opp")
           for k in ("x", "y", "h", "phi", "theta", "psi", "vx", "vy", "vz")}


class _Tracking(dict):
    """읽은 키를 기록하는 dict."""

    read: set

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        object.__setattr__(self, "read", set())

    def __getitem__(self, k):
        self.read.add(k)
        return super().__getitem__(k)


def test_uses_only_the_nine_server_values():
    """49 채널(`DIM`) 전부가 서버 9 개 값에서만 나와야 한다.

    `ALLOWED` 가 그 9 개다 -- 기체당 위치(x,y,h)·자세(phi,theta,psi)·속도(vx,vy,vz).
    실제 교전 서버의 `PlaneInfo` 가 기체당 그것만 주므로, 시뮬에만 있는 채널
    (`own_health`, 각속도 `p,q,r` 등)을 하나라도 읽으면 채점 때 값이 달라진다.
    """
    import my_observation as mod
    orig, boxes = mod.O.unpack, []

    def spy(x):
        d = _Tracking(orig(x))
        boxes.append(d)
        return d

    mod.O.unpack = spy
    try:
        st = State(DT, 120.0)
        for _ in range(40):
            st(raw(**ON_TARGET))
        st.channels(raw(**ON_TARGET))
    finally:
        mod.O.unpack = orig

    used = set().union(*(b.read for b in boxes))
    forbidden = used - ALLOWED
    assert not forbidden, f"서버에 없는 채널을 읽었다: {sorted(forbidden)}"
    assert used == ALLOWED, f"안 쓴 채널: {sorted(ALLOWED - used)}"


def test_hp_does_not_read_environment_health():
    """환경의 health 가 바뀌어도 우리 HP 는 안 변한다 -- 수식으로 만들기 때문."""
    a, b = raw(**ON_TARGET), raw(**ON_TARGET)
    b[O.index("own_health")] = 0.1
    b[O.index("opp_health")] = 0.2
    sa, sb = State(DT, 120.0), State(DT, 120.0)
    for _ in range(20):
        sa(a)
        sb(b)
    assert np.array_equal(sa(a), sb(b))


def test_names_match_dim():
    assert len(NAMES) == DIM == State.dim
    assert len(set(NAMES)) == DIM
    assert len(snap()) == DIM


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
