"""JSBSim 프로퍼티 채널 목록 -- torch 포팅 대조용으로 무엇을 저장할지 한 곳에.

`collect_reference.py` 와 `measure_dynamics.py` 가 같이 쓴다.  여기서 고르는 기준은
**torch 포팅이 틀렸을 때 어느 항에서 틀렸는지 바로 짚을 수 있는가** 하나다.  그래서
최종 상태만이 아니라 중간값(공력계수 40 개, 축별 힘·모멘트, FLCS 내부 신호, 엔진
내부 상태)을 전부 같은 행에 넣는다.

한 행 = 한 물리 스텝(1/120 s) 직후의 **자기완결적 스냅샷**이다.  JSBSim 의 프레임
실행 순서가

    propagate(적분) -> input -> inertial -> atmosphere -> winds -> systems/FCS
    -> auxiliary -> propulsion -> aerodynamics -> ground -> external -> mass
    -> accelerations

이므로, `run()` 직후에 읽으면 위치/자세/속도는 **이번 프레임에서 적분된 값**이고
힘·계수·가속도는 **그 상태에서 계산된 값**이다.  즉 k 행의 가속도가 k+1 행의 상태를
만든다.  포팅 검증은 "k 행의 상태+명령을 넣어 k 행의 힘이 재현되는가", 그 다음
"k+1 행의 상태가 재현되는가" 두 단계로 쪼개면 된다.
"""
from __future__ import annotations

# --- 시간 -------------------------------------------------------------------
T = [
    ("t", "simulation/sim-time-sec"),
]

# --- 위치·자세·속도 (적분되는 것들) -----------------------------------------
# NOTE: JSBSim 은 내부적으로 쿼터니언을 적분하지만 쿼터니언 성분은 프로퍼티로
# 노출되지 않는다 (attitude/q0..q3 없음).  오일러각만 읽을 수 있다.
STATE = [
    ("lat_geod_deg", "position/lat-geod-deg"),
    ("lon_deg", "position/long-gc-deg"),
    ("h_sl_ft", "position/h-sl-ft"),
    ("ecef_x_ft", "position/ecef-x-ft"),
    ("ecef_y_ft", "position/ecef-y-ft"),
    ("ecef_z_ft", "position/ecef-z-ft"),
    ("phi_rad", "attitude/phi-rad"),
    ("theta_rad", "attitude/theta-rad"),
    ("psi_rad", "attitude/psi-rad"),
    ("u_fps", "velocities/u-fps"),
    ("v_fps", "velocities/v-fps"),
    ("w_fps", "velocities/w-fps"),
    ("p_rad_s", "velocities/p-rad_sec"),
    ("q_rad_s", "velocities/q-rad_sec"),
    ("r_rad_s", "velocities/r-rad_sec"),
    ("pi_rad_s", "velocities/pi-rad_sec"),     # 관성계 기준 각속도
    ("qi_rad_s", "velocities/qi-rad_sec"),
    ("ri_rad_s", "velocities/ri-rad_sec"),
    ("vn_fps", "velocities/v-north-fps"),
    ("ve_fps", "velocities/v-east-fps"),
    ("vd_fps", "velocities/v-down-fps"),
    ("hdot_fps", "velocities/h-dot-fps"),
    ("vt_fps", "velocities/vt-fps"),
    ("mach", "velocities/mach"),
    ("vc_kts", "velocities/vc-kts"),           # 교정대기속도
    ("phidot_rad_s", "velocities/phidot-rad_sec"),
    ("thetadot_rad_s", "velocities/thetadot-rad_sec"),
    ("psidot_rad_s", "velocities/psidot-rad_sec"),
    ("gamma_rad", "flight-path/gamma-rad"),
    ("track_rad", "flight-path/psi-gt-rad"),
]

# --- 공기역학 상태 -----------------------------------------------------------
AERO_STATE = [
    ("alpha_rad", "aero/alpha-rad"),
    ("beta_rad", "aero/beta-rad"),
    ("alphadot_rad_s", "aero/alphadot-rad_sec"),
    ("betadot_rad_s", "aero/betadot-rad_sec"),
    ("qbar_psf", "aero/qbar-psf"),
    ("qbarUW_psf", "aero/qbarUW-psf"),
    ("qbarUV_psf", "aero/qbarUV-psf"),
    ("bi2vel", "aero/bi2vel"),                 # b/(2V), 롤·요 무차원화 계수
    ("ci2vel", "aero/ci2vel"),                 # cbar/(2V)
    ("p_aero_rad_s", "velocities/p-aero-rad_sec"),
    ("q_aero_rad_s", "velocities/q-aero-rad_sec"),
    ("r_aero_rad_s", "velocities/r-aero-rad_sec"),
    ("alpha_wing_rad", "aero/alpha-wing-rad"),
    ("cl_squared", "aero/cl-squared"),
    ("stall_hyst", "aero/stall-hyst-norm"),
    ("stall_warn", "systems/stall-warn-norm"),
]

# --- 대기 -------------------------------------------------------------------
ATMOS = [
    ("rho_slug_ft3", "atmosphere/rho-slugs_ft3"),
    ("P_psf", "atmosphere/P-psf"),
    ("T_R", "atmosphere/T-R"),
    ("a_fps", "atmosphere/a-fps"),
    ("g_ft_s2", "accelerations/gravity-ft_sec2"),
]

# --- 힘·모멘트 (동체축) ------------------------------------------------------
FORCES = [
    ("fbx_aero_lbs", "forces/fbx-aero-lbs"),
    ("fby_aero_lbs", "forces/fby-aero-lbs"),
    ("fbz_aero_lbs", "forces/fbz-aero-lbs"),
    ("fwx_aero_lbs", "forces/fwx-aero-lbs"),   # 풍축 = -D, -Y, -L
    ("fwy_aero_lbs", "forces/fwy-aero-lbs"),
    ("fwz_aero_lbs", "forces/fwz-aero-lbs"),
    ("fbx_prop_lbs", "forces/fbx-prop-lbs"),
    ("fby_prop_lbs", "forces/fby-prop-lbs"),
    ("fbz_prop_lbs", "forces/fbz-prop-lbs"),
    ("fbx_weight_lbs", "forces/fbx-weight-lbs"),
    ("fby_weight_lbs", "forces/fby-weight-lbs"),
    ("fbz_weight_lbs", "forces/fbz-weight-lbs"),
    ("fbx_total_lbs", "forces/fbx-total-lbs"),
    ("fby_total_lbs", "forces/fby-total-lbs"),
    ("fbz_total_lbs", "forces/fbz-total-lbs"),
    ("l_aero_lbsft", "moments/l-aero-lbsft"),
    ("m_aero_lbsft", "moments/m-aero-lbsft"),
    ("n_aero_lbsft", "moments/n-aero-lbsft"),
    ("l_prop_lbsft", "moments/l-prop-lbsft"),
    ("m_prop_lbsft", "moments/m-prop-lbsft"),
    ("n_prop_lbsft", "moments/n-prop-lbsft"),
    ("l_total_lbsft", "moments/l-total-lbsft"),
    ("m_total_lbsft", "moments/m-total-lbsft"),
    ("n_total_lbsft", "moments/n-total-lbsft"),
]

# --- 가속도 (적분 입력) ------------------------------------------------------
ACCEL = [
    ("udot_fps2", "accelerations/udot-ft_sec2"),
    ("vdot_fps2", "accelerations/vdot-ft_sec2"),
    ("wdot_fps2", "accelerations/wdot-ft_sec2"),
    ("pdot_rad_s2", "accelerations/pdot-rad_sec2"),
    ("qdot_rad_s2", "accelerations/qdot-rad_sec2"),
    ("rdot_rad_s2", "accelerations/rdot-rad_sec2"),
    # 관성계 버전.  JSBSim 이 실제로 적분하는 것은 이쪽이다 (아래 pi/qi/ri 와 짝).
    ("pidot_rad_s2", "accelerations/pidot-rad_sec2"),
    ("qidot_rad_s2", "accelerations/qidot-rad_sec2"),
    ("ridot_rad_s2", "accelerations/ridot-rad_sec2"),
    ("uidot_fps2", "accelerations/uidot-ft_sec2"),
    ("vidot_fps2", "accelerations/vidot-ft_sec2"),
    ("widot_fps2", "accelerations/widot-ft_sec2"),
    ("Nx", "accelerations/Nx"),
    ("Ny", "accelerations/Ny"),
    ("Nz", "accelerations/Nz"),
    ("n_pilot_x", "accelerations/n-pilot-x-norm"),
    ("n_pilot_y", "accelerations/n-pilot-y-norm"),
    ("n_pilot_z", "accelerations/n-pilot-z-norm"),
    ("load_factor", "forces/load-factor"),
]

# --- 질량 특성 (fuel freeze 로 상수여야 한다 -- 확인용으로 매 스텝 저장) ------
MASS = [
    ("mass_slugs", "inertia/mass-slugs"),
    ("weight_lbs", "inertia/weight-lbs"),
    ("cg_x_in", "inertia/cg-x-in"),
    ("cg_y_in", "inertia/cg-y-in"),
    ("cg_z_in", "inertia/cg-z-in"),
    ("ixx", "inertia/ixx-slugs_ft2"),
    ("iyy", "inertia/iyy-slugs_ft2"),
    ("izz", "inertia/izz-slugs_ft2"),
    ("ixz", "inertia/ixz-slugs_ft2"),
]

# --- FLCS: 명령 -> 조종면.  f16.xml 의 <flight_control> 을 그대로 옮기려면
#     이 신호들이 중간 점검 지점이 된다. -----------------------------------
FCS_CMD = [
    ("ail_cmd", "fcs/aileron-cmd-norm"),
    ("ele_cmd", "fcs/elevator-cmd-norm"),
    ("rud_cmd", "fcs/rudder-cmd-norm"),
    ("thr_cmd", "fcs/throttle-cmd-norm"),
    ("pitch_trim_cmd", "fcs/pitch-trim-cmd-norm"),
    ("roll_trim_cmd", "fcs/roll-trim-cmd-norm"),
    ("yaw_trim_cmd", "fcs/yaw-trim-cmd-norm"),
    ("speedbrake_cmd", "fcs/speedbrake-cmd-norm"),
]
FCS_ROLL = [
    ("roll_rate_norm", "fcs/roll-rate-norm"),
    ("roll_rate_command", "fcs/roll-rate-command"),
    ("roll_rate_pid", "fcs/roll-rate-pid"),
    ("roll_trim_error", "fcs/roll-trim-error"),
    ("aileron_control", "fcs/aileron-control"),
    ("aileron_position", "fcs/aileron-position"),
    ("aileron_speed_comp", "fcs/aileron-speed-compensated"),
    ("left_flaperon_norm", "fcs/left-flaperon-norm"),
    ("right_flaperon_norm", "fcs/right-flaperon-norm"),
    ("flaperon_summer", "fcs/flaperon-summer"),
    ("flaperon_mix_rad", "fcs/flaperon-mix-rad"),
    ("left_ail_pos_rad", "fcs/left-aileron-pos-rad"),
    ("right_ail_pos_rad", "fcs/right-aileron-pos-rad"),
]
FCS_PITCH = [
    ("n_pilot_z_corr", "fcs/n-pilot-z-correction"),
    ("g_load_corrected", "fcs/g-load-corrected"),
    ("g_load_norm", "fcs/g-load-norm"),
    ("g_load_pid", "fcs/g-load-pid"),
    ("elevator_cmd_limiter", "fcs/elevator-cmd-limiter"),
    ("elevator_scheduler", "fcs/elevator-scheduler"),
    ("alpha_limiter_norm", "fcs/alpha-limiter-norm"),
    ("pitch_rate_norm", "fcs/pitch-rate-norm"),
    ("pitch_trim_error", "fcs/pitch-trim-error"),
    ("pitch_scheduler", "fcs/pitch-scheduler"),
    ("elevator_pos_rad", "fcs/elevator-pos-rad"),
    ("dht_left_pos_rad", "fcs/dht-left-pos-rad"),
    ("dht_right_pos_rad", "fcs/dht-right-pos-rad"),
]
FCS_YAW = [
    ("yaw_rate_norm", "fcs/yaw-rate-norm"),
    ("yaw_load_norm", "fcs/yaw-load-norm"),
    ("yaw_load_pid", "fcs/yaw-load-pid"),
    ("yaw_trim_error", "fcs/yaw-trim-error"),
    ("yaw_scheduler", "fcs/yaw-scheduler"),
    ("rudder_control", "fcs/rudder-control"),
    ("rudder_pos_rad", "fcs/rudder-pos-rad"),
]
FCS_AUX = [
    ("lef_pos_rad", "fcs/lef-pos-rad"),         # 앞전 플랩, alpha·qbar 스케줄
    ("lef_control", "fcs/lef-control"),
    ("tef_pos_rad", "fcs/tef-pos-rad"),         # 뒷전 플랩
    ("tef_control", "fcs/tef-control"),
    ("speedbrake_pos_rad", "fcs/speedbrake-pos-rad"),
    ("speedbrake_control", "fcs/speedbrake-control"),
    ("speedbrake_scheduler", "fcs/speedbrake-scheduler"),
    ("gear_control", "fcs/gear-control"),
    ("throttle1", "fcs/throttle1"),
    ("throttle_pos_norm", "fcs/throttle-pos-norm"),
]

# --- 엔진 (F100-PW-229) ------------------------------------------------------
PROP = [
    ("thrust_lbs", "propulsion/engine[0]/thrust-lbs"),
    ("n1", "propulsion/engine[0]/n1"),
    ("n2", "propulsion/engine[0]/n2"),
    ("fuel_flow_pps", "propulsion/engine[0]/fuel-flow-rate-pps"),
    ("engine_stalled", "propulsion/engine[0]/stalled"),
    ("engine_seized", "propulsion/engine[0]/seized"),
    ("tat_r", "propulsion/tat-r"),
    ("pt_lbs_sqft", "propulsion/pt-lbs_sqft"),
    ("total_fuel_lbs", "propulsion/total-fuel-lbs"),
]

# --- 공력계수 40 개 + kCLge.  f16.xml 안 <function name="..."> 전부. ---------
# CDdHT 는 이름에 `aero/coefficient/` 접두어가 빠져 있어 최상위 프로퍼티로 뜬다.
COEFF = [(n.split("/")[-1], n) for n in [
    "aero/coefficient/CDDh", "aero/coefficient/CDmach", "aero/coefficient/CDDlef",
    "aero/coefficient/CDDflaps", "aero/coefficient/CDgear", "aero/coefficient/CDDsb",
    "aero/coefficient/CDq", "aero/coefficient/CDq_Dlef",
    "aero/coefficient/CYb", "aero/coefficient/CYb_M", "aero/coefficient/CYDa",
    "aero/coefficient/CYdr", "aero/coefficient/CYp", "aero/coefficient/CYr",
    "aero/coefficient/CLDh", "aero/coefficient/CLDlef", "aero/coefficient/CLDflaps",
    "aero/coefficient/CLDsb", "aero/coefficient/CLq", "aero/coefficient/CLq_Dsb",
    "aero/coefficient/Clb", "aero/coefficient/Clb_M", "aero/coefficient/Clp",
    "aero/coefficient/Clr", "aero/coefficient/Clda", "aero/coefficient/Clda_M",
    "aero/coefficient/Cldr", "aero/coefficient/Cldr_M",
    "aero/coefficient/CmDh", "aero/coefficient/Cma_M", "aero/coefficient/CmDsb",
    "aero/coefficient/Cmq",
    "aero/coefficient/Cnb", "aero/coefficient/Cnb_M", "aero/coefficient/Cnp",
    "aero/coefficient/Cnr", "aero/coefficient/Cnda", "aero/coefficient/Cnda_M",
    "aero/coefficient/Cndr", "aero/coefficient/Cndr_M",
    "aero/function/kCLge", "CDdHT",
]]

GROUPS = {
    "t": T, "state": STATE, "aero_state": AERO_STATE, "atmos": ATMOS,
    "forces": FORCES, "accel": ACCEL, "mass": MASS,
    "fcs_cmd": FCS_CMD, "fcs_roll": FCS_ROLL, "fcs_pitch": FCS_PITCH,
    "fcs_yaw": FCS_YAW, "fcs_aux": FCS_AUX, "prop": PROP, "coeff": COEFF,
}

ALL: list[tuple[str, str]] = [pair for g in GROUPS.values() for pair in g]

# 상수라서 매 스텝 저장할 이유가 없는 것들 -- 메타데이터로 한 번만 넣는다.
CONSTANTS = [
    ("Sw_sqft", "metrics/Sw-sqft"),
    ("bw_ft", "metrics/bw-ft"),
    ("cbarw_ft", "metrics/cbarw-ft"),
    ("Sh_sqft", "metrics/Sh-sqft"),
    ("Sv_sqft", "metrics/Sv-sqft"),
    ("lh_ft", "metrics/lh-ft"),
    ("lv_ft", "metrics/lv-ft"),
    ("iw_rad", "metrics/iw-rad"),
    ("aero_rp_x_in", "metrics/aero-rp-x-in"),
    ("aero_rp_y_in", "metrics/aero-rp-y-in"),
    ("aero_rp_z_in", "metrics/aero-rp-z-in"),
    ("eyepoint_x_in", "metrics/eyepoint-x-in"),
    ("eyepoint_y_in", "metrics/eyepoint-y-in"),
    ("eyepoint_z_in", "metrics/eyepoint-z-in"),
    ("empty_weight_lbs", "inertia/empty-weight-lbs"),
    ("idle_thrust", "propulsion/engine[0]/IdleThrust"),
    ("mil_thrust", "propulsion/engine[0]/MilThrust"),
    ("aug_thrust", "propulsion/engine[0]/AugThrust"),
    ("engine_x_in", "propulsion/engine[0]/x-position"),
    ("engine_y_in", "propulsion/engine[0]/y-position"),
    ("engine_z_in", "propulsion/engine[0]/z-position"),
    ("dt", "simulation/dt"),
    ("integ_rate_rot", "simulation/integrator/rate/rotational"),
    ("integ_rate_trans", "simulation/integrator/rate/translational"),
    ("integ_pos_rot", "simulation/integrator/position/rotational"),
    ("integ_pos_trans", "simulation/integrator/position/translational"),
    ("gravity_model", "simulation/gravity-model"),
    ("sea_level_radius_ft", "inertial/sea-level-radius_ft"),
]


def probe(fdm) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """(읽히는 채널, 못 읽는 채널) 로 나눈다.  수집 전에 한 번 돌린다."""
    ok, bad = [], []
    for name, prop in ALL:
        try:
            float(fdm[prop])
            ok.append((name, prop))
        except Exception:
            bad.append((name, prop))
    return ok, bad
