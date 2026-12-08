"""종단(end-to-end) 검증 -- 계층별로 맞는 것과 합쳐서 맞는 것은 다른 문제다.

    python student/gpu/e2e_validate.py --aux        # 1. 배선(보조량) 정적 검증
    python student/gpu/e2e_validate.py --single     # 2. 한 대 종단 궤적 대조
    python student/gpu/e2e_validate.py              # 전부

같은 초기 상태에서 **같은 정책 행동 시퀀스**(기수 델타 ±30, 속도 델타 ±20, 20 Hz)를
두 경로에 똑같이 먹이고 궤적을 비교한다.

    JSBSim 경로   aircombat_gym.core.aircraft.Aircraft.step
    GPU 경로      BatchTargets -> BatchAutopilot -> BatchFLCS
                  -> F16Aero + F100Turbine -> RigidBody6DOF

--------------------------------------------------------------------------
왜 "배선" 을 따로 검증하는가
--------------------------------------------------------------------------
계층 담당들은 각자 **JSBSim 에서 읽은 입력**을 자기 모듈에 먹여 출력을 대조했다.
종단에서는 그 입력을 아무도 안 준다 -- 우리가 상태에서 만들어야 한다.  그
중간층(FGAuxiliary 가 하던 일: 받음각·옆미끄럼·마하·동압·교정속도·지면속도·
조종석 하중배수, 그리고 질량·관성·무게중심)이 **아무도 옮기지 않은 계층**이고,
여기서 틀리면 모듈이 다 맞아도 궤적이 갈라진다.  그래서 `--aux` 는 JSBSim 상태를
그대로 집어넣고 이 중간층만 정적으로 대조한다.  이게 통과해야 궤적 오차를
"포팅 오차" 라고 부를 수 있다.
"""
from __future__ import annotations

import sys as _sys

try:
    _sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))     # student/ -- my_network, my_observation

from student.gpu.aero import AeroState, F16Aero                    # noqa: E402
from student.gpu.propulsion import F100Turbine, StdAtmosphere      # noqa: E402
from student.gpu.rbdyn import (FT, LBF, LBFFT, SLUG, SLUGFT2,      # noqa: E402
                               MassProps, RigidBody6DOF, Wrench,
                               _moment_minus_gyro, _solve_inertia,
                               dcm_l2b, euler_from_quat, quat_from_euler)
from autopilot import BatchAutopilot, BatchTargets                 # noqa: E402
from flcs import BatchFLCS                                         # noqa: E402

PHYS_HZ = 120.0
DT = 1.0 / PHYS_HZ
SUBSTEPS = 6
DT_DEC = SUBSTEPS * DT
R_EARTH = 6371000.0
KT = 0.514444
DEG = 180.0 / math.pi

# JSBSim FGAtmosphere / FGAuxiliary 상수 (추측 아님 -- 프로퍼티에서 역산한 값)
G_STD_FPS2 = 32.174049
P_SL_PSF = 2116.228
RHO_SL = P_SL_PSF / (1716.55716 * 518.67)

# f16.xml metrics.  eyepoint 는 구조축 인치.
EYEPOINT_IN = np.array([-336.2, 0.0, 29.5])


# =============================================================================
# 질량 모델 -- 아무도 옮기지 않은 계층
# =============================================================================
class MassModel:
    """`propulsion/refuel = 1` 이 만드는 연료 램프까지 포함한 질량·관성·무게중심.

    `jsbsim_f16.py` 의 "D21 constant mass" 코드가 의도와 반대로 동작한다:
    `refuel` 은 연료를 얼리는 게 아니라 **탱크를 계속 채운다**.  실측

        총 보급률 100.0 lb/s (정확),  순증 = 100 - 연료소모(pps)
        용량 12,953.6 lb 에서 포화,  중량 = 빈중량 + 연료 (기울기 정확히 1)

    90 초 에피소드 동안 중량 20,630 -> 29,453 lb (+43 %), Ixx +67 % 다.
    `rbdyn.MassProps.f16_default()` 는 t=0 값으로 **고정**이라 종단에서 그대로
    벌어진다.  세 가지 모드를 둔다:

        constant  포팅 현재 상태 (t=0 고정)
        ramp      여기 모델 (연료 적분 + 연료->관성 보간)
        inject    JSBSim 이 그 프레임에 쓴 값을 그대로 (오차 원인 분리용)
    """

    REFUEL_PPS = 100.0
    FUEL_CAP_LBS = 12953.611538065037
    FUEL0_LBS = 3000.0
    EMPTY_LBS = 17630.0            # weight(fuel=0); 실측 기울기 1.0 에서 역산

    # 연료 [lb] -> (ixx, iyy, izz, ixz, cg_x, cg_y, cg_z).  실측 격자, 선형보간.
    # **`combat_plant.MassModel` 과 값이 같아야 한다** -- 일부러 복사본이고,
    # `guards.py` [2] 가 갈라지는 것을 잡는다.  2026-09-23 재측정본이다
    # (41 점, 전정밀도.  사연은 `combat_plant.py` 의 같은 표 주석 참조).
    _F = np.array([
        2999.9904, 3423.0965, 3856.9778, 4299.0223, 4750.0586, 5210.0613,
        5679.8666, 6159.5113, 6649.0299, 7148.4552, 7657.8211, 8177.9796,
        8708.9089, 9250.3873, 9803.5770, 10367.6996, 10943.2187, 11023.4332,
        11024.2431, 11163.4303, 11164.2389, 11243.4394, 11244.2471, 11270.0915,
        11270.8990, 11396.7625, 11397.5686, 11469.2736, 11470.0789, 11493.4266,
        11494.2316, 11630.9247, 11631.7278, 11739.2561, 11740.0578, 11901.7630,
        12125.0852, 12388.4319, 12635.9229, 12899.6198, 12953.6115,
    ])
    _TAB = np.array([
        [12288.752253, 57107.522772, 67072.312714, -1059.858907, -191.891711, 0.000000, -3.574406],
        [12683.911118, 57144.233443, 67485.554720, -1057.629990, -191.540175, 0.000000, -3.603061],
        [13089.121816, 57180.735587, 67908.179588, -1055.432705, -191.194067, 0.000000, -3.631269],
        [13501.948911, 57216.820011, 68337.658589, -1053.283512, -190.855533, 0.000000, -3.658860],
        [13923.166442, 57252.557576, 68774.800144, -1051.178121, -190.523897, 0.000000, -3.685889],
        [14352.750599, 57287.947686, 69219.580952, -1049.116537, -190.199159, 0.000000, -3.712355],
        [14791.482171, 57323.054577, 69672.809334, -1047.095019, -189.880731, 0.000000, -3.738307],
        [15239.395689, 57357.879351, 70134.519324, -1045.113543, -189.568608, 0.000000, -3.763746],
        [15696.523192, 57392.423953, 70604.743407, -1043.172010, -189.262776, 0.000000, -3.788671],
        [16162.895424, 57426.691183, 71083.513680, -1041.270252, -188.963208, 0.000000, -3.813086],
        [16638.544025, 57460.684772, 71570.864012, -1039.408025, -188.669865, 0.000000, -3.836994],
        [17124.264533, 57494.461631, 72067.609567, -1037.582210, -188.382257, 0.000000, -3.860434],
        [17620.036900, 57528.019340, 72573.728828, -1035.792964, -188.100408, 0.000000, -3.883405],
        [18125.654313, 57561.344635, 73089.011392, -1034.040974, -187.824427, 0.000000, -3.905898],
        [18642.202494, 57594.508600, 73614.563264, -1032.322515, -187.553727, 0.000000, -3.927960],
        [19168.954898, 57627.464257, 74149.644908, -1030.640028, -187.288693, 0.000000, -3.949561],
        [19706.344779, 57660.240156, 74694.697853, -1028.992014, -187.029089, 0.000000, -3.970719],
        [19781.595504, 57665.094419, 74770.601607, -1026.561609, -186.993734, 0.000000, -4.001811],
        [19782.353999, 57665.142081, 74771.367888, -1026.568127, -186.993378, 0.000000, -4.001839],
        [19912.900893, 57673.501034, 74903.038667, -1022.396509, -186.932501, 0.000000, -4.055286],
        [19913.658009, 57673.548206, 74903.803430, -1022.403183, -186.932149, 0.000000, -4.055313],
        [19987.926700, 57678.268802, 74978.706342, -1020.034561, -186.897773, 0.000000, -4.085611],
        [19988.682995, 57678.315696, 74979.470206, -1020.041323, -186.897423, 0.000000, -4.085637],
        [20012.916382, 57679.851219, 75003.908981, -1019.250195, -186.886247, 0.000000, -4.095682],
        [20013.672399, 57679.898021, 75004.672540, -1019.256985, -186.885898, 0.000000, -4.095707],
        [20131.668792, 57687.332045, 75123.668463, -1015.543955, -186.831757, 0.000000, -4.143266],
        [20132.423376, 57687.378406, 75124.430464, -1015.550882, -186.831412, 0.000000, -4.143290],
        [20199.634441, 57691.585006, 75192.206681, -1013.437122, -186.800779, 0.000000, -4.170316],
        [20200.388150, 57691.631114, 75192.967735, -1013.444126, -186.800436, 0.000000, -4.170339],
        [20222.271367, 57692.996998, 75215.033630, -1012.737214, -186.790494, 0.000000, -4.179302],
        [20223.024777, 57693.043022, 75215.794361, -1012.744243, -186.790152, 0.000000, -4.179324],
        [20351.119411, 57700.990508, 75344.957732, -1008.776814, -186.732270, 0.000000, -4.230149],
        [20351.871044, 57701.036052, 75345.716550, -1008.783986, -186.731932, 0.000000, -4.230170],
        [20452.612977, 57707.235687, 75447.292000, -1005.682620, -186.686781, 0.000000, -4.269875],
        [20453.363121, 57707.280854, 75448.049221, -1005.689902, -186.686445, 0.000000, -4.269895],
        [20604.825494, 57716.518076, 75600.754106, -1001.083878, -186.619168, 0.000000, -4.328919],
        [20813.927986, 57729.108827, 75811.551511, -994.845554, -186.527459, 0.000000, -4.409013],
        [21060.392029, 57743.715057, 76059.982087, -987.609155, -186.421070, 0.000000, -4.501921],
        [21291.923976, 57757.210426, 76293.330797, -980.922670, -186.322771, 0.000000, -4.587769],
        [21538.512230, 57771.348189, 76541.822895, -973.927163, -186.219790, 0.000000, -4.677584],
        [21588.439425, 57774.161849, 76592.110826, -972.538778, -186.199150, 0.000000, -4.695522],
    ])

    def __init__(self, B, device, dtype, mode="ramp"):
        self.mode = mode
        self.device, self.dtype = device, dtype
        self.fuel = torch.full((B,), self.FUEL0_LBS, device=device, dtype=dtype)
        self._f = torch.as_tensor(self._F, device=device, dtype=dtype)
        self._t = torch.as_tensor(self._TAB, device=device, dtype=dtype)

    def reset(self, fuel_lbs=None):
        self.fuel.fill_(self.FUEL0_LBS if fuel_lbs is None else float(fuel_lbs))

    def advance(self, fuel_flow_pps):
        if self.mode != "ramp":
            return
        self.fuel = (self.fuel + DT * (self.REFUEL_PPS - fuel_flow_pps)) \
            .clamp(0.0, self.FUEL_CAP_LBS)

    def props(self, fuel_override=None):
        """(MassProps[SI], cg_in[numpy-ish tensor (B,3)], mass_slugs)."""
        f = self.fuel if fuel_override is None else fuel_override
        if self.mode == "constant":
            f = torch.full_like(self.fuel, self.FUEL0_LBS)
        idx = torch.searchsorted(self._f, f.clamp(self._f[0], self._f[-1]).contiguous())
        idx = idx.clamp(1, len(self._F) - 1)
        f0, f1 = self._f[idx - 1], self._f[idx]
        w = ((f - f0) / (f1 - f0)).clamp(0.0, 1.0).unsqueeze(-1)
        row = self._t[idx - 1] * (1 - w) + self._t[idx] * w
        ixx, iyy, izz, ixz, cgx, cgy, cgz = row.unbind(-1)
        mass_slugs = (self.EMPTY_LBS + f) / G_STD_FPS2
        mp = MassProps(mass=mass_slugs * SLUG, ixx=ixx * SLUGFT2,
                       iyy=iyy * SLUGFT2, izz=izz * SLUGFT2, ixz=ixz * SLUGFT2)
        return mp, torch.stack((cgx, cgy, cgz), -1), mass_slugs


def fuel_flow_pps(thrust_lbf, aug_cmd):
    """FGTurbine 의 TSFC 모델 근사.  질량 램프(100 lb/s)에 대한 보정항이라
    10 % 틀려도 중량은 1 % 안에서 맞는다.  실측 (thr 0/0.5/1.0 유지 40 s):
    0.21 / 1.75 / 10.60 pps."""
    tsfc = 0.8 + 0.9 * aug_cmd.clamp(0.0, 1.0)      # pph/lbf, mil -> AB
    return (thrust_lbf.clamp_min(0.0) * tsfc) / 3600.0


# =============================================================================
# 보조량 (FGAuxiliary) -- 상태 -> 공력·FLCS 입력
# =============================================================================
class Aux:
    """rbdyn 상태 + 대기 -> 공력/FLCS 가 요구하는 입력 전부.

    JSBSim `FGAuxiliary::Run()` 과 같은 식을 쓴다.  `--aux` 모드가 JSBSim
    프로퍼티와 직접 대조한다.
    """

    def __init__(self, device, dtype):
        self.atmos = StdAtmosphere(device=device, dtype=dtype)

    def __call__(self, body: RigidBody6DOF, force_body_lbf, mass_slugs, cg_in):
        u, v, w = body.uvw.unbind(-1)
        u, v, w = u / FT, v / FT, w / FT              # ft/s
        p, q, r = body.pqr.unbind(-1)
        h_ft = -body.pos_ned[..., 2] / FT
        T, P, rho, a = self.atmos(h_ft)

        vt = torch.sqrt(u * u + v * v + w * w).clamp_min(1e-6)
        mUW = torch.sqrt(u * u + w * w).clamp_min(1e-9)
        alpha = torch.atan2(w, u)
        beta = torch.atan2(v, mUW)
        qbar = 0.5 * rho * vt * vt
        mach = vt / a

        # 교정대기속도 -- JSBSim VcalibratedFromMach + PitotTotalPressure
        m2 = mach * mach
        pt_sub = P * (1.0 + 0.2 * m2) ** 3.5
        pt_sup = P * 166.92158009316827 * mach ** 7 / (7.0 * m2 - 1.0).clamp_min(1e-6) ** 2.5
        pt = torch.where(mach < 1.0, pt_sub, pt_sup)
        A = ((pt - P) / P_SL_PSF + 1.0).clamp_min(1e-9) ** (1.0 / 3.5)
        vc_fps = torch.sqrt((7.0 * P_SL_PSF / RHO_SL * (A - 1.0)).clamp_min(0.0))
        vc_kts = vc_fps / 1.68781

        v_ned = body.velocity_ned() / FT              # ft/s
        vg_fps = torch.sqrt(v_ned[..., 0] ** 2 + v_ned[..., 1] ** 2)

        # 조종석 하중배수.  vPilotAccel = a_body + wdot x r + w x (w x r)
        r_eye = self._to_eye(cg_in)                   # (B,3) ft, body 축
        a_body = force_body_lbf / mass_slugs.unsqueeze(-1)      # ft/s^2
        w_i = body.pqr + torch.einsum(
            "...ij,...j->...i", dcm_l2b(body.quat),
            body.w_earth_ned.expand_as(body.pqr))
        wdot = self._last_wdot if getattr(self, "_last_wdot", None) is not None \
            else torch.zeros_like(body.pqr)
        acc = (a_body + torch.cross(wdot, r_eye, dim=-1)
               + torch.cross(w_i, torch.cross(w_i, r_eye, dim=-1), dim=-1))
        n_pilot = acc / G_STD_FPS2

        phi, theta, psi = euler_from_quat(body.quat)
        return dict(alpha=alpha, beta=beta, mach=mach, qbar=qbar, vt=vt,
                    p=p, q=q, r=r, rho=rho, T=T, P=P, a=a, h_ft=h_ft,
                    vc_kts=vc_kts, vg_fps=vg_fps,
                    n_pilot_x=n_pilot[..., 0], n_pilot_y=n_pilot[..., 1],
                    n_pilot_z=n_pilot[..., 2],
                    phi=phi, theta=theta, psi=psi,
                    v_ned=v_ned, v_ms=torch.sqrt(
                        (body.uvw ** 2).sum(-1)).clamp_min(1e-6))

    @staticmethod
    def _to_eye(cg_in):
        """구조축 인치 -> 동체축 ft (`F16Aero.arm_body_ft` 와 같은 변환)."""
        ep = torch.as_tensor(EYEPOINT_IN, device=cg_in.device, dtype=cg_in.dtype)
        return torch.stack(((cg_in[..., 0] - ep[0]) / 12.0,
                            (ep[1] - cg_in[..., 1]) / 12.0,
                            (cg_in[..., 2] - ep[2]) / 12.0), -1)


# =============================================================================
# GPU 스택 -- Aircraft.step 과 같은 인터페이스
# =============================================================================
class GpuStack:
    """`Aircraft.step(dpsi, dv)` 의 GPU 판.  한 번 부르면 20 Hz 한 스텝."""

    def __init__(self, B, device="cpu", dtype=torch.float64,
                 mass_mode="ramp", h0_ft=20000.0):
        self.B, self.device, self.dtype = B, torch.device(device), dtype
        self.body = RigidBody6DOF((B,), dt=DT, device=device, dtype=dtype,
                                  integrator="jsbsim")
        self.aero = F16Aero(device=device, dtype=dtype)
        self.eng = F100Turbine(device=device, dtype=dtype)
        self.flcs = BatchFLCS(B, device=device, dtype=dtype, dt=DT)
        self.ap = BatchAutopilot(B, device=device, dtype=dtype, h0_ft=h0_ft)
        self.tg = BatchTargets(B, device=device, dtype=dtype, h0_ft=h0_ft)
        self.mass = MassModel(B, self.device, dtype, mode=mass_mode)
        self.aux = Aux(self.device, dtype)
        self.N2 = torch.zeros(B, device=device, dtype=dtype)
        self.N2norm = torch.zeros(B, device=device, dtype=dtype)
        self.pitch_trim = torch.zeros(B, device=device, dtype=dtype)
        self.lat0 = math.radians(37.5665)
        self._inject = None          # (mass_props, cg) 주입용

    # -- JSBSim 트림 상태에서 시동 ------------------------------------------
    def seed_from_jsbsim(self, fdms, lat0, lon0):
        """JSBSim 의 do_trim 결과를 그대로 초기조건으로 삼는다.

        GPU 쪽에는 트림 루틴이 없다.  `Aircraft.reset` 은 `do_trim(1)` 의
        출력(받음각·피치·피치트림·엔진 N2·조종면 위치·FCS 지연버퍼)을 물고
        시작하므로, 종단 비교를 하려면 **그 상태를 그대로 심어야** 한다.
        여기서 안 맞추면 첫 1 초의 과도응답 차이가 그대로 누적된다.
        """
        t = lambda a: torch.as_tensor(a, device=self.device, dtype=self.dtype)
        g = lambda p: t([f[p] for f in fdms])
        lat = t([math.radians(f["position/lat-geod-deg"]) for f in fdms])
        lon = t([f["position/long-gc-rad"] for f in fdms])
        # rbdyn 은 제자리 갱신 버퍼를 쓴다 (CUDA 그래프).  재대입하면 안 되고
        # AB 이력은 `_fresh` 로 무효화한다.
        self.body.pos_ned.copy_(torch.stack((
            (lat - lat0) * R_EARTH,
            (lon - lon0) * R_EARTH * math.cos(lat0),
            -g("position/h-sl-ft") * FT), -1))
        self.body.uvw.copy_(torch.stack(
            (g("velocities/u-fps"), g("velocities/v-fps"),
             g("velocities/w-fps")), -1) * FT)
        self.body.pqr.copy_(torch.stack((g("velocities/p-rad_sec"),
                                         g("velocities/q-rad_sec"),
                                         g("velocities/r-rad_sec")), -1))
        self.body.quat.copy_(quat_from_euler(g("attitude/phi-rad"),
                                             g("attitude/theta-rad"),
                                             g("attitude/psi-rad")))
        self.body._fresh.fill_(True)
        self.N2 = g("propulsion/engine[0]/n2")
        self.N2norm = (self.N2 - self.eng.idle_n2) / self.eng.n2_factor
        self.pitch_trim = g("fcs/pitch-trim-cmd-norm")
        self.mass.reset(float(fdms[0]["propulsion/total-fuel-lbs"]))
        self.flcs.reset(
            alpha_rad=g("aero/alpha-rad"), p_aero=g("velocities/p-aero-rad_sec"),
            q_aero=g("velocities/q-aero-rad_sec"),
            r_aero=g("velocities/r-aero-rad_sec"),
            n_pilot_z_norm=g("accelerations/n-pilot-z-norm"),
            n_pilot_y_norm=g("accelerations/n-pilot-y-norm"),
            mach=g("velocities/mach"), vc_kts=g("velocities/vc-kts"),
            vg_fps=g("velocities/vg-fps"),
            ail_pos_norm=g("fcs/left-aileron-pos-norm"),
            ele_pos_norm=g("fcs/elevator-pos-norm"),
            tef_control=g("fcs/tef-control"))
        self.ap.reset()
        phi, theta, psi = euler_from_quat(self.body.quat)
        self.tg.reset(psi, g("velocities/vtrue-kts"))
        self.aux._last_wdot = None

    # -- 한 결정 스텝 --------------------------------------------------------
    def step(self, dpsi_deg, dv_kt):
        for sub in range(SUBSTEPS):
            mp, cg, mass_slugs = (self._inject if self._inject is not None
                                  else self.mass.props())
            a = self.aux(self.body, self._last_force_lbf(mass_slugs),
                         mass_slugs, cg)
            if sub == 0:
                self.tg.apply(dpsi_deg, dv_kt, 0.0, a["psi"],
                              a["v_ms"] / KT, a["h_ft"])
            # nz 규약: AircraftState.nz 는 수평비행에서 +1 (백엔드가 뒤집은 값)
            out = self.ap.update(
                h_m=a["h_ft"] * FT, v_ms=a["v_ms"], h_dot_ms=-self.body.velocity_ned()[..., 2],
                psi=a["psi"], phi=a["phi"], p=a["p"], r=a["r"],
                nz=-a["n_pilot_z"], psi_cmd=self.tg.psi_cmd,
                v_cmd_kt=self.tg.v_cmd_kt, dt=DT,
                alt_cmd_ft=self.tg.alt_cmd_ft)
            ail, ele, rud, thr = BatchFLCS.from_stick(
                out.aileron, out.elevator, out.rudder, out.throttle)
            f = self.flcs.step(ail, ele, rud, thr,
                               alpha_rad=a["alpha"], p_aero=a["p"],
                               q_aero=a["q"], r_aero=a["r"],
                               n_pilot_z_norm=a["n_pilot_z"],
                               n_pilot_y_norm=a["n_pilot_y"],
                               mach=a["mach"], vc_kts=a["vc_kts"],
                               vg_fps=a["vg_fps"], theta_rad=a["theta"],
                               phi_rad=a["phi"], pitch_trim_cmd=self.pitch_trim)
            thrust, self.N2, self.N2norm = self.eng.step(
                self.N2, self.N2norm, thr, a["mach"], a["h_ft"], DT, rho=a["rho"])
            st = AeroState(alpha=a["alpha"], beta=a["beta"], mach=a["mach"],
                           qbar=a["qbar"], vt=a["vt"], p=a["p"], q=a["q"],
                           r=a["r"], elevator=f.elevator_pos_rad,
                           aileron=f.aileron_pos_rad, rudder=f.rudder_pos_rad,
                           lef=f.lef_pos_rad, speedbrake=f.speedbrake_pos_rad,
                           flaperon_mix=f.flaperon_mix_rad,
                           gear=f.gear_pos_norm)
            ao = self.aero(st)
            l, m, n = self._moments_about_cg(ao, cg)
            fx = ao["fbx"] + thrust           # 추력은 동체 x 축 (장착각 0)
            fy, fz = ao["fby"], ao["fbz"]
            self._force_lbf = torch.stack((fx, fy, fz), -1)
            wr = Wrench(force=self._force_lbf * LBF,
                        moment=torch.stack((l, m, n), -1) * LBFFT)
            # 조종석 하중배수의 wdot 항 -- 다음 substep 에서 쓴다.
            # **관성계** 각가속도여야 한다 (rbdyn 의 pqr_dot 은 프레임 보정이
            # 들어간 값이라 여기 쓰면 안 된다).
            self.aux._last_wdot = _solve_inertia(
                mp, _moment_minus_gyro(mp, self._w_i(), wr.moment))
            self.body.step(wr, mp)
            self.mass.advance(fuel_flow_pps(
                thrust, F100Turbine.split_throttle(thr)[1]))
        return self.contract()

    def _moments_about_cg(self, out, cg):
        """`F16Aero.moments_about_cg` 와 같은 식.  저쪽은 `np.asarray(cg_in)` 이라
        무게중심이 **텐서로 움직이는** 우리 경우에 안 맞아서 여기서 푼다
        (연료가 계속 들어오므로 cg 는 상수가 아니다)."""
        rp = self.aero.aerorp_in
        dx = (cg[..., 0] - float(rp[0])) / 12.0
        dy = (float(rp[1]) - cg[..., 1]) / 12.0
        dz = (cg[..., 2] - float(rp[2])) / 12.0
        fx, fy, fz = out["fbx"], out["fby"], out["fbz"]
        return (out["l"] + dy * fz - dz * fy,
                out["m"] + dz * fx - dx * fz,
                out["n"] + dx * fy - dy * fx)

    def _w_i(self):
        """관성계 각속도 = pqr + Tl2b * w_earth."""
        return self.body.pqr + torch.einsum(
            "...ij,...j->...i", dcm_l2b(self.body.quat),
            self.body.w_earth_ned.expand_as(self.body.pqr))

    def _last_force_lbf(self, mass_slugs):
        f = getattr(self, "_force_lbf", None)
        if f is None:
            f = torch.zeros(self.B, 3, device=self.device, dtype=self.dtype)
            f[:, 2] = -mass_slugs * G_STD_FPS2      # 수평비행 1 g 근사 (첫 프레임만)
        return f

    def contract(self):
        return self.body.to_contract()


# =============================================================================
# 1. 배선(보조량) 정적 검증
# =============================================================================
AUX_REF = {
    "alpha": "aero/alpha-rad", "beta": "aero/beta-rad",
    "mach": "velocities/mach", "qbar": "aero/qbar-psf",
    "vt": "velocities/vt-fps", "vc_kts": "velocities/vc-kts",
    "vg_fps": "velocities/vg-fps",
    "n_pilot_y": "accelerations/n-pilot-y-norm",
    "n_pilot_z": "accelerations/n-pilot-z-norm",
    "rho": "atmosphere/rho-slugs_ft3", "P": "atmosphere/P-psf",
    "a": "atmosphere/a-fps",
}
MASS_REF = {"mass_slugs": "inertia/mass-slugs", "ixx": "inertia/ixx-slugs_ft2",
            "iyy": "inertia/iyy-slugs_ft2", "izz": "inertia/izz-slugs_ft2",
            "ixz": "inertia/ixz-slugs_ft2", "cg_x": "inertia/cg-x-in",
            "cg_z": "inertia/cg-z-in"}


def verify_aux(seconds=60.0, seed=0, device="cpu"):
    """JSBSim 을 오토파일럿으로 굴리면서 **물리 프레임마다** 그 상태를 그대로
    우리 보조량 계산에 넣고 JSBSim 프로퍼티와 비교한다.  배선만 본다.

    조종석 하중배수의 한 프레임 지연에 주의.  JSBSim 프레임 순서가

        propagate -> ... -> systems/FCS -> **auxiliary** -> propulsion
        -> aerodynamics -> ... -> accelerations

    이라 `FGAuxiliary` 가 보는 `vBodyAccel`, `vPQRidot` 은 **직전 프레임** 값이다
    (각속도 `vPQRi` 와 무게중심은 현재 값).  이 지연을 넣으면 잔차가 **정확히
    0** 이고, 빼면 0.021 g 남는다 (실측).
    """
    from aircombat_gym.core.aircraft import Aircraft
    from aircombat_gym.core.control.autopilot import wrap_pi as _wrap
    dtype = torch.float64
    ac = Aircraft(h0_ft=20000.0)
    ac.reset(0.0, 0.0, 0.0, 450.0)
    fdm = ac.backend._fdm
    body = RigidBody6DOF((1,), dt=DT, device=device, dtype=dtype)
    aux = Aux(torch.device(device), dtype)
    mass = MassModel(1, torch.device(device), dtype, mode="ramp")
    mass.reset(fdm["propulsion/total-fuel-lbs"])
    rng = np.random.default_rng(seed)
    acc = {k: [] for k in list(AUX_REF) + list(MASS_REF)}
    t = lambda x: torch.as_tensor([x], device=device, dtype=dtype)
    g = lambda p: t(fdm[p])
    nxt, cmd = 0, (0.0, 0.0)
    prev = None
    for k in range(int(seconds / DT_DEC)):
        if k >= nxt:
            cmd = (float(rng.choice([-30.0, 0.0, 30.0])),
                   float(rng.choice([-20.0, 0.0, 20.0])))
            nxt = k + int(rng.integers(20, 61))
        # `Aircraft.step` 과 같은 목표 갱신 (원본을 건드리지 않고 그대로 옮긴 것)
        s = ac.state
        if cmd[0] != 0.0:
            ac.psi_cmd = _wrap(s.psi + math.radians(cmd[0]))
        if cmd[1] != 0.0:
            ac.v_cmd_kt = min(max(s.v_kt + cmd[1], 300.0), 650.0)
        for _ in range(SUBSTEPS):
            ac.hold(n_substeps=1)             # 물리 한 프레임
            # --- JSBSim 상태를 그대로 우리 상태에 심는다
            body.pos_ned = torch.stack((t(0.0), t(0.0),
                                        -g("position/h-sl-ft") * FT), -1)
            body.uvw = torch.stack((g("velocities/u-fps"), g("velocities/v-fps"),
                                    g("velocities/w-fps")), -1) * FT
            body.pqr = torch.stack((g("velocities/p-rad_sec"),
                                    g("velocities/q-rad_sec"),
                                    g("velocities/r-rad_sec")), -1)
            body.quat = quat_from_euler(g("attitude/phi-rad"),
                                        g("attitude/theta-rad"),
                                        g("attitude/psi-rad"))
            cg = torch.stack((g("inertia/cg-x-in"), g("inertia/cg-y-in"),
                              g("inertia/cg-z-in")), -1)
            cur = dict(force=torch.stack((g("forces/fbx-total-lbs"),
                                          g("forces/fby-total-lbs"),
                                          g("forces/fbz-total-lbs")), -1),
                       ms=g("inertia/mass-slugs"),
                       wdot=torch.stack((g("accelerations/pidot-rad_sec2"),
                                         g("accelerations/qidot-rad_sec2"),
                                         g("accelerations/ridot-rad_sec2")), -1))
            use = prev if prev is not None else cur      # 한 프레임 지연
            aux._last_wdot = use["wdot"]
            a = aux(body, use["force"], use["ms"], cg)
            if prev is not None:
                for key, prop in AUX_REF.items():
                    acc[key].append((float(a[key][0]), fdm[prop]))
                mp, cgm, msm = mass.props()
                got = dict(mass_slugs=float(msm[0]),
                           ixx=float(mp.ixx[0]) / SLUGFT2,
                           iyy=float(mp.iyy[0]) / SLUGFT2,
                           izz=float(mp.izz[0]) / SLUGFT2,
                           ixz=float(mp.ixz[0]) / SLUGFT2,
                           cg_x=float(cgm[0, 0]), cg_z=float(cgm[0, 2]))
                for key, prop in MASS_REF.items():
                    acc[key].append((got[key], fdm[prop]))
            prev = cur
            # 질량 모델은 주입이 아니라 자기 적분으로 굴린다 (연료소모만 참값)
            mass.advance(g("propulsion/engine[0]/fuel-flow-rate-pps"))
    print(f"\n=== 1. 배선 정적 검증 ({seconds:.0f} s, 무작위 명령, 120 Hz 프레임마다) ===")
    print(f"  {'양':14s} {'평균 |오차|':>12} {'최대 |오차|':>12} "
          f"{'상대(rms)':>11}   기준 범위")
    for key in acc:
        g_, r_ = np.array(acc[key]).T
        e = np.abs(g_ - r_)
        sc = max(np.abs(r_).max(), 1e-9)
        print(f"  {key:14s} {e.mean():12.4g} {e.max():12.4g} "
              f"{np.sqrt((e**2).mean())/sc:11.3g}   "
              f"[{r_.min():.4g}, {r_.max():.4g}]")


# =============================================================================
# 2. 종단 궤적 대조 -- 두 경로에 같은 행동 시퀀스를 먹인다
# =============================================================================
def action_stream(n_steps, rng, mode="random"):
    """20 Hz 행동 열.  `random` 은 1~3 초마다 새로 뽑는다."""
    out = []
    while len(out) < n_steps:
        if mode == "random":
            hold = int(rng.integers(20, 61))
            c = (float(rng.choice([-30.0, 0.0, 30.0])),
                 float(rng.choice([-20.0, 0.0, 20.0])))
        elif mode == "turn":                      # 지속 최대선회
            hold, c = n_steps, (30.0, 0.0)
        else:                                      # 유지
            hold, c = n_steps, (0.0, 0.0)
        out += [c] * min(hold, n_steps - len(out))
    return out[:n_steps]


class Pair:
    """한 케이스 = 기체 2 대.  두 경로가 같은 행동 열을 받는다.

    교전 상호작용(체력·종료)은 넣지 않는다 -- 그건 `combat.py` 몫이고 아직
    6-DOF 에 배선되지 않았다.  여기서는 **같은 명령을 받은 두 대가 두 경로에서
    얼마나 다른 기하를 만드는가**만 본다.  WEZ 판정은 원본
    `aircombat_gym/wvr/engagement.look` 을 양쪽 궤적에 그대로 적용해서 뒤집힘을
    센다 -- 판정 코드가 같으니 차이는 순수하게 동역학 차이다.
    """

    def __init__(self, seed, seconds, spawn_r=3000.0):
        rng = np.random.default_rng(seed)
        self.n = int(round(seconds / DT_DEC))
        self.acts = [action_stream(self.n, rng), action_stream(self.n, rng)]
        # 스폰: 원본 환경과 비슷하게 서로 1~3 km, 임의 방위·속도
        th = float(rng.uniform(0, 2 * math.pi))
        r = float(rng.uniform(1000.0, spawn_r))
        self.init = [
            dict(x=0.0, y=0.0, psi=float(rng.uniform(0, 2 * math.pi)),
                 v_kt=float(rng.uniform(320.0, 620.0))),
            dict(x=r * math.sin(th), y=r * math.cos(th),
                 psi=float(rng.uniform(0, 2 * math.pi)),
                 v_kt=float(rng.uniform(320.0, 620.0))),
        ]


class _View:
    """`engagement.look` 가 요구하는 최소 인터페이스."""
    __slots__ = ("x", "y", "h", "vx", "vy", "vz", "phi", "theta", "psi")

    def __init__(self, **kw):
        for k in self.__slots__:
            setattr(self, k, kw.get(k, 0.0))


def _view_ref(s):
    """JSBSim `AircraftState` -> 월드축 표현.  속도 복원은 `wvr/obs.py:_aircraft`
    와 같은 식이다 (백엔드의 동체축 성분이 아니라 항로각·경로각에서 만든다)."""
    vh = s.v * math.cos(s.gamma)
    return _View(x=s.x, y=s.y, h=s.h,
                 vx=math.sin(s.track) * vh, vy=math.cos(s.track) * vh, vz=s.h_dot,
                 phi=s.phi, theta=s.theta, psi=s.psi)


def _view_gpu(row):
    x, y, h, phi, theta, psi, vx, vy, vz = row
    return _View(x=x, y=y, h=h, vx=vx, vy=vy, vz=vz,
                 phi=phi, theta=theta, psi=psi)


def run_batch(pairs, mass_mode="ramp", device="cpu", verbose=True,
              stack="mine"):
    """B 케이스 x 2 대를 두 경로에서 동시에 굴린다.

    JSBSim 쪽은 기체마다 FDM 이 하나씩 필요하므로 파이썬 루프, GPU 쪽은
    2B 대가 한 배치다.
    """
    from aircombat_gym.core.aircraft import Aircraft
    B = len(pairs)
    n = min(p.n for p in pairs)
    acs = [[Aircraft(h0_ft=20000.0) for _ in range(2)] for _ in pairs]
    for pi, p in enumerate(pairs):
        for j in range(2):
            acs[pi][j].reset(**p.init[j])
    fdms = [acs[pi][j].backend._fdm for pi in range(B) for j in range(2)]
    lat0 = acs[0][0].backend._lat0
    lon0 = acs[0][0].backend._lon0
    gpu = make_stack(stack, 2 * B, device, mass_mode)
    gpu.seed_from_jsbsim(fdms, lat0, lon0)

    dp = torch.zeros(2 * B, device=device, dtype=torch.float64)
    dv = torch.zeros_like(dp)
    REF = np.zeros((n, 2 * B, 9))
    GPU = np.zeros((n, 2 * B, 9))
    alive = np.ones((n, B), dtype=bool)
    ref_views, gpu_views = [], []
    for k in range(n):
        for pi in range(B):
            for j in range(2):
                a, b = pairs[pi].acts[j][k]
                acs[pi][j].step(a, b)
                dp[2 * pi + j], dv[2 * pi + j] = a, b
        S = gpu.step(dp, dv).cpu().numpy()
        rv, gv = [], []
        for pi in range(B):
            ok = True
            for j in range(2):
                s = acs[pi][j].state
                i = 2 * pi + j
                vh = s.v * math.cos(s.gamma)
                REF[k, i] = [s.x, s.y, s.h, s.phi, s.theta, s.psi,
                             math.sin(s.track) * vh, math.cos(s.track) * vh,
                             s.h_dot]
                GPU[k, i] = S[i]
                ok = ok and s.flyable and bool(np.isfinite(S[i]).all())
                rv.append(_view_ref(s))
                gv.append(_view_gpu(S[i]))
            alive[k, pi] = ok
        ref_views.append(rv)
        gpu_views.append(gv)
        if verbose and (k + 1) % 800 == 0:
            d = np.linalg.norm(GPU[k, :, :2] - REF[k, :, :2], axis=-1)
            print(f"    t={(k+1)*DT_DEC:6.1f}s  위치오차 중앙 {np.median(d):9.1f} m  "
                  f"최대 {d.max():9.1f} m")
    return dict(REF=REF, GPU=GPU, alive=alive, n=n, B=B,
                ref_views=ref_views, gpu_views=gpu_views)


# =============================================================================
# 3. 오차 해석 -- 어디가 먼저 벌어지는가, WEZ 판정은 뒤집히는가
# =============================================================================
def analyse(res, marks=(10.0, 60.0, 200.0)):
    from aircombat_gym.wvr.engagement import look
    REF, GPU, n, B = res["REF"], res["GPU"], res["n"], res["B"]
    dpos = np.linalg.norm(GPU[..., :3] - REF[..., :3], axis=-1)      # (n, 2B)
    ang = lambda a: np.degrees(np.abs((a + math.pi) % (2 * math.pi) - math.pi))
    dpsi = ang(GPU[..., 5] - REF[..., 5])
    dphi = ang(GPU[..., 3] - REF[..., 3])
    dh = np.abs(GPU[..., 2] - REF[..., 2]) / FT
    vr = np.linalg.norm(REF[..., 6:9], axis=-1) / KT
    vg = np.linalg.norm(GPU[..., 6:9], axis=-1) / KT
    dv = np.abs(vg - vr)

    print(f"\n  {'시점':>8} {'위치[m] 중앙/90%/최대':>30} "
          f"{'기수[deg]':>22} {'뱅크[deg]':>22} {'속도[kt]':>22} {'고도[ft]':>10}")
    q = lambda a: f"{np.median(a):9.1f}/{np.percentile(a, 90):9.1f}/{a.max():9.1f}"
    q3 = lambda a: f"{np.median(a):6.2f}/{np.percentile(a, 90):6.2f}/{a.max():6.2f}"
    for t in marks:
        k = int(round(t / DT_DEC)) - 1
        if k >= n:
            continue
        print(f"  {t:7.0f}s {q(dpos[k]):>30} {q3(dpsi[k]):>22} {q3(dphi[k]):>22} "
              f"{q3(dv[k]):>22} {np.median(dh[k]):10.1f}")

    # --- WEZ 판정 뒤집힘 -----------------------------------------------------
    flips = only_ref = only_gpu = total = ref_wez = 0
    dr, dlead = [], []
    for k in range(n):
        for pi in range(B):
            for a, b in ((0, 1), (1, 0)):
                er = look(res["ref_views"][k][2 * pi + a],
                          res["ref_views"][k][2 * pi + b])
                eg = look(res["gpu_views"][k][2 * pi + a],
                          res["gpu_views"][k][2 * pi + b])
                total += 1
                ref_wez += bool(er.in_wez)
                if er.in_wez != eg.in_wez:
                    flips += 1
                    only_ref += bool(er.in_wez)
                    only_gpu += bool(eg.in_wez)
                dr.append(abs(eg.r - er.r))
                dlead.append(abs(math.degrees(eg.ata_lead - er.ata_lead)))
    dr, dlead = np.array(dr), np.array(dlead)
    print(f"\n  == WEZ 판정 ==  표본 {total:,} (스텝 x 기체쌍)")
    print(f"     JSBSim 경로에서 in_wez 인 비율 : {ref_wez / total * 100:7.4f} %")
    print(f"     판정 뒤집힘                    : {flips / total * 100:7.4f} % "
          f"(JSBSim 만 {only_ref}, GPU 만 {only_gpu})")
    if ref_wez:
        print(f"     in_wez 표본 대비 뒤집힘        : {flips / ref_wez * 100:7.2f} %")
    print(f"     거리 오차 |dr|  중앙 {np.median(dr):8.2f} m  "
          f"90% {np.percentile(dr, 90):9.2f} m  최대 {dr.max():10.2f} m")
    print(f"     리드각 오차     중앙 {np.median(dlead):8.3f} deg  "
          f"90% {np.percentile(dlead, 90):8.3f} deg  최대 {dlead.max():8.3f} deg")
    return dict(flip_rate=flips / total, ref_wez_rate=ref_wez / total,
                dpos=dpos, dpsi=dpsi, dv=dv, dh=dh, dphi=dphi, dr=dr,
                only_ref=only_ref, only_gpu=only_gpu, total=total)


def obs_divergence(res, marks=(10.0, 60.0, 200.0)):
    """상태 계약 9 개를 채널별로 본다.  관측 39 채널 가운데 기체당 15 개가 이
    9 개에서 나오고(위치 3, 속도 3, 자세 3 은 직접, 하중배수 3 과 각속도 3 은
    계약 밖), 나머지 9 개는 교전 상태다."""
    REF, GPU, n = res["REF"], res["GPU"], res["n"]
    m = {"x": 0, "y": 1, "h": 2, "phi": 3, "theta": 4, "psi": 5,
         "vx": 6, "vy": 7, "vz": 8}
    unit = {"x": "m", "y": "m", "h": "m", "vx": "m/s", "vy": "m/s",
            "vz": "m/s", "phi": "deg", "theta": "deg", "psi": "deg"}
    print("\n  == 계약 채널별 발산 (중앙값) ==")
    print(f"  {'채널':10s}" + "".join(f"{t:>12.0f}s" for t in marks))
    for nm, j in m.items():
        row = []
        for t in marks:
            k = int(round(t / DT_DEC)) - 1
            if k >= n:
                row.append(float("nan"))
                continue
            d = GPU[k, :, j] - REF[k, :, j]
            if nm in ("phi", "theta", "psi"):
                d = np.degrees((d + math.pi) % (2 * math.pi) - math.pi)
            row.append(float(np.median(np.abs(d))))
        print(f"  {nm:10s}" + "".join(f"{v:13.4g}" for v in row)
              + f"   [{unit[nm]}]")




# =============================================================================
# 4. ace 대 ace 교전 -- 결과 분포 비교
# =============================================================================
# `wvr/envs/base.DuelEnv` 의 규칙값 그대로.  여기서 다시 적는 이유는 `Combat` 이
# `Aircraft` 객체를 직접 들고 있어 GPU 경로를 먹일 수 없기 때문이다.  규칙은
# 한 글자도 바꾸지 않았다 (`Combat.step` 8 줄 + `DuelEnv.verdict`).
T_MAX = 120.0
TRACK_LOCK = 1.0
FLAT_DAMAGE = 0.33
WEZ_CONE_DEG = 30.0
MUTUAL_HEALTH_TOL = 0.02
SEPARATION_M = 10_000.0
HEADING_JITTER_DEG = 10.0
MID_SPEED_KT = 450.0
SPEED_JITTER = 0.10


def fair_spawn(rng):
    """`wvr/envs/fair.FairFightEnv.sample` 과 같은 초기 기하 (동서 배치)."""
    j = HEADING_JITTER_DEG
    v = MID_SPEED_KT * (1.0 + rng.uniform(-SPEED_JITTER, SPEED_JITTER))
    return [dict(x=-0.5 * SEPARATION_M, y=0.0,
                 psi=math.radians(0.0 + rng.uniform(-j, j)), v_kt=v),
            dict(x=+0.5 * SEPARATION_M, y=0.0,
                 psi=math.radians(180.0 + rng.uniform(-j, j)), v_kt=v)]


def ace_act(e, me_psi, me_h_ft, foe_h_ft):
    """`wvr/baselines.Ace.act` 그대로.  고도 축은 닫혀 있어 무시된다."""
    lead_signed = ((math.atan2(e.aim_dx, e.aim_dy) - me_psi + math.pi)
                   % (2 * math.pi) - math.pi)
    turn = _snap3(math.degrees(lead_signed) * 4.0, 30.0)
    r = e.r
    if r > 900.0:
        dv = 20.0
    elif e.r_dot > -20.0 and r > 400.0:
        dv = 0.0
    else:
        dv = -20.0
    return turn, dv


def _snap3(want, step):
    if want > 0.5 * step:
        return step
    if want < -0.5 * step:
        return -step
    return 0.0


class Scorer:
    """`Combat.step` 의 무장 기록부.  두 경로에 똑같이 붙인다."""

    def __init__(self):
        self.health = [1.0, 1.0]
        self.track = [0.0, 0.0]
        self.wez_time = [0.0, 0.0]
        self.first_wez = [None, None]
        self.min_range = float("inf")
        self.t = 0.0

    def tick(self, eng):
        dt = DT_DEC
        self.t += dt
        for s in (0, 1):
            e = eng[s]
            if e.in_wez:
                if self.first_wez[s] is None:
                    self.first_wez[s] = self.t
                self.wez_time[s] += dt
                self.track[s] += dt
                if self.track[s] >= TRACK_LOCK:
                    self.health[1 - s] = max(0.0, self.health[1 - s]
                                             - FLAT_DAMAGE * dt)
            else:
                self.track[s] = 0.0
        self.min_range = min(self.min_range, eng[0].r)

    def verdict(self):
        """`DuelEnv.verdict` 를 좌석 0 기준으로.  반환은 결과 문자열."""
        d1, d0 = self.health[1] <= 0.0, self.health[0] <= 0.0
        if d1 and d0:
            return "mutual"
        if d1:
            return "mutual" if self.health[0] <= MUTUAL_HEALTH_TOL else "kill"
        if d0:
            return "mutual" if self.health[1] <= MUTUAL_HEALTH_TOL else "died"
        if self.t >= T_MAX:
            return "timeout"
        return ""


def run_duels(n_matches=20, mass_mode="ramp", device="cpu", seconds=T_MAX,
              verbose=True, stack="mine"):
    """ace 대 ace 를 같은 시드로 두 경로에서.  **각 경로가 자기 상태로 판단한다** --
    이것이 종단 검증의 핵심이다.  기하가 조금만 달라도 봇의 이산 행동(±30 / 0)이
    다른 순간이 오고, 그때부터 두 판은 다른 판이 된다."""
    from aircombat_gym.core.aircraft import Aircraft
    from aircombat_gym.wvr.engagement import look
    B = n_matches
    n = int(round(seconds / DT_DEC))
    acs = [[Aircraft(h0_ft=20000.0) for _ in range(2)] for _ in range(B)]
    spawns = [fair_spawn(np.random.default_rng(500 + i)) for i in range(B)]
    for i in range(B):
        for j in range(2):
            acs[i][j].reset(**spawns[i][j])
    fdms = [acs[i][j].backend._fdm for i in range(B) for j in range(2)]
    gpu = make_stack(stack, 2 * B, device, mass_mode)
    gpu.seed_from_jsbsim(fdms, acs[0][0].backend._lat0, acs[0][0].backend._lon0)

    sc_ref = [Scorer() for _ in range(B)]
    sc_gpu = [Scorer() for _ in range(B)]
    done_ref = [""] * B
    done_gpu = [""] * B
    dp = torch.zeros(2 * B, device=device, dtype=torch.float64)
    dv = torch.zeros_like(dp)
    flips = same = 0
    act_diff = act_total = 0
    first_div = [None] * B          # 두 경로의 행동이 처음 갈린 시각
    for k in range(n):
        # --- JSBSim 경로: 자기 상태로 판단하고 한 스텝
        ref_states = [[acs[i][j].state for j in range(2)] for i in range(B)]
        eng_ref = [[look(_view_ref(ref_states[i][a]), _view_ref(ref_states[i][1 - a]),
                         WEZ_CONE_DEG) for a in (0, 1)] for i in range(B)]
        gpu_rows = gpu.contract().cpu().numpy()
        eng_gpu = [[look(_view_gpu(gpu_rows[2 * i + a]),
                         _view_gpu(gpu_rows[2 * i + 1 - a]), WEZ_CONE_DEG)
                    for a in (0, 1)] for i in range(B)]
        for i in range(B):
            for j in range(2):
                sr = ref_states[i][j]
                ar = ace_act(eng_ref[i][j], sr.psi, sr.h_ft,
                             ref_states[i][1 - j].h_ft)
                ag = ace_act(eng_gpu[i][j], gpu_rows[2 * i + j][5],
                             gpu_rows[2 * i + j][2] / FT,
                             gpu_rows[2 * i + 1 - j][2] / FT)
                act_total += 1
                if ar != ag:
                    act_diff += 1
                    if first_div[i] is None:
                        first_div[i] = k * DT_DEC
                acs[i][j].step(*ar)
                dp[2 * i + j], dv[2 * i + j] = ag
                if eng_ref[i][j].in_wez != eng_gpu[i][j].in_wez:
                    flips += 1
                else:
                    same += 1
        gpu.step(dp, dv)
        for i in range(B):
            if not done_ref[i]:
                sc_ref[i].tick(eng_ref[i])
                done_ref[i] = sc_ref[i].verdict()
            if not done_gpu[i]:
                sc_gpu[i].tick(eng_gpu[i])
                done_gpu[i] = sc_gpu[i].verdict()
        if verbose and (k + 1) % 600 == 0:
            print(f"    t={(k+1)*DT_DEC:6.1f}s  행동 불일치 누적 "
                  f"{act_diff/max(act_total,1)*100:5.2f} %")
    for i in range(B):
        done_ref[i] = done_ref[i] or "timeout"
        done_gpu[i] = done_gpu[i] or "timeout"
    return dict(ref=sc_ref, gpu=sc_gpu, out_ref=done_ref, out_gpu=done_gpu,
                flips=flips, wez_total=flips + same,
                act_diff=act_diff, act_total=act_total, first_div=first_div,
                B=B)


def report_duels(d):
    from collections import Counter
    cr, cg = Counter(d["out_ref"]), Counter(d["out_gpu"])
    keys = sorted(set(cr) | set(cg))
    print(f"\n  == 결과 분포 ({d['B']} 판, ace 대 ace, {T_MAX:.0f} s) ==")
    print(f"     {'결과':10s} {'JSBSim':>8} {'GPU':>8}")
    for k in keys:
        print(f"     {k:10s} {cr.get(k,0):8d} {cg.get(k,0):8d}")
    agree = sum(a == b for a, b in zip(d["out_ref"], d["out_gpu"]))
    print(f"     판별 일치: {agree}/{d['B']}")
    print(f"\n  == 판정·행동 ==")
    print(f"     WEZ 판정 뒤집힘  {d['flips']/max(d['wez_total'],1)*100:7.4f} % "
          f"({d['flips']:,} / {d['wez_total']:,})")
    print(f"     봇 행동 불일치   {d['act_diff']/max(d['act_total'],1)*100:7.4f} % "
          f"({d['act_diff']:,} / {d['act_total']:,})")
    fd = [x for x in d["first_div"] if x is not None]
    if fd:
        print(f"     행동이 처음 갈린 시각: 중앙 {np.median(fd):5.1f} s, "
              f"최소 {min(fd):5.1f} s, 최대 {max(fd):5.1f} s "
              f"({len(fd)}/{d['B']} 판에서 발생)")
    for tag, sc in (("JSBSim", d["ref"]), ("GPU", d["gpu"])):
        h0 = np.array([s.health[0] for s in sc])
        h1 = np.array([s.health[1] for s in sc])
        mr = np.array([s.min_range for s in sc])
        fw = [s.first_wez[0] for s in sc if s.first_wez[0] is not None]
        wz = np.array([s.wez_time[0] + s.wez_time[1] for s in sc])
        print(f"\n     [{tag}] 체력 끝값 평균 {h0.mean():.3f} / {h1.mean():.3f}   "
              f"최소거리 중앙 {np.median(mr):7.1f} m   "
              f"WEZ 총시간 중앙 {np.median(wz):5.2f} s   "
              f"첫 WEZ 중앙 {np.median(fw) if fw else float('nan'):5.1f} s "
              f"({len(fw)}/{len(sc)})")


# =============================================================================
# 5. 혼돈 바닥 -- 포팅이 아무리 정확해도 못 넘는 선
# =============================================================================
def chaos_floor(seconds=200.0, seed=1, eps_kt=1e-6, cases=6):
    """JSBSim 을 **JSBSim 자신과** 비교한다.  초기 속도만 1e-6 kt 다르게 준다.

    같은 코드·같은 명령이므로 벌어지는 것은 전부 비선형 증폭이다.  포팅 오차를
    이 값과 견줘야 "포팅이 나쁘다" 와 "이 계는 원래 이렇다" 를 구분할 수 있다.
    """
    from aircombat_gym.core.aircraft import Aircraft
    n = int(round(seconds / DT_DEC))
    out = []
    for c in range(cases):
        rng = np.random.default_rng(900 + c)
        acts = action_stream(n, rng)
        v0 = float(np.random.default_rng(900 + c).uniform(320.0, 620.0))
        a = Aircraft(h0_ft=20000.0); a.reset(0.0, 0.0, 0.0, v0)
        b = Aircraft(h0_ft=20000.0); b.reset(0.0, 0.0, 0.0, v0 + eps_kt)
        d = []
        for k, (p, q) in enumerate(acts):
            a.step(p, q); b.step(p, q)
            sa, sb = a.state, b.state
            d.append(math.dist((sa.x, sa.y, sa.h), (sb.x, sb.y, sb.h)))
        out.append(d)
    D = np.array(out)
    print(f"\n=== 5. 혼돈 바닥 (JSBSim vs JSBSim, 초기속도만 {eps_kt:g} kt 차이, "
          f"{cases} 케이스) ===")
    print(f"  {'시점':>8} {'위치차 중앙[m]':>16} {'최대[m]':>14}")
    for t in (10.0, 60.0, 120.0, min(seconds, 200.0)):
        k = int(round(t / DT_DEC)) - 1
        if k >= D.shape[1]:
            continue
        print(f"  {t:7.0f}s {np.median(D[:, k]):16.3f} {D[:, k].max():14.3f}")
    return D




# =============================================================================
# 6. 실제 출하물(`combat_plant.FullDynamics`) 어댑터
# =============================================================================
class PlantStack:
    """`combat_plant.FullDynamics` 를 `GpuStack` 과 같은 인터페이스로 감싼다.

    `GpuStack` 은 이 파일이 직접 배선한 것이고 `FullDynamics` 는 실제로 출하될
    계층이다.  둘 다 같은 잣대로 재야 "내 배선이 좋은 것"과 "포팅이 좋은 것"을
    구분할 수 있다.  `B` 는 **기체 수**이고 `FullDynamics` 의 `n` 은 판 수라
    2 로 나눠 넘긴다.

    **차이 하나를 알고 있어야 한다.**  `FullDynamics.reset` 은 계약 9 개만 보고
    기체를 세운다 -- 각속도 0, FCS 적분기 기본값, 스풀은 스로틀에서 유도.
    JSBSim 의 `Aircraft.reset` 은 `do_trim(1)` 의 출력(피치트림 -0.058, N2,
    조종면 위치, 센서 지연버퍼)을 물고 시작한다.  그래서 첫 1 초의 과도응답
    차이는 포팅 오차가 아니라 **초기조건 차이**다.
    """

    def __init__(self, B, device="cpu", dtype=torch.float64, **_):
        from combat_plant import FullDynamics
        assert B % 2 == 0, "기체 수는 짝수여야 한다 (판당 2 대)"
        self.B, self.device, self.dtype = B, torch.device(device), dtype
        self.dyn = FullDynamics(n=B // 2, device=device, dtype=dtype)
        self.S = None

    def seed_from_jsbsim(self, fdms, lat0, lon0):
        rows = []
        for f in fdms:
            lat = math.radians(f["position/lat-geod-deg"])
            lon = f["position/long-gc-rad"]
            rows.append([(lon - lon0) * R_EARTH * math.cos(lat0),
                         (lat - lat0) * R_EARTH,
                         f["position/h-sl-ft"] * FT,
                         f["attitude/phi-rad"], f["attitude/theta-rad"],
                         f["attitude/psi-rad"],
                         f["velocities/v-east-fps"] * FT,
                         f["velocities/v-north-fps"] * FT,
                         -f["velocities/v-down-fps"] * FT])
        self.S = torch.as_tensor(rows, device=self.device,
                                 dtype=self.dtype).reshape(-1, 2, 9)
        self.dyn.reset(self.S)

    def step(self, dpsi, dv):
        d = lambda t: t.reshape(-1, 2).to(device=self.device, dtype=self.dtype)
        self.S = self.dyn.step(self.S, d(dpsi), d(dv), torch.zeros_like(d(dpsi)))
        return self.S.reshape(-1, 9)

    def contract(self):
        return self.S.reshape(-1, 9)


def make_stack(kind, B, device, mass_mode):
    """`mine` = 이 파일의 배선, `plant` = 출하될 `combat_plant.FullDynamics`."""
    if kind == "plant":
        return PlantStack(B, device=device, dtype=torch.float64)
    return GpuStack(B, device=device, dtype=torch.float64, mass_mode=mass_mode)




# =============================================================================
# 7. 정책이 모는 종단 검증 + 비행영역별 오차
# =============================================================================
# `my_env_config` 의 학습 배치.  JSBSim 기준선(`my_h2h.py ace ace`)이 쓰는 값이다.
ABEAM_SEP_M = 609.6           # my_env_config.Spawn.separation_m
ABEAM_JITTER_DEG = 10.0
OWN_SPEED_KT = (300.0, 600.0)
FOE_SPEED_KT = 325.0
TRAIN_T_MAX = 200.0           # my_env_config.TRAIN_T_MAX


def abeam_spawn(rng, swap_p=0.0):
    """`my_env_config.Task._abeam` 과 같은 초기 기하.

    `swap_p` 기본 0 은 `my_h2h.py` 와 맞춘 것이다 -- 거기 `Match.swap_seats`
    가 False 라 좌석 교대를 안 한다.  `combat.BatchEngine` 은 기본 0.7 이다
    (180 도 회전 대칭이라 물리적으로는 같은 문제지만, 좌석 라벨이 달라진다).
    """
    j = ABEAM_JITTER_DEG
    p0 = math.radians(rng.uniform(-j, j))
    p1 = math.radians(180.0 + rng.uniform(-j, j))
    v0 = float(rng.uniform(*OWN_SPEED_KT))
    v1 = FOE_SPEED_KT
    a = dict(x=-0.5 * ABEAM_SEP_M, y=0.0, psi=p0, v_kt=v0)
    b = dict(x=+0.5 * ABEAM_SEP_M, y=0.0, psi=p1, v_kt=v1)
    if rng.random() < swap_p:
        a, b = (dict(b, x=a["x"]), dict(a, x=b["x"]))
    return [a, b]


# --- 조종자 ------------------------------------------------------------------
class AceDriver:
    """스크립트 `ace`.  두 경로에서 완전히 같은 결정을 낸다 (행동 불일치 0)."""
    name = "ace"
    needs_obs = False

    def act(self, eng, psi, h_ft, foe_h_ft):
        return ace_act(eng, psi, h_ft, foe_h_ft)


class PolicyDriver:
    """`my_network.load` 로 연 가중치, argmax.  `weights=None` 이면 무작위 초기화.

    **프레임 스태킹 규약은 `my_network.FrameStacker` 그대로**다 -- 새 관측이 맨
    뒤, 판 시작 버퍼 0.  양쪽 경로가 같은 클래스 인스턴스(같은 가중치)를 쓰고
    관측만 자기 경로 상태에서 만든다.  그래서 행동이 갈리면 원인은 물리뿐이다.
    """
    needs_obs = True

    def __init__(self, weights=None, device="cpu", seed=0):
        import my_network
        self.n_stack = my_network.FRAME_STACK
        if weights is None:
            from gymnasium import spaces
            obs_space = spaces.Box(-np.inf, np.inf, shape=(49 * self.n_stack,),
                                   dtype=np.float32)
            act_space = spaces.Discrete(9)
            torch.manual_seed(seed)
            self.pol = my_network.blank_policy(obs_space, act_space, device)
            self.name = f"random(seed {seed})"
        else:
            self.pol = my_network.load(weights, device).policy
            self.name = Path(weights).parent.name
        self.pol.set_training_mode(False)
        self.device = device

    @torch.no_grad()
    def act_batch(self, stacked):
        return self.pol._predict(stacked.to(self.device), deterministic=True)


def _roll_stack(buf, o, dim):
    """`my_network.FrameStacker.push` 와 같은 규약 (새 것이 맨 뒤)."""
    return torch.cat((buf[:, dim:], o), dim=1)


class _Path:
    """한 경로(JSBSim 또는 GPU)의 상태·관측·기록을 한 묶음으로."""

    def __init__(self, tag, B, obs_dim, n_stack, device, t_max):
        from student.gpu.obs import BatchState
        self.tag = tag
        self.B = B
        self.obs = [BatchState(B, dt=DT_DEC, t_max=t_max, device=device)
                    for _ in range(2)]        # 좌석별로 누적이 다르다
        self.stack = [torch.zeros(B, obs_dim * n_stack) for _ in range(2)]
        self.sc = [Scorer() for _ in range(B)]
        self.done = [""] * B
        self.first_kill = [None] * B
        self.longest = np.zeros((B, 2))
        self._streak = np.zeros((B, 2))
        self.rng_med = [[] for _ in range(B)]
        self.health_curve = []                 # (T, B, 2)
        self.regime = []                       # (v_kt, |phi|deg) 표본

    def score(self, eng, k):
        for i in range(self.B):
            if not self.done[i]:
                self.sc[i].tick(eng[i])
                self.done[i] = self.sc[i].verdict()
                if self.done[i] in ("kill", "died", "mutual") \
                        and self.first_kill[i] is None:
                    self.first_kill[i] = self.sc[i].t
            for s in (0, 1):
                if eng[i][s].in_wez:
                    self._streak[i, s] += DT_DEC
                    self.longest[i, s] = max(self.longest[i, s],
                                             self._streak[i, s])
                else:
                    self._streak[i, s] = 0.0
            self.rng_med[i].append(eng[i][0].r)


def run_policy_duels(n_matches=200, driver="ace", weights=None, stack="plant",
                     seconds=TRAIN_T_MAX, device="cpu", swap_p=0.0, seed0=9000,
                     verbose=True):
    """같은 스폰·같은 조종자를 두 경로에 태우고 중간 분포를 전부 기록한다.

    두 경로가 **각자 자기 상태로** 판단한다.  스폰이 같으므로 짝지은 비교가
    되고, 결과 비율만 보는 것보다 훨씬 예민하다.
    """
    from aircombat_gym.core.aircraft import Aircraft
    from aircombat_gym.wvr.engagement import look
    from student.gpu.obs import DIM as OBS_DIM
    B = n_matches
    n = int(round(seconds / DT_DEC))
    drv = AceDriver() if driver == "ace" else PolicyDriver(
        weights, device=device, seed=seed0)
    n_stack = getattr(drv, "n_stack", 1)

    spawns = [abeam_spawn(np.random.default_rng(seed0 + i), swap_p)
              for i in range(B)]
    acs = [[Aircraft(h0_ft=20000.0) for _ in range(2)] for _ in range(B)]
    for i in range(B):
        for j in range(2):
            acs[i][j].reset(**spawns[i][j])
    fdms = [acs[i][j].backend._fdm for i in range(B) for j in range(2)]
    gpu = make_stack(stack, 2 * B, device, "ramp")
    gpu.seed_from_jsbsim(fdms, acs[0][0].backend._lat0, acs[0][0].backend._lon0)

    P = {t: _Path(t, B, OBS_DIM, n_stack, device, seconds)
         for t in ("jsbsim", "gpu")}
    dp = torch.zeros(2 * B, dtype=torch.float64)
    dv = torch.zeros_like(dp)
    act_diff = act_total = 0
    first_div = [None] * B
    ref_S = torch.zeros(B, 2, 9, dtype=torch.float64)

    for k in range(n):
        # --- 두 경로의 계약 상태 (B,2,9) --------------------------------------
        for i in range(B):
            for j in range(2):
                s = acs[i][j].state
                vh = s.v * math.cos(s.gamma)
                ref_S[i, j] = torch.tensor(
                    [s.x, s.y, s.h, s.phi, s.theta, s.psi,
                     math.sin(s.track) * vh, math.cos(s.track) * vh, s.h_dot],
                    dtype=torch.float64)
        gpu_S = gpu.contract().reshape(B, 2, 9).cpu()
        SS = {"jsbsim": ref_S, "gpu": gpu_S}

        acts = {}
        for tag, S in SS.items():
            p = P[tag]
            eng = [[look(_view_gpu(S[i, a].numpy()), _view_gpu(S[i, 1 - a].numpy()),
                         WEZ_CONE_DEG) for a in (0, 1)] for i in range(B)]
            if drv.needs_obs:
                a_idx = []
                for s in (0, 1):
                    Sv = S if s == 0 else S.flip(1)
                    o = p.obs[s](Sv.float())
                    p.stack[s] = _roll_stack(p.stack[s], o, OBS_DIM)
                    a_idx.append(drv.act_batch(p.stack[s]).cpu())
                for s in (0, 1):
                    p.obs[s].note_action(a_idx[s])
                acts[tag] = [torch.stack([decode_grid(int(a_idx[s][i]))
                                          for s in (0, 1)])
                             for i in range(B)]
            else:
                acts[tag] = [torch.tensor(
                    [drv.act(eng[i][s], float(S[i, s, 5]),
                             float(S[i, s, 2]) / FT, float(S[i, 1 - s, 2]) / FT)
                     for s in (0, 1)]) for i in range(B)]
            p.score(eng, k)
            p.health_curve.append([list(p.sc[i].health) for i in range(B)])
            if tag == "jsbsim":
                v = torch.linalg.vector_norm(S[..., 6:9], dim=-1) / KT
                p.regime.append(torch.stack(
                    (v.reshape(-1), torch.abs(S[..., 3]).reshape(-1) * DEG), -1))

        # --- 두 경로에 각자의 행동을 먹인다 ----------------------------------
        for i in range(B):
            for j in range(2):
                ar = tuple(float(x) for x in acts["jsbsim"][i][j])
                ag = tuple(float(x) for x in acts["gpu"][i][j])
                act_total += 1
                if ar != ag:
                    act_diff += 1
                    if first_div[i] is None:
                        first_div[i] = k * DT_DEC
                acs[i][j].step(*ar)
                dp[2 * i + j], dv[2 * i + j] = ag
        gpu.step(dp, dv)
        if verbose and (k + 1) % 1000 == 0:
            print(f"    t={(k+1)*DT_DEC:6.1f}s  행동 불일치 누적 "
                  f"{act_diff / max(act_total, 1) * 100:6.3f} %")
    for tag in P:
        P[tag].done = [d or "timeout" for d in P[tag].done]
    return dict(P=P, act_diff=act_diff, act_total=act_total,
                first_div=first_div, B=B, driver=drv.name, n=n,
                seconds=seconds)


def decode_grid(a: int):
    """Discrete(9) -> (dpsi_deg, dv_kt).  `wvr/actions.decode` 의 고도 닫힌 판."""
    h = (-30.0, 0.0, 30.0)[(a // 3) % 3]
    v = (-20.0, 0.0, 20.0)[a % 3]
    return torch.tensor([h, v], dtype=torch.float64)


def report_policy(d):
    """중간 분포 전부.  결과 비율만 보면 원인을 못 찾는다."""
    from collections import Counter
    B = d["B"]
    print(f"\n  조종자 {d['driver']},  {B} 판,  {d['seconds']:.0f} s,  ABEAM 배치")
    rows = {}
    for tag in ("jsbsim", "gpu"):
        p = d["P"][tag]
        c = Counter(p.done)
        wez = np.array([[s.wez_time[0], s.wez_time[1]] for s in p.sc])
        mr = np.array([s.min_range for s in p.sc])
        fw = np.array([[np.nan if s.first_wez[j] is None else s.first_wez[j]
                        for j in (0, 1)] for s in p.sc])
        hp = np.array([[s.health[0], s.health[1]] for s in p.sc])
        kt = np.array([np.nan if t is None else t for t in p.first_kill])
        med = np.array([np.median(r) for r in p.rng_med])
        rows[tag] = dict(c=c, wez=wez, longest=p.longest, mr=mr, fw=fw, hp=hp,
                         kt=kt, med=med)
    print(f"\n  == 결과 분포 ==")
    keys = ["kill", "died", "mutual", "timeout"]
    print(f"     {'결과':10s} {'JSBSim':>10} {'GPU':>10} {'차이[%p]':>10}")
    for k in keys:
        a = rows["jsbsim"]["c"].get(k, 0) / B * 100
        b = rows["gpu"]["c"].get(k, 0) / B * 100
        print(f"     {k:10s} {a:9.1f}% {b:9.1f}% {b - a:+9.1f}")
    agree = sum(x == y for x, y in zip(d["P"]["jsbsim"].done, d["P"]["gpu"].done))
    se = math.sqrt(max(rows["jsbsim"]["c"].get("timeout", 0) / B
                       * (1 - rows["jsbsim"]["c"].get("timeout", 0) / B), 1e-9) / B)
    print(f"     판별 일치 {agree}/{B}   (timeout 1시그마 = {se*100:.2f} %p)")

    def two(name, fn, unit=""):
        a, b = fn(rows["jsbsim"]), fn(rows["gpu"])
        print(f"     {name:26s} {np.nanmedian(a):9.3f} {np.nanmedian(b):9.3f}"
              f"  {np.nanmean(a):9.3f} {np.nanmean(b):9.3f}  {unit}")

    print(f"\n  == 중간 분포 ==  {'':26s}{'중앙 JSB':>9}{'중앙 GPU':>10}"
          f"{'평균 JSB':>10}{'평균 GPU':>10}")
    two("WEZ 체류 총합 (양측 합)", lambda r: r["wez"].sum(1), "s")
    two("WEZ 최장 연속 (최대쪽)", lambda r: r["longest"].max(1), "s")
    two("첫 WEZ 진입 시각", lambda r: np.nanmin(r["fw"], 1), "s")
    two("격추 시각", lambda r: r["kt"], "s")
    two("최소 거리", lambda r: r["mr"], "m")
    two("거리 중앙값", lambda r: r["med"], "m")
    two("체력 합 (끝)", lambda r: r["hp"].sum(1), "")
    for tag in ("jsbsim", "gpu"):
        fw = rows[tag]["fw"]
        print(f"     [{tag:7s}] 첫 WEZ 가 있는 판 "
              f"{int(np.isfinite(fw).any(1).sum())}/{B},  "
              f"WEZ 체류 0 인 판 {int((rows[tag]['wez'].sum(1) == 0).sum())}")

    # --- 누적 피해 곡선 -----------------------------------------------------
    print(f"\n  == 누적 피해 곡선 (체력 합 2.0 에서 시작) ==")
    print(f"     {'t[s]':>6} {'JSBSim':>9} {'GPU':>9} {'차이':>8}")
    for t in (10, 20, 30, 50, 75, 100, 150, int(d["seconds"])):
        k = min(int(t / DT_DEC), d["n"]) - 1
        a = np.array(d["P"]["jsbsim"].health_curve[k]).sum(1).mean()
        b = np.array(d["P"]["gpu"].health_curve[k]).sum(1).mean()
        print(f"     {t:6d} {a:9.4f} {b:9.4f} {b - a:+8.4f}")

    print(f"\n  == 행동 ==")
    print(f"     불일치 {d['act_diff'] / max(d['act_total'], 1) * 100:7.4f} % "
          f"({d['act_diff']:,} / {d['act_total']:,})")
    fd = [x for x in d["first_div"] if x is not None]
    if fd:
        print(f"     처음 갈린 시각 중앙 {np.median(fd):6.2f} s  "
              f"최소 {min(fd):6.2f}  최대 {max(fd):6.2f}  "
              f"({len(fd)}/{d['B']} 판)")
    else:
        print("     한 판도 안 갈렸다 (양쪽이 같은 수를 뒀다)")

    # --- 타임아웃 판만 따로 ---------------------------------------------------
    to_j = np.array([o == "timeout" for o in d["P"]["jsbsim"].done])
    to_g = np.array([o == "timeout" for o in d["P"]["gpu"].done])
    print(f"\n  == 시간초과 판의 정체 ==")
    print(f"     양쪽 다 timeout   {int((to_j & to_g).sum())}")
    print(f"     JSBSim 만 timeout {int((to_j & ~to_g).sum())}")
    print(f"     GPU 만 timeout    {int((~to_j & to_g).sum())}")
    if to_j.sum():
        print(f"     [JSBSim timeout 판] WEZ 체류 중앙 "
              f"{np.median(rows['jsbsim']['wez'].sum(1)[to_j]):6.2f} s, "
              f"최소거리 중앙 {np.median(rows['jsbsim']['mr'][to_j]):7.1f} m")
    sel = to_j & ~to_g
    if sel.sum():
        print(f"     [JSBSim 만 timeout 인 판] JSBSim WEZ 체류 중앙 "
              f"{np.median(rows['jsbsim']['wez'].sum(1)[sel]):6.2f} s, "
              f"GPU 는 {np.median(rows['gpu']['wez'].sum(1)[sel]):6.2f} s "
              f"-> GPU 결과 "
              f"{Counter([d['P']['gpu'].done[i] for i in np.where(sel)[0]])}")
    return rows


# --- 비행영역별 궤적 오차 -----------------------------------------------------
def regime_error(cases=8, seconds=60.0, device="cpu", stack="mine",
                 mass_mode="ramp", seed0=4000):
    """**같은 행동 열**을 두 경로에 먹이고, 매 스텝 오차를 그때의 비행조건으로
    나눠 담는다.  `ace` 가 절대 안 가는 저속·대뱅크 구간에서 포팅이 더 나쁜지를
    본다.  행동은 무작위(1~3 초 유지)라 포락선을 넓게 훑는다."""
    from aircombat_gym.core.aircraft import Aircraft
    n = int(round(seconds / DT_DEC))
    B = cases
    acs = [Aircraft(h0_ft=20000.0) for _ in range(2 * B)]
    rng = np.random.default_rng(seed0)
    v0s = [float(rng.uniform(300.0, 640.0)) for _ in range(2 * B)]
    for a, v in zip(acs, v0s):
        a.reset(0.0, 0.0, float(rng.uniform(0, 2 * math.pi)), v)
    gpu = make_stack(stack, 2 * B, device, mass_mode)
    gpu.seed_from_jsbsim([a.backend._fdm for a in acs],
                         acs[0].backend._lat0, acs[0].backend._lon0)
    streams = [action_stream(n, np.random.default_rng(seed0 + 17 * i))
               for i in range(2 * B)]
    dp = torch.zeros(2 * B, dtype=torch.float64)
    dv = torch.zeros_like(dp)
    rec = []
    for k in range(n):
        for i, a in enumerate(acs):
            p, q = streams[i][k]
            a.step(p, q)
            dp[i], dv[i] = p, q
        S = gpu.step(dp, dv).cpu().numpy()
        for i, a in enumerate(acs):
            s = a.state
            if not s.flyable:
                continue
            rec.append((s.v / KT, abs(math.degrees(s.phi)),
                        math.degrees(abs(s.alpha)),
                        math.dist((S[i][0], S[i][1], S[i][2]), (s.x, s.y, s.h)),
                        abs(math.degrees((S[i][5] - s.psi + math.pi)
                                         % (2 * math.pi) - math.pi)),
                        abs(math.sqrt(S[i][6] ** 2 + S[i][7] ** 2 + S[i][8] ** 2)
                            / KT - s.v / KT),
                        (k + 1) * DT_DEC))
    R = np.array(rec)
    print(f"\n=== 8. 비행영역별 궤적 오차 ({B*2} 대, {seconds:.0f} s, "
          f"무작위 명령, 스택 {stack}) ===")
    print("  같은 행동 열이므로 오차는 전부 물리 차이다.  시간이 지날수록 커지니"
          "\n  구간별 비교는 **같은 시간대 안에서** 보라 (t 중앙값을 같이 적었다).")
    for label, col, edges in (("속도 [kt]", 0, [250, 320, 380, 440, 500, 560, 700]),
                              ("뱅크 |phi| [deg]", 1, [0, 20, 40, 60, 70, 75, 90]),
                              ("받음각 [deg]", 2, [0, 3, 6, 9, 12, 15, 30])):
        print(f"\n  {label:18s} {'표본':>8} {'t중앙[s]':>9} {'위치[m] 중앙':>13} "
              f"{'90%':>9} {'기수[deg]':>11} {'속도[kt]':>10}")
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (R[:, col] >= lo) & (R[:, col] < hi)
            if m.sum() < 30:
                continue
            print(f"  {lo:6.0f}~{hi:<6.0f}    {int(m.sum()):8d} "
                  f"{np.median(R[m, 6]):9.1f} {np.median(R[m, 3]):13.2f} "
                  f"{np.percentile(R[m, 3], 90):9.2f} "
                  f"{np.median(R[m, 4]):11.4f} {np.median(R[m, 5]):10.4f}")
    # 시간을 고정한 뒤 구간을 보는 표 -- 위 표의 교란을 없앤다
    print(f"\n  == 시간대를 고정한 비교 (t = 20~40 s 만) ==")
    win = (R[:, 6] >= 20.0) & (R[:, 6] < 40.0)
    for label, col, edges in (("속도", 0, [250, 380, 460, 540, 700]),
                              ("뱅크", 1, [0, 30, 55, 70, 90]),
                              ("받음각", 2, [0, 5, 9, 13, 30])):
        out = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = win & (R[:, col] >= lo) & (R[:, col] < hi)
            out.append(f"{lo:.0f}~{hi:.0f}: "
                       f"{np.median(R[m, 3]):6.1f} m ({int(m.sum())})"
                       if m.sum() >= 30 else f"{lo:.0f}~{hi:.0f}: --")
        print(f"     {label:6s} " + "   ".join(out))
    return R




# =============================================================================
# 9. 상태 분포 비교 -- 정책이 몰 때 궤적은 갈라져도 분포는 같아야 한다
# =============================================================================
def state_distribution(n_matches=24, weights=None, seconds=120.0, stack="plant",
                       device="cpu", seed0=7100, verbose=True):
    """같은 정책을 두 경로에 태우고 **주변분포**를 비교한다.

    정책이 몰면 `ace` 와 달리 양쪽이 1 초 안에 다른 수를 둔다 (관측 채널
    `opp_accel` 이 20 Hz 속도 차분이라 이득이 크다).  그러면 짝지은 궤적 비교는
    1 초 뒤부터 무의미해지고, **학습에 쓸 수 있는가**는 결국 "정책이 밟는 상태
    분포가 같은가" 다.  분위수로 비교한다.

    `weights=None` 이면 무작위 초기화 MLP -- `ace` 가 절대 안 가는 저속·고받음각
    구간까지 훨씬 넓게 훑는다.
    """
    from aircombat_gym.core.aircraft import Aircraft
    from student.gpu.obs import BatchState, DIM as OBS_DIM
    B = n_matches
    n = int(round(seconds / DT_DEC))
    drv = PolicyDriver(weights, device=device, seed=seed0)
    spawns = [abeam_spawn(np.random.default_rng(seed0 + i)) for i in range(B)]
    acs = [[Aircraft(h0_ft=20000.0) for _ in range(2)] for _ in range(B)]
    for i in range(B):
        for j in range(2):
            acs[i][j].reset(**spawns[i][j])
    gpu = make_stack(stack, 2 * B, device, "ramp")
    gpu.seed_from_jsbsim([acs[i][j].backend._fdm for i in range(B)
                          for j in range(2)],
                         acs[0][0].backend._lat0, acs[0][0].backend._lon0)
    obs = {t: [BatchState(B, dt=DT_DEC, t_max=seconds, device=device)
               for _ in range(2)] for t in ("jsbsim", "gpu")}
    st = {t: [torch.zeros(B, OBS_DIM * drv.n_stack) for _ in range(2)]
          for t in ("jsbsim", "gpu")}
    dp = torch.zeros(2 * B, dtype=torch.float64)
    dv = torch.zeros_like(dp)
    acc = {"jsbsim": [], "gpu": []}
    for k in range(n):
        ref = torch.zeros(B, 2, 9, dtype=torch.float64)
        for i in range(B):
            for j in range(2):
                s = acs[i][j].state
                vh = s.v * math.cos(s.gamma)
                ref[i, j] = torch.tensor(
                    [s.x, s.y, s.h, s.phi, s.theta, s.psi,
                     math.sin(s.track) * vh, math.cos(s.track) * vh, s.h_dot])
        SS = {"jsbsim": ref, "gpu": gpu.contract().reshape(B, 2, 9).cpu()}
        act = {}
        for tag, S in SS.items():
            idx = []
            for s in (0, 1):
                Sv = S if s == 0 else S.flip(1)
                o = obs[tag][s](Sv.float())
                st[tag][s] = _roll_stack(st[tag][s], o, OBS_DIM)
                idx.append(drv.act_batch(st[tag][s]).cpu())
            for s in (0, 1):
                obs[tag][s].note_action(idx[s])
            act[tag] = idx
            v = torch.linalg.vector_norm(S[..., 6:9], dim=-1) / KT
            acc[tag].append(torch.stack((
                v.reshape(-1),
                (torch.abs(S[..., 3]) * DEG).reshape(-1),         # |bank|
                (S[..., 4] * DEG).reshape(-1),                    # pitch
                (S[..., 2] / FT).reshape(-1),                     # h [ft]
                (S[..., 8]).reshape(-1)), -1))                    # climb [m/s]
        for i in range(B):
            for j in range(2):
                hr, vr = decode_grid(int(act["jsbsim"][j][i]))
                hg, vg = decode_grid(int(act["gpu"][j][i]))
                acs[i][j].step(float(hr), float(vr))
                dp[2 * i + j], dv[2 * i + j] = float(hg), float(vg)
        gpu.step(dp, dv)
        if verbose and (k + 1) % 800 == 0:
            print(f"    t={(k+1)*DT_DEC:6.1f}s")
    A = {t: torch.cat(v).numpy() for t, v in acc.items()}
    labels = ["속도 [kt]", "뱅크 |phi| [deg]", "피치 [deg]", "고도 [ft]",
              "상승률 [m/s]"]
    print(f"\n=== 9. 상태 주변분포 ({drv.name}, {B} 판 x 2 대, "
          f"{seconds:.0f} s, 스택 {stack}) ===")
    print("  같은 정책이지만 양쪽이 다른 수를 두므로 **짝지은 비교가 아니다** -- "
          "분포가 같은지만 본다.")
    qs = [1, 5, 25, 50, 75, 95, 99]
    for c, lab in enumerate(labels):
        a = np.percentile(A["jsbsim"][:, c], qs)
        b = np.percentile(A["gpu"][:, c], qs)
        print(f"\n  {lab}")
        print("     분위수  " + "".join(f"{q:>9d}%" for q in qs))
        print("     JSBSim  " + "".join(f"{x:10.2f}" for x in a))
        print("     GPU     " + "".join(f"{x:10.2f}" for x in b))
        print("     차이    " + "".join(f"{y - x:+10.2f}" for x, y in zip(a, b)))
    return A


# =============================================================================
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--aux", action="store_true", help="1. 배선 정적 검증")
    ap.add_argument("--single", action="store_true", help="2. 종단 궤적 대조")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seconds", type=float, default=200.0)
    ap.add_argument("--cases", type=int, default=6)
    ap.add_argument("--mass", default="ramp,constant",
                    help="쉼표로 여러 개.  ramp | constant")
    ap.add_argument("--duel", action="store_true", help="4. ace 대 ace 결과 분포")
    ap.add_argument("--chaos", action="store_true", help="5. 혼돈 바닥")
    ap.add_argument("--matches", type=int, default=20)
    ap.add_argument("--policy", action="store_true",
                    help="7. 정책이 모는 종단 검증")
    ap.add_argument("--dist", action="store_true",
                    help="9. 상태 주변분포 비교")
    ap.add_argument("--regime", action="store_true",
                    help="8. 비행영역별 궤적 오차")
    ap.add_argument("--driver", default="ace",
                    help="ace | policy")
    ap.add_argument("--weights", default=None,
                    help="가중치 zip.  없으면 무작위 초기화 MLP")
    ap.add_argument("--stack", default="mine",
                    help="mine = 이 파일의 배선, plant = combat_plant.FullDynamics")
    ap.add_argument("--json", default=None, help="결과 요약을 쓸 경로")
    a = ap.parse_args()
    if not (a.aux or a.single or a.duel or a.chaos or a.policy
            or a.regime or a.dist):
        a.aux = a.single = a.duel = a.chaos = True
    out = {}
    if a.aux:
        verify_aux(device=a.device)
    if a.single:
        marks = tuple(sorted({t for t in (10.0, 60.0, 200.0, a.seconds)
                              if t <= a.seconds}))
        pairs = [Pair(100 + i, a.seconds) for i in range(a.cases)]
        for mm in a.mass.split(","):
            print(f"\n=== 2. 종단 궤적 대조  (케이스 {a.cases} x 2 대, "
                  f"{a.seconds:.0f} s, 스택 {a.stack}, 질량모드 {mm}) ===")
            res = run_batch(pairs, mass_mode=mm, device=a.device,
                            stack=a.stack)
            r = analyse(res, marks=marks)
            obs_divergence(res, marks=marks)
            k = lambda t: int(round(t / DT_DEC)) - 1
            out[mm] = dict(
                flip_rate=r["flip_rate"], ref_wez_rate=r["ref_wez_rate"],
                only_ref=r["only_ref"], only_gpu=r["only_gpu"],
                total=r["total"],
                pos_med={f"{t:.0f}s": float(np.median(r["dpos"][k(t)]))
                         for t in marks},
                pos_max={f"{t:.0f}s": float(r["dpos"][k(t)].max())
                         for t in marks},
                psi_med={f"{t:.0f}s": float(np.median(r["dpsi"][k(t)]))
                         for t in marks},
                v_med={f"{t:.0f}s": float(np.median(r["dv"][k(t)]))
                       for t in marks})
    if a.chaos:
        chaos_floor(seconds=a.seconds)
    if a.duel:
        for mm in a.mass.split(","):
            print(f"\n=== 4. ace 대 ace 교전 ({a.matches} 판, "
                  f"스택 {a.stack}, 질량모드 {mm}) ===")
            d = run_duels(a.matches, mass_mode=mm, device=a.device,
                          stack=a.stack)
            report_duels(d)
            out.setdefault("duel", {})[mm] = dict(
                flip_rate=d["flips"] / max(d["wez_total"], 1),
                act_diff_rate=d["act_diff"] / max(d["act_total"], 1),
                out_ref=d["out_ref"], out_gpu=d["out_gpu"])
    if a.regime:
        regime_error(device=a.device, stack=a.stack)
    if a.dist:
        state_distribution(a.matches, weights=a.weights,
                           seconds=a.seconds, stack=a.stack,
                           device=a.device)
    if a.policy:
        d = run_policy_duels(a.matches, driver=a.driver,
                             weights=a.weights, stack=a.stack,
                             seconds=a.seconds, device=a.device)
        report_policy(d)
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1, ensure_ascii=False),
                                encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
