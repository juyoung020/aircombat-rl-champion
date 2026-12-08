"""진짜 물리 -- aero/propulsion/flcs/autopilot/rbdyn 을 하나로 묶는 계층.

`combat.BatchEngine` 이 요구하는 `Dynamics` 프로토콜을 구현한다.  다른 에이전트가
JSBSim 에서 옮겨 검증해 둔 다섯 모듈을 결정 한 번(20 Hz)당 물리 6 서브스텝
(120 Hz)으로 돌린다.

    정책 행동 (기수 델타 deg, 속도 델타 kt, 고도 델타 ft)
      -> BatchTargets     목표 갱신/동결          한 결정에 1 회
      -> [ 서브스텝 x6 @ 120 Hz ]
           보조량          alpha/beta/mach/qbar/vc/vg/n_pilot   (FGAuxiliary)
           BatchAutopilot  목표 -> 스틱·스로틀
           from_stick      위층 부호 규약 -> JSBSim fcs/*-cmd-norm
           BatchFLCS       -> 조종면 위치
           F100Turbine     -> 추력 (스풀 상태)
           F16Aero         -> 공력 힘·모멘트 (AERORP -> CG 이동)
           RigidBody6DOF   -> 6-DOF 적분
           MassModel       -> 연료 적분 (아래 "질량 램프")
      -> 계약 (B,2,9) 로 환원

**남의 파일은 읽기만 했다.**

질량 램프 -- 빠뜨리면 교전이 성립하지 않는다
--------------------------------------------
`jsbsim_f16.py:106-114` 의 "D21 constant mass" 코드가 `propulsion/refuel = 1` 을
켜는데, 이것은 연료를 **얼리는 게 아니라 초당 100 lb 씩 채운다.**  90 초 판에서
중량 +43 %, Ixx +67 % 다.  질량을 t=0 에 고정하면 기체가 너무 가벼워 선회 싸움이
끝나지 않는다 -- 실측으로 ace 대 ace 시간초과가 80 % (JSBSim 은 15 %) 였다.

계수와 7 점 관성표는 종단 검증 담당이 `gpu/e2e_validate.py` 의 `MassModel` 에
실측해 둔 것을 옮겼다.  **런타임 의존이 아니라 복사다** -- 그쪽 파일은 아직
바뀌는 중이라 import 로 묶으면 이 엔진이 같이 깨진다.  표를 고칠 일이 생기면
두 곳을 같이 고쳐야 한다.

보조량 계층 -- 실측으로 확정한 식
---------------------------------
JSBSim `FGAuxiliary` 가 하는 일이고, 다섯 모듈은 이 값들을 입력으로 받기만 하므로
아무도 안 만들어 뒀다.  `reference/random.npz` (실제 JSBSim 73,189 표본)와
대조해 확정했다 -- 추측한 것은 없다.

    alpha   = atan2(w, u)                              max 3.0e-8 rad
    beta    = atan2(v, sqrt(u^2+w^2))                  max 3.0e-8 rad
    mach    = vt / a(h)                                max 2.1e-7
    qbar    = 0.5 rho(h) vt^2                          max 5.5e-4 psf
    vc_kts  라일리 피토 + 충격압 역산                   max 6.0e-4 kt
    p/q/r_aero = p/q/r  (난류가 없으면 정확히 같다)     0
    n_pilot  아래 `pilot_accel_g`                      max 8.2e-7 g

`vc_kts` 의 함정: **충격압은 국소 정압 기준, 역산은 해면 정압 기준**이다.  둘을
같은 것으로 쓰면 20,000 ft 에서 250 kt 가까이 틀리고 FLCS 의 플랩 문턱(vc<250)과
롤·피치·요 이득 스케줄이 통째로 어긋난다.

트림 초기화 -- 리셋 직후 한 프레임이 판 전체를 바꾼다
------------------------------------------------------
`Aircraft.reset` 은 `do_trim(1)` 의 결과를 물고 시작한다.  계약 9 개에는 그것이
없으므로 (피치트림·받음각·N2·플랩·FCS 지연버퍼·**직전 프레임의 비력과 스틱**)
20,000 ft 트림 스윕(`_TRIM_ROWS`, 10 kt 격자)을 표로 넣어 속도로 보간한다.
없으면 첫 1 초가 통째로 과도응답이다 -- 특히 `vc` 지연버퍼가 0 으로 시작하면
**첫 프레임에 플랩이 펴진다.**

여기서 네 가지를 고쳤다 (ace 대 ace 16,384 판, 같은 시드로 하나씩 켜 가며 잼):

    옛것 전부                     시간초과 11.82 %  빠른좌석승 76.68 %
    + a_body 트림 씨앗                    11.77            76.81
    + tef 스위치                          14.01            75.51   <- 이게 범인
    + 10 kt 트림표                        13.96            75.56
    + 오토파일럿 출력 1 프레임 지연        13.86            75.53
    JSBSim                                13.8             75.5

**"자릿수가 맞는다" 는 인과가 아니다.**  `a_body` 씨앗은 리셋 직후 강하율을
-12.1 -> -7.5 ft/s (JSBSim -7.4) 로 **세 배 고쳤는데도** 판 분포는 0.05 %p 밖에
안 움직였다.  분포를 옮긴 것은 tef 한 줄이다.  둘 다 맞는 수정이지만 범인은
하나였다.  고치고 나서 **짝지어 재기 전에는 어느 쪽인지 알 수 없다.**

CUDA 그래프 -- 지켜야 하는 규칙
------------------------------
캡처된 커널은 **캡처 당시 주소**를 계속 읽는다.  그래서 스텝을 건너 사는 상태는
`self.x = torch.where(...)` 로 **재대입하면 안 된다** -- 그 텐서는 매 스텝 주소가
바뀌고 그래프는 영원히 워밍업 때 값에 멈춘다.  값은 멀쩡해 보인다.

다섯 모듈은 이제 전부 제자리 갱신(`copy_`/`masked_fill_`/`where(out=)`)이라
`combat_verify` [8] 이 12 스텝 뒤 감시 텐서 29 개의 `data_ptr()` 이 하나도 안
바뀌는지 확인한다.  (한동안 이 파일이 스텝 경계에서 버퍼를 묶었다 푸는
pin/collect 우회를 들고 있었는데, 상류가 고쳐져서 지웠다 -- 스텝당 복사 34 회가
사라졌다.)

서브스텝을 건너는 값(n_pilot·N2·연료·직전 힘·직전 각가속)은 **지역 변수 캐리**로
돌리고 스텝 경계에서만 버퍼로 `copy_` 한다.  같은 이유다.

리셋 경로도 통째로 그래프 안에 있다.  `rb.reset_masked` / `flcs.reset(mask=)` /
`ap.reset(mask=)` / `tg.reset(mask=)` 넷 다 호스트 동기화를 하지 않는다.

또 하나: 파이썬 실수로 자를 곳에서 `float(디바이스 텐서)` 를 부르면 그것이 곧
동기화라 캡처가 깨진다 (`cudaErrorStreamCaptureInvalidated`).  실제로 두 번 밟았다.
"""
from __future__ import annotations

import math
import os
import sys

import torch

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (_ROOT, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from student.gpu import rbdyn as RB                                  # noqa: E402
from student.gpu.aero import AeroState, F16Aero                      # noqa: E402
from student.gpu.autopilot import BatchAutopilot, BatchTargets       # noqa: E402
from student.gpu.flcs import (BatchFLCS, ELEVATOR_RANGE_RAD,         # noqa: E402
                              MACH_HI, TEF_HI_MACH_RAD, TEF_NORM_GAIN,
                              TEF_VC_KT)
from student.gpu.propulsion import F100Turbine, StdAtmosphere        # noqa: E402
from student.gpu.gym_trim import GymTrim                            # noqa: E402

# 오토파일럿과 무관한 조각은 `f16_core` 로 옮겼다 (2026-09-23, 식 그대로).
# 옛 이름(`CP.MassModel`, `P.LBF` ...)이 그대로 살도록 여기서 다시 내보낸다.
from student.gpu.f16_core import (  # noqa: E402,F401
    A_SL_FPS, DT_PHYS, EYEPOINT_IN, FF_RATE_DOWN_PPH_S, FF_RATE_UP_PPH_S,
    FPS_PER_KT, FT, G_STD_FPS2, KT_TO_MS, LBF, LBFFT, MassModel, P_SL_PSF,
    PHYSICS_HZ, R_ENG, RHO_SL, SLUG, SLUGFT2, _TRIM_ROWS, _TRIM_VT,
    eye_arm_ft, fuel_flow_pps, fuel_flow_seek, mach_from_impact_pressure,
    pilot_accel_g, pitot_total_pressure, tef_control_seed,
    vcalibrated_kts)

DECISION_HZ = 20.0
SUBSTEPS = int(round(PHYSICS_HZ / DECISION_HZ))       # 6, core/aircraft.py:36

#: 오토파일럿 스로틀 바이어스 (`AutopilotGainsT.thr_bias`).  목표와 정확히 같은
#: 상태(오차 0, 적분기 0)에서 나오는 명령이라 리셋 씨앗으로 쓴다.
AP_THR_BIAS = 0.45


# =============================================================================
# 동역학
# =============================================================================

class FullDynamics:
    """`combat.Dynamics` 프로토콜의 진짜 물리 구현.

        dyn = FullDynamics(n=4096, device="cuda")
        eng = combat.BatchEngine(n=4096, device="cuda", dynamics=dyn)

    내부 배치는 `N = n * 2` 로 편다 (판 x 기체).  다섯 모듈이 전부 1 차원 배치를
    받기 때문이고, 계약 경계에서만 `(n, 2, 9)` 로 되돌린다.
    """

    #: 주소가 안 바뀌어야 하는 상류 상태.  `combat_verify` [8] 이 자동으로 본다
    #: -- 누가 재대입을 들여오면 **그래프 모드에서만** 조용히 틀리기 때문이다.
    #:
    #: `_fresh` 는 강체 담당이 마스크 리셋과 같이 넣은 플래그다 (리셋된 판의
    #: AB 이력 3 칸을 다음 스텝에 현재 미분값으로 다시 채운다).  비공개 이름이라
    #: 빠져 있었는데, `guards.py` 가 잡아 줘서 넣었다.  전부 제자리 갱신
    #: (`fill_`/`|=`/`zero_`/`where(out=)`) 이라 그래프에서 그대로 돈다.
    _RB_STATE = ("pos_ned", "uvw", "quat", "pqr", "_fresh")
    _AP_STATE = ("_i_nz", "_i_v")
    _TG_STATE = ("psi_cmd", "v_cmd_kt", "alt_cmd_ft")

    def __init__(self, n: int, device="cuda", dtype=torch.float32,
                 integrator: str = "jsbsim", h0_ft: float = 20_000.0,
                 mass_ramp: bool = True, tables: str | None = None) -> None:
        self.n = int(n)
        self.N = self.n * 2
        self.device = torch.device(device)
        self.dtype = dtype
        self.h0_ft = float(h0_ft)

        dev = str(self.device)
        tab = tables or os.path.join(_HERE, "f16_tables.npz")
        # 수평 위치는 **원본 환경 좌표**로 (`rbdyn` 의 `gym_projection` 참조).
        self.rb = RB.RigidBody6DOF((self.N,), dt=DT_PHYS, device=self.device,
                                   dtype=dtype, integrator=integrator,
                                   gym_projection=True)
        self.flcs = BatchFLCS(self.N, device=dev, dtype=dtype, dt=DT_PHYS)
        self.ap = BatchAutopilot(self.N, device=dev, dtype=dtype, h0_ft=h0_ft)
        self.tg = BatchTargets(self.N, device=dev, dtype=dtype, h0_ft=h0_ft)
        self.aero = F16Aero(tab, device=dev, dtype=dtype)
        self.turbine = F100Turbine(tab, device=dev, dtype=dtype)
        self.atmos = StdAtmosphere(device=dev, dtype=dtype)
        self.mass = MassModel(self.N, self.device, dtype, enabled=mass_ramp)

        # 공력 기준점 (AERORP).  numpy 상수라 여기서 한 번만 꺼낸다.
        self._rp = tuple(float(v) for v in self.aero.aerorp_in)
        self._trim_vt = torch.tensor(_TRIM_VT, device=self.device, dtype=dtype)
        self._trim = torch.tensor(_TRIM_ROWS, device=self.device, dtype=dtype)
        # 리셋이 쓰는 표는 이쪽이다 (`gym_trim.py` -- 원본 백엔드가 푼 트림, 2 kt 격자,
        # 뱅크·외트뵈시·트림 스로틀·트림 비력 포함).  위 옛 표는 `combat_verify` 가
        # tef 스위치를 대조할 때만 읽는다.
        self._gym_trim = GymTrim(self.device, dtype)
        # 기본 질량을 배치 텐서로 (연료가 판마다 다르다).  `rb.step` 에는 매
        # 서브스텝 갱신본을 직접 넘기므로 이건 안전망이다.
        self.rb.mass_props = self.mass.props(self.mass.fuel)[0]

        z = torch.zeros(self.N, device=self.device, dtype=dtype)
        # 이 계층이 직접 드는 상태.  다섯 모듈의 상태는 **그쪽이 제자리로**
        # 갱신하므로(주소 불변 실측) 여기서 사본을 들 필요가 없다.
        self.n2 = z.clone()
        self.n2norm = z.clone()
        self.fuel = self.mass.fuel
        #: 연료유량 [pps].  **상태다** -- 목표로 곧장 못 간다 (`fuel_flow_seek`).
        self.ff_pps = z.clone()
        self.pitch_trim = z.clone()
        # 직전 프레임의 비중력 비력 [ft/s^2] 과 **관성계** 각가속도.
        self.a_body = torch.zeros(self.N, 3, device=self.device, dtype=dtype)
        self.wdot_i = torch.zeros(self.N, 3, device=self.device, dtype=dtype)
        self.n_pilot = torch.zeros(self.N, 3, device=self.device, dtype=dtype)
        self.n_pilot[:, 2] = -1.0
        #: **직전 물리 프레임의 오토파일럿 출력** `(N, 4)`
        #: = (aileron, elevator, rudder, throttle).  `_substep` 의
        #: "오토파일럿 출력 한 프레임 지연" 참조.
        self.ap_cmd = torch.zeros(self.N, 4, device=self.device, dtype=dtype)
        self.ap_cmd[:, 3] = AP_THR_BIAS
        #: 이 판의 첫 물리 프레임인가.  JSBSim 의 tpTrim 한 프레임을 흉내낸다
        #: (`_substep(first=True)` 참조).  `rb._fresh` 와 같은 구조다.
        self._engine_trim = torch.zeros(self.N, dtype=torch.bool,
                                        device=self.device)
        #: `rb.reset_masked` 에 넘길 계약 버퍼.  매번 새로 만들지 않는다.
        self._s9 = torch.zeros(self.N, 9, device=self.device, dtype=dtype)

    # -- 리셋 -----------------------------------------------------------------

    def _trim_at(self, vt_fps: torch.Tensor) -> torch.Tensor:
        """`(N, 5)` = (alpha, pitch_trim, elevator_rad, tef_control, N2)."""
        v = vt_fps.clamp(_TRIM_VT[0], _TRIM_VT[-1])      # 파이썬 상수로 자른다
        i = torch.bucketize(v, self._trim_vt).clamp(1, len(_TRIM_VT) - 1)
        v0, v1 = self._trim_vt[i - 1], self._trim_vt[i]
        w = ((v - v0) / (v1 - v0)).clamp(0.0, 1.0).unsqueeze(-1)
        return self._trim[i - 1] * (1.0 - w) + self._trim[i] * w

    def _gym_trim_at(self, vt_fps: torch.Tensor) -> torch.Tensor:
        """`(N, len(gym_trim.COLS))` -- 원본 백엔드 트림 표를 속도로 선형보간."""
        return self._gym_trim.at(vt_fps)

    def reset(self, S: torch.Tensor, mask: torch.Tensor | None = None) -> None:
        """`combat.Dynamics.reset`.  `mask` 는 `(B,)` -- 그 판만 새 기체로.

        **`S` 를 되받아 쓴다.**  계약이 준 `theta` 는 0 인데 실제 트림 자세는
        속도에 따라 최대 7.8 deg 기수 올림이다.  고쳐 쓰지 않으면 엔진이 들고
        있는 `S` 와 여기 상태가 한 스텝 어긋난다 (총구선은 기수라 조준각에
        그대로 들어온다).

        **`BatchTargets` 도 같이 민다.**  FLCS·오토파일럿만 되돌리고 목표를
        빼먹으면 죽은 판이 직전 판의 목표 기수·속도를 물고 부활한다.

        네 모듈 전부 마스크 리셋을 지원하므로 호스트 동기화가 없고, 따라서
        **이 경로가 통째로 CUDA 그래프 안에 들어간다** (auto-reset 이 그래프
        안에서 일어난다).
        """
        s = S.reshape(self.N, 9).to(device=self.device, dtype=self.dtype)
        x, y, h, _phi, _theta, psi, vx, vy, vz = s.unbind(-1)
        v_ned = torch.stack((vy, vx, -vz), dim=-1)
        speed = torch.linalg.vector_norm(v_ned, dim=-1)
        # 원본 백엔드의 트림 (`gym_trim.py`).  뱅크는 교전장 위도의 코리올리 옆힘을
        # 받는 값(-0.08 ~ -0.16 deg), 피치·받음각은 기수의 sin 으로 외트뵈시 보정,
        # 속도 벡터는 트림이 만든 것 (크기 |V| 만 계약에서).  `F16Stick.reset_contract`
        # 가 같은 함수를 불러 비트까지 같다 (`guards` [11]).
        tr = self._gym_trim.reset_values(psi, speed)
        theta_t, alpha0, phi0 = tr["theta"], tr["alpha"], tr["phi"]
        ptrim, ele_rad, n2_0, thr0 = (tr["pitch_trim"], tr["elevator_rad"],
                                      tr["n2"], tr["throttle"])
        npz0, a_trim = tr["npz"], tr["a_trim"]
        v_ned = tr["v_ned"]
        vx, vy, vz = v_ned[..., 1], v_ned[..., 0], -v_ned[..., 2]
        v_kt = speed / KT_TO_MS
        h_ft = h / FT

        # FCS 지연 버퍼 씨앗.  `vc` 가 0 이면 첫 프레임에 플랩이 펴진다.
        _, P_psf, _, a_fps = self.atmos(h_ft)
        mach0 = (speed / FT) / a_fps
        vc0 = vcalibrated_kts(mach0, P_psf)
        vg0 = torch.hypot(v_ned[..., 0], v_ned[..., 1]) / FT

        tef = tef_control_seed(vc0, mach0)

        # 마스크는 (B,) -> (N,).  전체 리셋도 전부 True 인 마스크로 간다 --
        # 경로가 하나뿐이라 둘이 어긋날 수가 없다.
        m0 = (torch.ones(self.N, dtype=torch.bool, device=self.device)
              if mask is None else mask.repeat_interleave(2))
        m1 = m0.unsqueeze(-1)

        def put(buf, val):
            buf.copy_(torch.where(m1 if buf.ndim == 2 else m0, val, buf))

        # --- 강체: 수평 트림 자세와 트림 속도를 넣은 계약으로 -------------------
        # `reset_masked` 는 마스크 밖도 계산하므로 NaN 이 안 들어가게 다 채운다.
        self._s9[:, 0], self._s9[:, 1], self._s9[:, 2] = x, y, h
        self._s9[:, 3], self._s9[:, 4], self._s9[:, 5] = phi0, theta_t, psi
        self._s9[:, 6], self._s9[:, 7], self._s9[:, 8] = vx, vy, vz
        self.rb.reset_masked(m0, self._s9)

        # --- 제어 계층: 전부 마스크 리셋 (그래프 안에서 돈다) -----------------
        self.flcs.reset(mask=m0, alpha_rad=alpha0,
                        n_pilot_z_norm=npz0,
                        mach=mach0, vc_kts=vc0, vg_fps=vg0,
                        ele_pos_norm=ele_rad / ELEVATOR_RANGE_RAD,
                        tef_control=tef)
        self.ap.reset(mask=m0)
        self.tg.reset(psi, v_kt, mask=m0, alt_ft=h_ft)

        # --- 이 계층이 직접 드는 상태 -----------------------------------------
        put(self.pitch_trim, ptrim)
        put(self.n2, n2_0)
        self._engine_trim.logical_or_(m0)
        self.n2norm.copy_((self.n2 - self.turbine.idle_n2) / self.turbine.n2_factor)
        put(self.fuel, torch.full_like(v_kt, MassModel.FUEL0_LBS))
        # 연료유량은 트림 프레임에 목표로 스냅한다 (`_substep(first=True)`).
        # 여기 값은 그 전 한 프레임만 쓰이므로 0 이면 된다 -- JSBSim 도
        # `do_trim` 직후 `fuel-flow-rate-pps` 가 정확히 0 이다 (실측).
        put(self.ff_pps, torch.zeros_like(v_kt))

        # **직전 프레임의 비중력 비력을 트림 평형값으로 심는다 (0 이 아니다).**
        # `n_pilot` 은 `pilot_accel_g(a_body(k-1), ...)` 로 **매 서브스텝 다시
        # 계산되므로**, 여기서 `n_pilot` 만 -1 로 심어 봐야 첫 서브스텝이 곧바로
        # `a_body=0` 으로 덮어써서 **오토파일럿이 판 시작을 0 g 로 읽는다.**
        # 그러면 nz 루프가 1 g 만큼의 오차를 한 프레임 통째로 먹고 (nz_cmd 가
        # 1.5 -> 1.8, 엘리베이터 명령 2 배) 적분기에 그 킥이 남는다.
        #
        # JSBSim 은 `do_trim` 직후 `FGAccelerations` 가 **트림 프레임의**
        # vBodyAccel 을 들고 있다.  그 값을 표에서 그대로 심는다 (`gym_trim.py`).
        # 옛 식 G_STD*(sin a, 0, -cos a) 는 표준중력이라 z 가 0.086 ft/s^2 빗나갔고
        # 트림 뱅크(코리올리 옆힘)를 몰랐다.
        put(self.a_body, a_trim)
        put(self.wdot_i, torch.zeros_like(self.wdot_i))     # 트림 = 각가속 0
        put(self.n_pilot, tr["n_pilot"])

        # 판의 첫 물리 프레임이 쓰는 스틱 = **트림 프레임의 스틱**.  JSBSim 의 첫
        # `run()` 은 트림이 남긴 가속도로 적분하므로 그 힘은 트림 스로틀로 잰
        # 것이다 (`gym_trim.py` 3).  옛 코드는 오토파일럿 바이어스 0.45 를 넣었다
        # (325 kt 트림은 0.31).
        cmd0 = torch.zeros_like(self.ap_cmd)
        cmd0[:, 3] = thr0
        put(self.ap_cmd, cmd0)

        # 트림 자세를 계약에 되쓴다 (엔진이 들고 있는 바로 그 텐서다)
        mm = m0.reshape(self.n, 2)
        S[..., 3] = torch.where(mm, phi0.reshape(self.n, 2), S[..., 3])
        S[..., 4] = torch.where(mm, theta_t.reshape(self.n, 2), S[..., 4])
        for j, v in ((6, vx), (7, vy), (8, vz)):
            S[..., j] = torch.where(mm, v.reshape(self.n, 2), S[..., j])

    # -- 한 결정 스텝 ---------------------------------------------------------

    def step(self, S: torch.Tensor, dpsi_deg: torch.Tensor,
             dv_kt: torch.Tensor, dalt_ft: torch.Tensor) -> torch.Tensor:
        """20 Hz 한 스텝 = 물리 6 서브스텝.

        **`S` 의 내용은 읽지 않는다** -- 이 계층의 상태(각속도, 적분기 이력,
        FCS 적분기, 스풀, 연료)가 9 개 계약값보다 많아서 계약만 보고 기체를 다시
        세울 수 없다.  엔진이 돌려주는 `S` 와 여기 상태는 항상 같다 (엔진이 이
        함수의 반환값을 그대로 쓴다).  밖에서 `S` 를 옮겼으면 `reset()` 을 불러라.
        """
        rb = self.rb
        flat = lambda t: t.reshape(self.N)

        # --- 목표 갱신: 결정당 한 번 (core/aircraft.py 의 Aircraft.step) -----
        _, _, psi = RB.euler_from_quat(rb.quat)
        h_ft = -rb.pos_ned[..., 2] / FT
        v_kt = torch.linalg.vector_norm(rb.uvw, dim=-1) / KT_TO_MS
        self.tg.apply(flat(dpsi_deg), flat(dv_kt), flat(dalt_ft), psi, v_kt, h_ft)

        # 서브스텝을 건너는 값은 **지역 변수로** 들고 다닌다 (머리말 참조).
        carry = (self.n_pilot, self.n2, self.n2norm, self.fuel,
                 self.a_body, self.wdot_i, self.ap_cmd, self.ff_pps)
        # 엔진 스냅은 **두 번째** 서브스텝이다.  스틱이 한 프레임 지연이라
        # 첫 서브스텝은 JSBSim 의 "트림 프레임"(트림 스틱·트림 N2)에 해당하고,
        # `do_trim` 직후 스냅이 일어나는 프레임은 **처음으로 오토파일럿 명령이
        # 먹는** 그 다음 프레임이다 (`_substep` 의 `first` 블록 참조).
        for _i in range(SUBSTEPS):
            carry = self._substep(*carry, first=(_i == 1))
        for buf, val in zip((self.n_pilot, self.n2, self.n2norm, self.fuel,
                             self.a_body, self.wdot_i, self.ap_cmd,
                             self.ff_pps), carry):
            buf.copy_(val)
        return rb.to_contract().reshape(self.n, 2, 9)

    def _substep(self, n_pilot, n2, n2norm, fuel, a_body, wdot_i, ap_cmd,
                 ff_pps, first: bool = False):
        rb = self.rb
        mp, cg_in, mass_slugs = self.mass.props(fuel)
        pos, uvw, quat, pqr = rb.pos_ned, rb.uvw, rb.quat, rb.pqr
        u, v, w = uvw.unbind(-1)
        p, q, r = pqr.unbind(-1)
        phi, theta, psi = RB.euler_from_quat(quat)

        # --- 보조량 (FGAuxiliary) -------------------------------------------
        h_m = -pos[..., 2]
        h_ft = h_m / FT
        vt_ms = torch.linalg.vector_norm(uvw, dim=-1).clamp_min(1e-6)
        vt_fps = vt_ms / FT
        alpha = torch.atan2(w, u)
        beta = torch.atan2(v, torch.sqrt(u * u + w * w).clamp_min(1e-9))
        _, P_psf, rho, a_fps = self.atmos(h_ft)
        mach = vt_fps / a_fps
        qbar = 0.5 * rho * vt_fps * vt_fps
        vc_kts = vcalibrated_kts(mach, P_psf)
        v_ned = torch.einsum("...ji,...j->...i", RB.dcm_l2b(quat), uvw)
        vg_fps = torch.hypot(v_ned[..., 0], v_ned[..., 1]) / FT
        h_dot_ms = -v_ned[..., 2]

        # 관성계 각속도 = pqr + Tl2b*w_earth.  **이번 프레임** 값이다.
        w_i = pqr + torch.einsum("...ij,...j->...i", RB.dcm_l2b(quat),
                                 rb.w_earth_ned.expand_as(pqr))
        n_pilot = pilot_accel_g(a_body, wdot_i, w_i, eye_arm_ft(cg_in))
        npz, npy = n_pilot[..., 2], n_pilot[..., 1]

        # --- 오토파일럿: 목표 -> 스틱 ---------------------------------------
        # **이번 프레임의 힘에는 한 프레임 전 스틱을 쓴다 (`ap_cmd`).**
        # 오토파일럿은 JSBSim 밖에 있고 `Aircraft.hold` 가 `run()` **전에**
        # `backend.state` 를 읽어 명령을 쓴다.  그런데 JSBSim 프레임은
        # `Propagate` 로 시작하므로 (모델 순서 Propagate -> FCS -> ... ->
        # Accelerations), 그 명령이 힘이 되는 시점의 상태는 **적분이 한 번 더
        # 된** 값이다.  즉 "명령은 X(k-1) 에서 만들고 힘은 X(k) 에서 잰다".
        #
        # 실측 (`throttle-cmd-norm` 이 0 -> 1 로 뛴 프레임, 600 kt 케이스):
        #     pre  cmd 1.000  pos 0.000  추력   -67.3  vt 540.910
        #     post cmd 1.000  pos 2.000  추력 18530.9  vt 540.823  <- 아직 감속
        # 명령이 들어간 그 프레임의 속도는 **옛 힘으로** 적분된다.
        #
        # **입력을 미루는 것으로는 안 된다.**  그러면 새 목표(결정 경계에서
        # 바뀐 `v_cmd`)가 여전히 첫 서브스텝부터 먹는다.  출력을 미뤄야 목표
        # 전환까지 한 프레임 뒤로 간다 -- JSBSim 쪽에서 새 목표가 처음 닿는
        # 힘은 결정의 **두 번째** 상태에서 잰 것이다.
        #
        # 안 미루면 GPU 가 AB 를 한 프레임 일찍 켜고, 계단 명령마다 한
        # 프레임치 추력(18,500 lbf x 1/120 s = 0.14 kt)을 더 먹는다.  연속
        # 구간에서는 안 보이고 **ace 가 속도 델타를 바꾸는 순간에만** 튄다.
        #
        # FLCS 는 여기서 미루지 않는다.  그쪽은 JSBSim **안**이라 자기 프레임
        # 값을 받아 `BatchFLCS` 가 스스로 한 프레임 미룬다 (두 번 미루면 안 된다).
        # `nz` 는 수평비행에서 +1 인 쪽 = -n_pilot_z (autopilot.py 머리말 4)
        ap = self.ap.update(h_m=h_m, v_ms=vt_ms, h_dot_ms=h_dot_ms, psi=psi,
                            phi=phi, p=p, r=r, nz=-npz,
                            psi_cmd=self.tg.psi_cmd, v_cmd_kt=self.tg.v_cmd_kt,
                            dt=DT_PHYS, alt_cmd_ft=self.tg.alt_cmd_ft)
        ail_u, ele_u, rud_u, thr_u = ap_cmd.unbind(-1)
        ap_cmd = torch.stack(
            (ap.aileron, ap.elevator, ap.rudder, ap.throttle), dim=-1)

        # --- FLCS: 스틱 -> 조종면 -------------------------------------------
        # 한 프레임 지연은 `BatchFLCS` 가 **스스로** 한다.  여기서 더 미루면
        # 세 프레임이 되고, 증상은 고하중에서만 나온다.
        ail_c, ele_c, rud_c, thr_c = BatchFLCS.from_stick(
            ail_u, ele_u, rud_u, thr_u)
        fl = self.flcs.step(ail_c, ele_c, rud_c, thr_c,
                            alpha_rad=alpha, p_aero=p, q_aero=q, r_aero=r,
                            n_pilot_z_norm=npz, n_pilot_y_norm=npy,
                            mach=mach, vc_kts=vc_kts, vg_fps=vg_fps,
                            theta_rad=theta, phi_rad=phi,
                            pitch_trim_cmd=self.pitch_trim)

        # --- 추진 -------------------------------------------------------------
        # **`thr_c` 를 넣는다 (`fl.throttle_pos_norm` 이 아니다).**  FLCS 출력은
        # 이미 `fcs/throttle-pos-norm` (= 2 x cmd, 0..2) 이고 `F100Turbine` 은
        # `fcs/throttle-cmd-norm` (0..1) 을 받아 **자기가 2 를 곱한다**.  그것을
        # 넣으면 스로틀이 두 번 곱해진다.
        #
        # 이 버그는 양 끝에서 안 보인다: 스로틀 1.0 이면 둘 다 AB 만땅이고
        # 0 이면 둘 다 아이들이다.  **가운데에서만 틀리고**, 오토파일럿이 속도
        # 적분기로 절반쯤 가려 준다 (400 kt 순항에서 명령 0.19 대 JSBSim 0.38).
        # 남는 것은 "기체가 필요보다 쉽게 가속한다" 이고, 그게 교전 에너지로
        # 간다.
        pos_cmd, aug_cmd = F100Turbine.split_throttle(thr_c)
        thrust, n2, n2norm = self.turbine.step(
            n2, n2norm, thr_c, mach, h_ft, DT_PHYS, rho=rho)
        if first:
            # **판의 첫 "진짜" 물리 프레임은 스풀을 건너뛴다.**  JSBSim 은
            # `do_trim` 직후 한 프레임 동안 tpTrim 단계라 N2 를 목표로 **즉시
            # 스냅**한다 (실측: 트림 83.118 -> 명령 0.45 면 한 프레임에 정확히
            # 95.300, 명령 0.30 이면 81.200 으로 **내려가기도** 한다 -- 빠른
            # 스풀이 아니라 스냅이다).  그 다음 프레임부터는 보통 스풀이다.
            #
            # **`first` 는 서브스텝 0 이 아니라 1 이다.**  스틱이 한 프레임
            # 지연이라 서브스텝 0 은 JSBSim 의 "트림 프레임"(트림 스틱·트림
            # N2)에 해당하고, 스냅이 일어나는 프레임은 **처음으로 오토파일럿
            # 명령이 먹는** 서브스텝 1 이다.  서브스텝 0 에서 스냅하면 아직
            # 리셋 씨앗 스로틀(0.45)을 보고 있어서, ace 가 첫 결정에 스로틀 0
            # 을 주는 판에서도 N2 를 95.3 으로 **올려** 버린다 (JSBSim 실측은
            # 그 경우 53.0 = 아이들).  실제로 밟았다 -- 카나리아 0.62.
            #
            # 빼먹으면 판 시작 추력이 한참 모자란다: 목표 오차가 0 이면 명령이
            # 0.45 라 목표 N2 가 95.3 인데 스풀로는 결정 한 번에 0.9 밖에 못
            # 올라간다.  관측 `opp_accel` 이 눈금의 1/5 튀던 원인.
            snap = self._engine_trim
            n2 = torch.where(snap, self.turbine.idle_n2
                             + pos_cmd * self.turbine.n2_factor, n2)
            n2norm = torch.where(snap, pos_cmd, n2norm)
            thrust = torch.where(
                snap, self.turbine.thrust(pos_cmd, aug_cmd, mach, h_ft), thrust)
            # 연료유량도 같이 스냅한다.  트림된 엔진이라 과도구간이 없다 --
            # 아래 `fuel_flow_seek` 는 목표와 같은 값을 받으므로 그대로 통과한다.
            ff_pps = torch.where(
                snap, fuel_flow_pps(thrust, aug_cmd, n2norm), ff_pps)
            # 제자리로 내린다.  재대입하면 그래프가 옛 버퍼를 계속 읽는다.
            self._engine_trim.zero_()

        # --- 공력 -------------------------------------------------------------
        st = AeroState(alpha=alpha, beta=beta, mach=mach, qbar=qbar, vt=vt_fps,
                       p=p, q=q, r=r,
                       elevator=fl.elevator_pos_rad,
                       aileron=fl.aileron_pos_rad,
                       rudder=fl.rudder_pos_rad,
                       lef=fl.lef_pos_rad,
                       speedbrake=fl.speedbrake_pos_rad,
                       flaperon_mix=fl.flaperon_mix_rad,
                       gear=fl.gear_pos_norm)      # 이 환경은 기어를 안 올린다
        out = self.aero(st)
        l_cg, m_cg, n_cg = self._moments_about_cg(out, cg_in)

        # --- 합력 -> 적분 -----------------------------------------------------
        # 추력은 순수 body x (실측: fby_prop = fbz_prop = 0).  피치 모멘트 팔은
        # 정확히 `cg_z/12` ft 다 -- 추력선이 구조축 z=0 을 지난다 (잔차 6e-8).
        fbx = out["fbx"] + thrust
        f_lbs = torch.stack((fbx, out["fby"], out["fbz"]), dim=-1)
        m_lbsft = torch.stack(
            (l_cg, m_cg + (cg_in[..., 2] / 12.0) * thrust, n_cg), dim=-1)
        wrench = RB.Wrench(force=f_lbs * LBF, moment=m_lbsft * LBFFT)

        # 다음 프레임의 n_pilot 이 쓸 값.  각가속도는 **관성계** 여야 한다 --
        # `rbdyn` 이 적분에 쓰는 pqr_dot 은 프레임 회전 보정이 들어가 있다.
        wdot_i = RB._solve_inertia(mp, RB._moment_minus_gyro(mp, w_i,
                                                             wrench.moment))
        a_body = f_lbs / mass_slugs.unsqueeze(-1)          # [ft/s^2], 중력 제외
        rb.step(wrench, mp)
        # 연료유량은 목표로 곧장 안 간다 (`fuel_flow_seek`).  트림 프레임의
        # 스냅은 위 `if first:` 블록에서 이미 했다.
        ff_pps = fuel_flow_seek(ff_pps, fuel_flow_pps(thrust, aug_cmd, n2norm))
        fuel = self.mass.advance(fuel, ff_pps)
        return n_pilot, n2, n2norm, fuel, a_body, wdot_i, ap_cmd, ff_pps

    def _moments_about_cg(self, out: dict, cg_in: torch.Tensor):
        """`F16Aero.moments_about_cg` 와 같은 식.  저쪽은 `np.asarray(cg_in)` 이라
        무게중심이 **텐서로 움직이는** 우리 경우에 못 쓴다 (연료가 계속 들어온다).

            vMoments = vDXYZcg x vForces + vMomentsMRC
        """
        rp = self._rp
        dx = (cg_in[..., 0] - rp[0]) / 12.0
        dy = (rp[1] - cg_in[..., 1]) / 12.0
        dz = (cg_in[..., 2] - rp[2]) / 12.0
        fx, fy, fz = out["fbx"], out["fby"], out["fbz"]
        return (out["l"] + dy * fz - dz * fy,
                out["m"] + dz * fx - dx * fz,
                out["n"] + dx * fy - dy * fx)

    # -- 편의 -----------------------------------------------------------------

    def watched_tensors(self) -> dict[str, torch.Tensor]:
        """주소가 안 바뀌어야 하는 상태 전부.  `combat_verify` [8] 이 쓴다."""
        out = {f"rb.{k}": getattr(self.rb, k) for k in self._RB_STATE}
        # Adams-Bashforth 이력.  비공개 이름이지만 **스텝을 건너 사는 상태**라
        # 주소가 고정이어야 한다 (지금은 `copy_` 로 미는 링버퍼다).
        for key, lst in getattr(self.rb, "_hist", {}).items():
            for i, t in enumerate(lst):
                out[f"rb._hist.{key}[{i}]"] = t
        out.update({f"flcs.{k}": getattr(self.flcs, k)
                    for k in BatchFLCS.N_STATE_KEYS})
        out.update({f"ap.{k}": getattr(self.ap, k) for k in self._AP_STATE})
        out.update({f"tg.{k}": getattr(self.tg, k) for k in self._TG_STATE})
        out.update({f"plant.{k}": getattr(self, k) for k in
                    ("n2", "n2norm", "fuel", "ff_pps", "pitch_trim", "a_body",
                     "wdot_i", "n_pilot", "_engine_trim", "ap_cmd")})
        return out

    def memory_mb(self) -> float:
        seen, tot = set(), 0
        for t in self.watched_tensors().values():
            if t.data_ptr() not in seen:
                seen.add(t.data_ptr())
                tot += t.numel() * t.element_size()
        return (tot + self._s9.numel() * self._s9.element_size()) / 1e6
