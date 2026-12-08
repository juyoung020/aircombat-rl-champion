"""JSBSim F-16 비행모델의 오토파일럿 아래 층 -- 조종간 입력만으로 도는 플랜트.

`combat_plant.FullDynamics` 에서 오토파일럿과 무관한 조각(단위·대기 상수, 질량
모델, 연료유량, 트림표, FGAuxiliary 보조량, 조종석 하중배수)을 **그대로** 옮겨
왔다 (2026-09-23, 식은 한 글자도 안 바꿨다 -- `combat_plant` 는 이 이름들을 다시
내보낸다).  그 위에 새로 둔 것:

    TankMass   f16.xml 탱크 네 개를 점질량으로 적분하는 질량·관성·무게중심.
               JSBSim `FGMassBalance`/`FGPropulsion::ConsumeFuel`/`DoRefuel` 과
               같은 규칙이라 표가 필요 없다.
    TrimGrid   JSBSim `do_trim(1)` 을 (고도 x 속도 x 연료) 격자로 잰 표.
    F16Stick   조종간 네 개(aileron, elevator, rudder, throttle)를 물리 프레임
               (1/120 s) 단위로 받는 배치 플랜트.  `FullDynamics._substep` 과 같은
               식, 같은 순서에서 오토파일럿과 목표만 뺐다.  `guards.py` 가
               FullDynamics 가 실제로 쓴 스틱을 이것에 먹여 **비트 동일**을 본다.
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np
import torch

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))  # [export:drop-line]
_HERE = os.path.dirname(os.path.abspath(__file__))
# [export:drop-begin]
for _p in (_ROOT, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
# [export:drop-end]

from student.gpu import rbdyn as RB                                  # noqa: E402
from student.gpu.aero import AeroState, F16Aero                      # noqa: E402
from student.gpu.flcs import (BatchFLCS, ELEVATOR_RANGE_RAD,         # noqa: E402
                              MACH_HI, TEF_HI_MACH_RAD, TEF_NORM_GAIN,
                              TEF_VC_KT)
from student.gpu.propulsion import F100Turbine, StdAtmosphere        # noqa: E402

FT = 0.3048
KT_TO_MS = 0.514444
FPS_PER_KT = 1.6878098571
LBF = RB.LBF
LBFFT = RB.LBFFT
SLUG = RB.SLUG
SLUGFT2 = RB.SLUGFT2

PHYSICS_HZ = 120.0
DT_PHYS = 1.0 / PHYSICS_HZ

# --- 표준대기 해면값 (propulsion.py 와 같은 상수에서 유도) --------------------
P_SL_PSF = 2116.228
R_ENG = 1716.55716
RHO_SL = P_SL_PSF / (R_ENG * 518.67)
A_SL_FPS = math.sqrt(1.4 * P_SL_PSF / RHO_SL)         # 1116.4486 ft/s
#: 하중배수를 나눌 때 쓰는 **해면 표준중력** [ft/s^2].  국소 중력을 쓰면
#: 20,000 ft 에서 잔차가 두 자릿수 나빠진다.
G_STD_FPS2 = 32.174049

#: 조종석 눈점, 구조축 [in].  `reference/random.npz` 로 확인 (CG 앞 12.03 ft,
#: 위 2.76 ft).
EYEPOINT_IN = (-336.2, 0.0, 29.5)


# [export:drop-begin] -- 급유 램프 표 (학습 환경 전용, 공개판은 TankMass)
# =============================================================================
# 질량 램프
# =============================================================================

class MassModel:
    """`propulsion/refuel = 1` 이 만드는 연료 램프까지 포함한 질량·관성·무게중심.

    측정값은 `gpu/e2e_validate.py` 의 같은 이름 클래스에서 옮겼다 (복사, 런타임
    의존 아님 -- 위 머리말 참조).

        보급률 100.0 lb/s (정확),  순증 = 100 - 연료소모(pps)
        용량 12,953.6 lb 에서 포화,  중량 = 빈중량 + 연료 (기울기 정확히 1)
    """

    REFUEL_PPS = 100.0
    FUEL_CAP_LBS = 12953.611538065037
    FUEL0_LBS = 3000.0
    EMPTY_LBS = 17630.0

    # 연료 [lb] -> (ixx, iyy, izz, ixz, cg_x, cg_y, cg_z).  실측 격자, 선형보간.
    # `ixz` 는 `inertia/ixz-slugs_ft2` **부호 그대로**다 (뒤집으면 각가속도
    # 잔차가 1,700 배 튄다 -- 강체 담당 실측).
    #
    # 2026-09-23 재측정.  전에는 7 점 x 소수 둘째 자리였는데 그것으로 두 가지가
    # 틀렸다:
    #   * 소수 둘째 자리 반올림.  판 시작(연료 3,000 lb)에서 cg_z 가 0.0045 in
    #     상수로 어긋났고, 그게 추력 피치모멘트 팔 `(cg_z/12)*thrust` 에 그대로
    #     들어간다 (9,500 lbf x 3.7e-4 ft = 3.5 lbf*ft).
    #   * 격자가 성겼다.  연료 11,000 lb 근처에서 탱크가 갈아타며 **값이 불연속**
    #     으로 뛰는데 7 점으로는 그 계단을 가로질러 직선을 긋는다 -- cg_z 가
    #     연료 10,943 lb 에서 0.027 in (상대 2.0e-2) 틀렸다.
    #
    # 지금 격자는 **탐욕적으로 꽂은 41 점**이다 (계단마다 0.8 lb 짜리 쌍을 두어
    # 불연속을 표로 표현한다).  19,200 프레임 스캔에 대한 최대 상대오차:
    #
    #     ixx 6.2e-7   iyy 2.6e-6   izz 2.0e-6   ixz 2.8e-5   cg_x 9.3e-6
    #     cg_z 5.8e-5          (옛 표: ixz 7.0e-3, cg_z 2.0e-2)
    #
    # 탱크 만땅(12,900 lb 초과) 고원은 JSBSim 이 상한에서 두 값 사이를 떨기
    # 때문에 표로 담을 수 없다 (cg_z 폭 0.018 in).  평균 한 점으로 둔다.
    #
    # **연료만의 함수인가**: 비행조건·스로틀을 바꿔 다시 스캔해 대조했다
    # (450 kt/20k/thr 0.5 대 350 kt/10k/thr 1.0, 겹치는 17,999 프레임).
    # 최대 상대차 cg_z 8.0e-5, ixz 3.9e-5 -- 아래 표의 잔차와 같은 크기다.
    _F = (
        2999.9904, 3423.0965, 3856.9778, 4299.0223, 4750.0586, 5210.0613,
        5679.8666, 6159.5113, 6649.0299, 7148.4552, 7657.8211, 8177.9796,
        8708.9089, 9250.3873, 9803.5770, 10367.6996, 10943.2187, 11023.4332,
        11024.2431, 11163.4303, 11164.2389, 11243.4394, 11244.2471, 11270.0915,
        11270.8990, 11396.7625, 11397.5686, 11469.2736, 11470.0789, 11493.4266,
        11494.2316, 11630.9247, 11631.7278, 11739.2561, 11740.0578, 11901.7630,
        12125.0852, 12388.4319, 12635.9229, 12899.6198, 12953.6115,
    )
    _TAB = (
        (12288.752253, 57107.522772, 67072.312714, -1059.858907, -191.891711, 0.000000, -3.574406),   # 3000
        (12683.911118, 57144.233443, 67485.554720, -1057.629990, -191.540175, 0.000000, -3.603061),   # 3423
        (13089.121816, 57180.735587, 67908.179588, -1055.432705, -191.194067, 0.000000, -3.631269),   # 3857
        (13501.948911, 57216.820011, 68337.658589, -1053.283512, -190.855533, 0.000000, -3.658860),   # 4299
        (13923.166442, 57252.557576, 68774.800144, -1051.178121, -190.523897, 0.000000, -3.685889),   # 4750
        (14352.750599, 57287.947686, 69219.580952, -1049.116537, -190.199159, 0.000000, -3.712355),   # 5210
        (14791.482171, 57323.054577, 69672.809334, -1047.095019, -189.880731, 0.000000, -3.738307),   # 5680
        (15239.395689, 57357.879351, 70134.519324, -1045.113543, -189.568608, 0.000000, -3.763746),   # 6160
        (15696.523192, 57392.423953, 70604.743407, -1043.172010, -189.262776, 0.000000, -3.788671),   # 6649
        (16162.895424, 57426.691183, 71083.513680, -1041.270252, -188.963208, 0.000000, -3.813086),   # 7148
        (16638.544025, 57460.684772, 71570.864012, -1039.408025, -188.669865, 0.000000, -3.836994),   # 7658
        (17124.264533, 57494.461631, 72067.609567, -1037.582210, -188.382257, 0.000000, -3.860434),   # 8178
        (17620.036900, 57528.019340, 72573.728828, -1035.792964, -188.100408, 0.000000, -3.883405),   # 8709
        (18125.654313, 57561.344635, 73089.011392, -1034.040974, -187.824427, 0.000000, -3.905898),   # 9250
        (18642.202494, 57594.508600, 73614.563264, -1032.322515, -187.553727, 0.000000, -3.927960),   # 9804
        (19168.954898, 57627.464257, 74149.644908, -1030.640028, -187.288693, 0.000000, -3.949561),   # 10368
        (19706.344779, 57660.240156, 74694.697853, -1028.992014, -187.029089, 0.000000, -3.970719),   # 10943
        (19781.595504, 57665.094419, 74770.601607, -1026.561609, -186.993734, 0.000000, -4.001811),   # 11023
        (19782.353999, 57665.142081, 74771.367888, -1026.568127, -186.993378, 0.000000, -4.001839),   # 11024
        (19912.900893, 57673.501034, 74903.038667, -1022.396509, -186.932501, 0.000000, -4.055286),   # 11163
        (19913.658009, 57673.548206, 74903.803430, -1022.403183, -186.932149, 0.000000, -4.055313),   # 11164
        (19987.926700, 57678.268802, 74978.706342, -1020.034561, -186.897773, 0.000000, -4.085611),   # 11243
        (19988.682995, 57678.315696, 74979.470206, -1020.041323, -186.897423, 0.000000, -4.085637),   # 11244
        (20012.916382, 57679.851219, 75003.908981, -1019.250195, -186.886247, 0.000000, -4.095682),   # 11270
        (20013.672399, 57679.898021, 75004.672540, -1019.256985, -186.885898, 0.000000, -4.095707),   # 11271
        (20131.668792, 57687.332045, 75123.668463, -1015.543955, -186.831757, 0.000000, -4.143266),   # 11397
        (20132.423376, 57687.378406, 75124.430464, -1015.550882, -186.831412, 0.000000, -4.143290),   # 11398
        (20199.634441, 57691.585006, 75192.206681, -1013.437122, -186.800779, 0.000000, -4.170316),   # 11469
        (20200.388150, 57691.631114, 75192.967735, -1013.444126, -186.800436, 0.000000, -4.170339),   # 11470
        (20222.271367, 57692.996998, 75215.033630, -1012.737214, -186.790494, 0.000000, -4.179302),   # 11493
        (20223.024777, 57693.043022, 75215.794361, -1012.744243, -186.790152, 0.000000, -4.179324),   # 11494
        (20351.119411, 57700.990508, 75344.957732, -1008.776814, -186.732270, 0.000000, -4.230149),   # 11631
        (20351.871044, 57701.036052, 75345.716550, -1008.783986, -186.731932, 0.000000, -4.230170),   # 11632
        (20452.612977, 57707.235687, 75447.292000, -1005.682620, -186.686781, 0.000000, -4.269875),   # 11739
        (20453.363121, 57707.280854, 75448.049221, -1005.689902, -186.686445, 0.000000, -4.269895),   # 11740
        (20604.825494, 57716.518076, 75600.754106, -1001.083878, -186.619168, 0.000000, -4.328919),   # 11902
        (20813.927986, 57729.108827, 75811.551511, -994.845554, -186.527459, 0.000000, -4.409013),   # 12125
        (21060.392029, 57743.715057, 76059.982087, -987.609155, -186.421070, 0.000000, -4.501921),   # 12388
        (21291.923976, 57757.210426, 76293.330797, -980.922670, -186.322771, 0.000000, -4.587769),   # 12636
        (21538.512230, 57771.348189, 76541.822895, -973.927163, -186.219790, 0.000000, -4.677584),   # 12900
        (21588.439425, 57774.161849, 76592.110826, -972.538778, -186.199150, 0.000000, -4.695522),   # 12954
    )

    def __init__(self, n: int, device, dtype, enabled: bool = True) -> None:
        self.enabled = bool(enabled)
        self.device, self.dtype = device, dtype
        self.fuel = torch.full((n,), self.FUEL0_LBS, device=device, dtype=dtype)
        self._f = torch.tensor(self._F, device=device, dtype=dtype)
        self._t = torch.tensor(self._TAB, device=device, dtype=dtype)

    def advance(self, fuel: torch.Tensor, flow_pps: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return fuel
        return (fuel + DT_PHYS * (self.REFUEL_PPS - flow_pps)).clamp(
            0.0, self.FUEL_CAP_LBS)

    def props(self, fuel: torch.Tensor):
        """(MassProps[SI], cg_in [(N,3) in], mass_slugs [(N,)]).

        경계는 **파이썬 상수**(`_F`)로 자른다 -- `float(self._f[0])` 로 꺼내면
        그것이 동기화라 CUDA 그래프 캡처가 깨진다.
        """
        f = fuel.clamp(self._F[0], self._F[-1])
        idx = torch.bucketize(f, self._f).clamp(1, len(self._F) - 1)
        f0, f1 = self._f[idx - 1], self._f[idx]
        w = ((f - f0) / (f1 - f0)).clamp(0.0, 1.0).unsqueeze(-1)
        row = self._t[idx - 1] * (1.0 - w) + self._t[idx] * w
        ixx, iyy, izz, ixz, cgx, cgy, cgz = row.unbind(-1)
        mass_slugs = (self.EMPTY_LBS + fuel) / G_STD_FPS2
        mp = RB.MassProps(mass=mass_slugs * SLUG, ixx=ixx * SLUGFT2,
                          iyy=iyy * SLUGFT2, izz=izz * SLUGFT2,
                          ixz=ixz * SLUGFT2)
        return mp, torch.stack((cgx, cgy, cgz), -1), mass_slugs

# [export:drop-end]

def fuel_flow_pps(thrust_lbf: torch.Tensor, aug_cmd: torch.Tensor,
                  n2norm: torch.Tensor) -> torch.Tensor:
    """`FGTurbine` 연료소모.  질량 램프 100 lb/s 에 대한 **보정항**이다.

        sfc = 2.0500                                  (AB -- 비례가 아니라 계단)
            = 0.6660 * (1 + 1.1907 * (1 - N2norm)^2)  (밀리터리)
        pph = max(thrust * sfc, 756.0)                (756 pph = 0.21 pps 아이들)

    종단 검증 담당이 21 점 **정상상태** 스윕에 소수 4 자리까지 맞춘 식이다.
    전에 쓰던 `0.8 + 0.9*aug` 근사는 밀리터리 20 % 과다 · AB 17 % 과소였고
    AB 를 계단이 아니라 비례로 봤다.  누적 -77 lb (t=60 s) 인데, **가장 틀리는
    구간이 첫 WEZ 진입 중앙값 37 s 와 겹쳐서** 교전 초반 기하를 건드렸다.

    `reference/random.npz` 로는 이 식을 확인할 수 없다 -- 그 데이터는 스로틀을
    마구 흔든 것이라 추력·N2·연료유량의 위상이 서로 어긋난다 (정상상태로 걸러도
    상대오차 중앙값 14 % 가 남는다).  정상상태 스윕이 필요하고 그것이 위 출처다.

    **이것은 목표값이다.**  JSBSim 은 여기에 곧장 가지 않고 `fuel_flow_seek` 의
    변화율 제한을 거친다 -- 정상상태 스윕으로 맞춘 식이라 그 사실이 안 보였다.
    """
    sfc = torch.where(aug_cmd > 0.0,
                      torch.full_like(n2norm, 2.0500),
                      0.6660 * (1.0 + 1.1907 * (1.0 - n2norm) ** 2))
    return (thrust_lbf.clamp_min(0.0) * sfc).clamp_min(756.0) / 3600.0


#: 연료유량의 변화율 제한 [pph/s].  `FGTurbine` 의 `Seek`.
FF_RATE_UP_PPH_S = 5000.0
FF_RATE_DOWN_PPH_S = 10000.0


def fuel_flow_seek(ff_pps: torch.Tensor, target_pps: torch.Tensor,
                   dt: float = DT_PHYS) -> torch.Tensor:
    """연료유량은 목표로 **한 번에 못 간다** -- JSBSim `FGTurbine::Seek`.

    추력은 스로틀을 따라 한 프레임에 뛰는데(아이들 -706 -> AB 18,761 lbf, 실측)
    연료유량은 5,000 pph/s 로 기어 올라간다.  그래서 스풀 중에는 `thrust * sfc`
    가 실제 소모보다 한참 크다: 스로틀 1.0, N2 75 에서 JSBSim 0.26 pps 대
    목표식 10.6 pps (**40 배**).

    실측 기울기 (아이들<->AB 계단, 세 비행조건에서 같다):

        상승  +5,000.0 pph/s      하강  -10,000.0 pph/s

    안 넣으면 GPU 가 **덜 먹는 게 아니라 더 먹는다** -- 연료가 곧 중량이고
    (`propulsion/refuel=1` 이 100 lb/s 로 채운다) 기체가 가벼워져 더 잘 돈다.
    200 초 누적 실측 (같은 스로틀 열을 두 엔진에 먹여 연료유량을 적분):

        스로틀 열             JSBSim    목표식만    차
        무작위 1 Hz            451.5 lb   726.7 lb  +275.2 lb (+1.33 % 중량)
        사인 8 s (AB 경계 왕복) 448.7      767.4     +318.7    (+1.54 %)
        사인 30 s             1055.7     1261.4     +205.7    (+1.00 %)
        고정 0.55 (정상상태)    1601.9     1608.2      +6.3    (+0.03 %)

    마지막 줄이 요점이다 -- **정상상태에서는 목표식이 맞다.**  틀린 것은 과도구간
    뿐이고, 그래서 정상상태 스윕으로만 검증하면 안 보인다.
    """
    up = FF_RATE_UP_PPH_S * dt / 3600.0
    dn = FF_RATE_DOWN_PPH_S * dt / 3600.0
    return torch.clamp(target_pps, ff_pps - dn, ff_pps + up)


# [export:drop-begin] -- 20,000 ft 트림표 (학습 환경 전용, 공개판은 TrimGrid)
# =============================================================================
# 20,000 ft 트림 스윕
# =============================================================================
#: vt [ft/s] -> (alpha=theta [rad], pitch_trim_cmd, elevator_pos [rad],
#:               tef_control, N2 [%]).  20,000 ft, 수평 트림, **10 kt 격자**.
#:
#: `aircombat_gym.core.aircraft.Aircraft(h0_ft=20000).reset(v_kt=...)` 를 250 부터
#: 700 kt 까지 10 kt 씩 직접 돌려 `attitude/theta-rad`,
#: `fcs/pitch-trim-cmd-norm`, `fcs/elevator-pos-deg`, `fcs/tef-control`,
#: `propulsion/engine[0]/n2` 를 읽은 값이다 (`trim_ok` 전부 True, `h-dot-fps`
#: 전부 0).  `aero/alpha-deg` 는 `theta` 와 전 구간 소수 6 자리까지 같다 --
#: `do_trim(1)` 이 `ic/gamma-deg = 0` 에서 잡히기 때문이다.
#:
#: **50 kt 격자를 쓰면 안 된다.**  전에 여기 10 점(50 kt 간격)이 있었는데,
#: alpha(V) 가 대략 1/V^2 라 볼록이고 선형보간은 그 현(chord) 을 타므로 칸
#: 가운데에서 늘 위로 빗나간다.  325 kt 에서 보간 4.085 deg / JSBSim 실측
#: 3.987 deg 로 **0.098 deg** 어긋났다.  받음각과 엘리베이터가 서로 안 맞는
#: 짝이 되어 t=0 에 기수들림 모멘트가 남고, 리셋 직후 강하율이 부풀었다.
#: 10 kt 격자면 같은 오차가 (10/50)^2 배 = 0.004 deg 다.
#:
#: **tef 열은 런타임에 안 쓴다 -- 검증용이다.**  이것은 보간할 값이 아니라
#: 스위치(`flcs.py:421`)라 `reset` 이 `vc`/`mach` 로 직접 계산한다.  여기 남겨
#: 둔 것은 그 스위치가 JSBSim 과 같은 자리에서 꺾이는지 보이기 위해서다
#: (1.0 -> 0 은 330/340 kt 사이 = vc 245.5/253.2, 문턱 250 kt.
#:  0 -> -0.1 은 550/560 kt 사이 = mach 0.9).
#:
#: N2 는 `trim.npz` 의 n2 열로는 못 만든다 -- 거기 트림은 스로틀 1.0 에서 돌려
#: 전부 100 이다.  N2 를 100 으로 고정하면 **느린 좌석(325 kt)이 판 시작에
#: 과한 추력을 받는다** (실제 83.5).
_TRIM_VT = (
    421.9525, 438.8306, 455.7087, 472.5868, 489.4649, 506.3430,
    523.2211, 540.0992, 556.9773, 573.8554, 590.7334, 607.6115,
    624.4896, 641.3677, 658.2458, 675.1239, 692.0020, 708.8801,
    725.7582, 742.6363, 759.5144, 776.3925, 793.2706, 810.1487,
    827.0268, 843.9049, 860.7830, 877.6611, 894.5392, 911.4173,
    928.2954, 945.1735, 962.0516, 978.9297, 995.8078, 1012.6859,
    1029.5640, 1046.4421, 1063.3202, 1080.1983, 1097.0764, 1113.9545,
    1130.8326, 1147.7107, 1164.5888, 1181.4669,
)
_TRIM_ROWS = (
    (0.135548, -0.233743, -0.033452, 0.9998, 80.547),    # 250 kt
    (0.123380, -0.208833, -0.030851, 0.9998, 80.672),    # 260 kt
    (0.112490, -0.187882, -0.028613, 0.9998, 80.792),    # 270 kt
    (0.102707, -0.170066, -0.026677, 0.9998, 80.908),    # 280 kt
    (0.093886, -0.154767, -0.024991, 0.9998, 81.018),    # 290 kt
    (0.086412, -0.142305, -0.023590, 0.9998, 81.191),    # 300 kt
    (0.079196, -0.131948, -0.022875, 0.9998, 81.972),    # 310 kt
    (0.072639, -0.122871, -0.022259, 0.9998, 82.739),    # 320 kt
    (0.066663, -0.114865, -0.021727, 0.9998, 83.494),    # 330 kt
    (0.061201, -0.107762, -0.021264, 0.0000, 84.237),    # 340 kt
    (0.056196, -0.101428, -0.020861, 0.0000, 84.968),    # 350 kt
    (0.051599, -0.095752, -0.020507, 0.0000, 85.688),    # 360 kt
    (0.047371, -0.090460, -0.020099, 0.0000, 86.401),    # 370 kt
    (0.043499, -0.084652, -0.019182, 0.0000, 87.119),    # 380 kt
    (0.039915, -0.079485, -0.018403, 0.0000, 87.819),    # 390 kt
    (0.036592, -0.074881, -0.017746, 0.0000, 88.500),    # 400 kt
    (0.033505, -0.070771, -0.017198, 0.0000, 89.164),    # 410 kt
    (0.030632, -0.067096, -0.016745, 0.0000, 89.812),    # 420 kt
    (0.027953, -0.063809, -0.016379, 0.0000, 90.445),    # 430 kt
    (0.025451, -0.060864, -0.016089, 0.0000, 91.063),    # 440 kt
    (0.023111, -0.058227, -0.015867, 0.0000, 91.668),    # 450 kt
    (0.020918, -0.055864, -0.015707, 0.0000, 92.259),    # 460 kt
    (0.018862, -0.053748, -0.015603, 0.0000, 92.838),    # 470 kt
    (0.016929, -0.051854, -0.015548, 0.0000, 93.404),    # 480 kt
    (0.015112, -0.050160, -0.015539, 0.0000, 93.959),    # 490 kt
    (0.013313, -0.051568, -0.017230, 0.0000, 94.384),    # 500 kt
    (0.011620, -0.052733, -0.018738, 0.0000, 95.090),    # 510 kt
    (0.010042, -0.053246, -0.019828, 0.0000, 95.813),    # 520 kt
    (0.008569, -0.053178, -0.020541, 0.0000, 96.554),    # 530 kt
    (0.007193, -0.052594, -0.020917, 0.0000, 97.312),    # 540 kt
    (0.005907, -0.051550, -0.020987, 0.0000, 98.086),    # 550 kt
    (0.004714, -0.050481, -0.020992, -0.1000, 98.884),    # 560 kt
    (0.003579, -0.048945, -0.020704, -0.1000, 99.696),    # 570 kt
    (0.002520, -0.046871, -0.020069, -0.1000, 100.000),    # 580 kt
    (0.001533, -0.044322, -0.019125, -0.1000, 100.000),    # 590 kt
    (0.000612, -0.041351, -0.017905, -0.1000, 100.000),    # 600 kt
    (-0.000233, -0.038158, -0.016498, -0.1000, 100.000),    # 610 kt
    (-0.000996, -0.035181, -0.015132, -0.1000, 100.000),    # 620 kt
    (-0.001725, -0.032449, -0.013895, -0.1000, 100.000),    # 630 kt
    (-0.002422, -0.029913, -0.012759, -0.1000, 100.000),    # 640 kt
    (-0.003088, -0.027562, -0.011718, -0.1000, 100.000),    # 650 kt
    (-0.003726, -0.025382, -0.010765, -0.1000, 100.000),    # 660 kt
    (-0.004337, -0.023371, -0.009897, -0.1000, 100.000),    # 670 kt
    (-0.004924, -0.021510, -0.009105, -0.1000, 100.000),    # 680 kt
    (-0.005486, -0.019762, -0.008369, -0.1000, 100.000),    # 690 kt
    (-0.006026, -0.018122, -0.007685, -0.1000, 100.000),    # 700 kt
)
# [export:drop-end]


# =============================================================================
# 보조량 -- JSBSim FGAuxiliary
# =============================================================================

def pitot_total_pressure(mach: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """`FGAuxiliary::PitotTotalPressure`.  M<1 등엔트로픽, M>=1 라일리."""
    ms = mach.clamp_min(1e-6)
    sub = p * (1.0 + 0.2 * mach * mach) ** 3.5
    sup = (p * 166.92158009316827 * ms ** 7
           / (7.0 * ms * ms - 1.0).clamp_min(1e-9) ** 2.5)
    return torch.where(mach < 1.0, sub, sup)


def mach_from_impact_pressure(qc: torch.Tensor, p_sl: float,
                              iters: int = 12) -> torch.Tensor:
    """`FGAuxiliary::MachFromImpactPressure`.  초음속 가지는 고정점 반복.

    JSBSim 도 같은 반복을 돌린다.  수렴 판정 대신 회수를 고정했다 -- 판정은
    GPU->CPU 동기화라 CUDA 그래프가 깨진다.  12 회면 1e-12 로 수렴한다.
    """
    A = (qc / p_sl + 1.0).clamp_min(1e-9)
    sub = (5.0 * (A ** (2.0 / 7.0) - 1.0)).clamp_min(0.0).sqrt()
    m = torch.full_like(A, 2.0)
    for _ in range(iters):
        m = 0.881285 * (A * (1.0 - 1.0 / (7.0 * m * m)).clamp_min(1e-9) ** 2.5).sqrt()
    return torch.where(A < 1.89293, sub, m)


def vcalibrated_kts(mach: torch.Tensor, p_psf: torch.Tensor) -> torch.Tensor:
    """교정대기속도 [kt].  **충격압은 국소 정압, 역산은 해면 정압**이다."""
    pt = pitot_total_pressure(mach, p_psf)
    return mach_from_impact_pressure(pt - p_psf, P_SL_PSF) * (A_SL_FPS / FPS_PER_KT)


def tef_control_seed(vc_kts: torch.Tensor, mach: torch.Tensor) -> torch.Tensor:
    """리셋 시점의 `fcs/tef-control`.  `flcs.py:421` 의 3 분기를 그대로 푼다.

    **표에서 보간하면 안 된다 -- 스위치다.**  `_TRIM_ROWS` 의 tef 열은 이 세
    값(0.9998 / 0 / -0.1)만 갖는데, 속도로 선형보간하면 문턱을 넘는 칸에서
    **어느 분기에도 없는 중간값**이 나온다.  325 kt / 20,000 ft 가 바로 그
    칸이라 0.4966 이 심겼었다 (JSBSim 실측 `fcs/tef-control` = 1.000).  뒷전
    플랩 킨매틱이 1/3 norm/s 라 **1.5 초 동안** 플랩이 절반만 펴진 채로 돌고,
    그 1.5 초가 첫 머지와 겹친다.  ace 대 ace 16,384 판에서 시간초과 11.8 ->
    14.0 % 를 움직인 것이 이 한 줄이다 (JSBSim 13.8 %).
    """
    return torch.where(
        vc_kts < TEF_VC_KT, torch.full_like(vc_kts, 0.349 * TEF_NORM_GAIN),
        torch.where(mach > MACH_HI,
                    torch.full_like(vc_kts, TEF_HI_MACH_RAD * TEF_NORM_GAIN),
                    torch.zeros_like(vc_kts))).clamp(-1.0, 1.0)


def eye_arm_ft(cg_in: torch.Tensor) -> torch.Tensor:
    """무게중심 기준 조종석 눈점 `(N,3)` [ft, body].

    `FGMassBalance::StructuralToBody` -- 구조축은 x 가 뒤, z 가 위라 x 와 z 만
    부호가 뒤집힌다.  통째로 뒤집으면 크기는 맞고 부호만 틀려서 안 보인다.
    """
    ex, ey, ez = EYEPOINT_IN
    return torch.stack(((cg_in[..., 0] - ex) / 12.0,
                        (ey - cg_in[..., 1]) / 12.0,
                        (cg_in[..., 2] - ez) / 12.0), dim=-1)


def pilot_accel_g(a_body_prev: torch.Tensor, wdot_prev: torch.Tensor,
                  omega_now: torch.Tensor, r_eye: torch.Tensor) -> torch.Tensor:
    """조종석 하중배수 `(N,3)` [g].  `FGAccelerations::CalculatePilotAccel`.

        n = ( vBodyAccel(k-1) + wdot(k-1) x r + w(k) x (w(k) x r) ) / g_SL

    **입력마다 나이가 다르다.**  JSBSim 프레임 순서가
    `FCS -> Auxiliary -> 공력 -> ... -> Accelerations` 라, Auxiliary 안에서
    `vBodyAccel` 과 `vPQRidot` 은 직전 프레임 Accelerations 가 만든 값이고
    `vPQR` 은 이번 프레임 Propagate 가 방금 적분한 값이다.  실측 잔차:

        이 조합                    max 8.2e-7   p99 2.9e-7
        wdot 을 이번 프레임으로     max 4.0e+0   p99 1.3e-1
        각속도까지 직전 프레임으로   max 1.3e-1   p99 1.4e-2
        전부 이번 프레임            max 3.6e+0   p99 1.6e-1

    중앙값은 어느 조합이나 작아서 **고하중에서만 튄다** -- 그래서 틀려도 한참
    모른다.  `a_body` 는 **중력을 뺀** 공력+추력이라 수평비행에서 z 가 -1 이고,
    `AircraftState.nz` 는 그것을 뒤집은 +1 이다 (두 계층이 반대 부호를 쓴다).

    레버암 두 항 모두 필요하다 -- 조종석이 CG 앞 12.03 ft·위 2.76 ft 라
    `wdot x r` 이 p99 0.52 g, 원심항이 p99 0.25 g 다.
    """
    ang = (torch.cross(wdot_prev, r_eye, dim=-1)
           + torch.cross(omega_now, torch.cross(omega_now, r_eye, dim=-1), dim=-1))
    return (a_body_prev + ang) / G_STD_FPS2


# =============================================================================
# 중력 -- JSBSim 1.3 기본 모델(WGS84 + J2)의 크기
# =============================================================================
#: JSBSim `FGInertial` 상수 (ft 단위).
_GM_FT3_S2 = 14.0764417572e15
_A_FT = 20925646.32546
_B_FT = 20855486.5951
_J2 = 1.0826266835531513e-3


def gravity_j2_ms2(lat_deg: float, h_ft: float) -> float:
    """측지 위도 `lat_deg`, 해면고도 `h_ft` 에서 JSBSim 중력(원심력 제외)의 크기 [m/s^2].

    `FGInertial::GetGravityJ2` 와 같은 식이다.  JSBSim `accelerations/gravity-ft_sec2`
    와 1e-8 (상대) 안에서 맞는다 (위도 0/37.6/60, 고도 5k~40k ft 실측).
    `RigidBody6DOF` 는 이 값을 `H_REF`(20,000 ft) 에서 한 번 받아 역제곱으로 늘인다.
    """
    e2 = 1.0 - (_B_FT / _A_FT) ** 2
    s, c = math.sin(math.radians(lat_deg)), math.cos(math.radians(lat_deg))
    n_rad = _A_FT / math.sqrt(1.0 - e2 * s * s)
    x, z = (n_rad + h_ft) * c, (n_rad * (1.0 - e2) + h_ft) * s
    r = math.hypot(x, z)
    sin_gc = z / r
    pre = 1.5 * _J2 * (_A_FT / r) ** 2
    g = _GM_FT3_S2 / (r * r)
    gx = -g * (1.0 + pre * (1.0 - 5.0 * sin_gc * sin_gc)) * x / r
    gz = -g * (1.0 + pre * (3.0 - 5.0 * sin_gc * sin_gc)) * z / r
    return math.hypot(gx, gz) * FT


# =============================================================================
# 탱크 질량 -- JSBSim 과 같은 규칙, 표 없음
# =============================================================================

class TankMass:
    """f16.xml 의 빈 기체 + 조종사 + 연료탱크 네 개(점질량)로 질량·관성·무게중심.

    `MassModel`(연료 합계 하나로 보간하는 표)과 같은 자리에 꽂힌다 --
    `props(fuel)` / `advance(fuel, flow_pps)` 인데 `fuel` 이 `(N, 4)` 탱크별 [lb] 다.

    JSBSim 1.3 과 같은 식이다:

        무게중심  (W_e r_e + sum W_i r_i) / W          구조축 [in]
        관성      J_xml + sum m_i (평행축, 현재 CG 기준)  `FGMassBalance::GetPointmassInertia`
        소모      연료가 있는 급유 탱크에 **똑같이 나눠** 뺀다 (`FGPropulsion::ConsumeFuel`)
        급유      꽉 차지 않은(< 99.99 %) 탱크에 100 lb/s 를 똑같이 나눠 넣는다
                  (`FGPropulsion::DoRefuel`).  기본은 꺼져 있다.

    **순서도 JSBSim 과 같다**: 한 프레임의 질량은 직전 프레임까지 태운 연료로
    잰다 (`FGMassBalance` 가 `FGPropulsion` 보다 먼저 돈다).  `F16Stick` 이 프레임
    머리에서 `props`, 꼬리에서 `advance` 를 부르는 것이 그 순서다.  하나 더:
    탱크의 평행축 항은 `FGPropulsion` 이 **그때의 무게중심**(한 프레임 전 것)으로
    미리 계산해 두므로, 탱크 항만 직전 프레임 무게중심을 기준으로 한다 (`cg_tank`).
    이걸 빼면 관성이 1e-6 (상대) 어긋나고, 넣으면 3e-11 이다 (`f16_check.py mass`).

    연료가 전부 떨어지면 JSBSim 은 엔진을 끈다(추력 0, N2 감속).  **그것은 흉내 내지
    않는다** -- 탱크가 0 에 머물 뿐 엔진은 계속 돈다.
    """
    EMPTY_LBS = 17400.0
    CG_EMPTY_IN = (-193.0, 0.0, -5.1)
    #: (ixx, iyy, izz, ixz) [slug ft^2].  ixz 는 `inertia/ixz-slugs_ft2` 부호 그대로.
    J_EMPTY = (9496.0, 55814.0, 63100.0, -982.0)
    #: (무게 [lb], 위치 [in]).  f16.xml 의 `<pointmass name="Pilot">`.
    POINTMASSES = ((230.0, (-336.2, 0.0, 0.0)),)
    TANK_IN = ((-174.4, 65.0, 5.0), (-174.4, -65.0, 5.0),
               (-174.4, 65.0, -15.0), (-174.4, -65.0, -15.0))
    TANK_CAP_LBS = (3486.0, 3486.0, 2991.0, 2991.0)
    #: f16.xml 기본 탱크량 (내부 1,500 x 2).
    DEFAULT_LBS = (1500.0, 1500.0, 0.0, 0.0)
    #: `FGPropulsion` 의 RefuelRate 6,000 lb/min.
    REFUEL_PPS = 100.0

    def __init__(self, n: int, device, dtype, refuel: bool = False,
                 fuel_lbs=None) -> None:
        self.refuel = bool(refuel)
        self.device, self.dtype = device, dtype
        f0 = self.DEFAULT_LBS if fuel_lbs is None else fuel_lbs
        self.fuel = torch.as_tensor(f0, device=device, dtype=dtype).expand(n, 4).clone()
        t = lambda v: torch.tensor(v, device=device, dtype=dtype)
        self._r = t(self.TANK_IN)                              # (4, 3)
        self._cap = t(self.TANK_CAP_LBS)                       # (4,)
        self._cg_e = t(self.CG_EMPTY_IN)
        self._pm_r = [t(r) for _, r in self.POINTMASSES]
        self._w_fixed = self.EMPTY_LBS + sum(w for w, _ in self.POINTMASSES)
        self._mom_fixed = t([self.EMPTY_LBS * self.CG_EMPTY_IN[i]
                             + sum(w * r[i] for w, r in self.POINTMASSES)
                             for i in range(3)])
        self._axis = t((-1.0 / 12.0, 1.0 / 12.0, -1.0 / 12.0))  # 구조축 [in] -> body [ft]

    def _pm(self, m_slug: torch.Tensor, r_in: torch.Tensor, cg_in: torch.Tensor):
        """점질량의 (ixx, iyy, izz, ixz) 기여.  `FGMassBalance::GetPointmassInertia`."""
        v = (r_in - cg_in) * self._axis
        vx, vy, vz = v.unbind(-1)
        return (m_slug * (vy * vy + vz * vz), m_slug * (vx * vx + vz * vz),
                m_slug * (vx * vx + vy * vy), -m_slug * vx * vz)

    def props(self, fuel: torch.Tensor, cg_tank: torch.Tensor | None = None):
        """(MassProps[SI], cg_in [(N,3) in], mass_slugs [(N,)]).  `MassModel.props` 와 같은 꼴.

        `cg_tank` 는 탱크 평행축 항의 기준점이다 (직전 프레임 무게중심).  없으면
        지금 무게중심을 쓴다 (정지 상태 -- 트림 직후처럼 연료가 안 변한 경우).
        """
        w = self._w_fixed + fuel.sum(-1)
        cg = (self._mom_fixed + (fuel.unsqueeze(-1) * self._r).sum(-2)) / w.unsqueeze(-1)
        cgt = cg if cg_tank is None else cg_tank
        ixx, iyy, izz, ixz = (torch.full_like(w, v) for v in self.J_EMPTY)
        terms = [self._pm(torch.full_like(w, self.EMPTY_LBS / G_STD_FPS2), self._cg_e, cg)]
        for (pw, _), pr in zip(self.POINTMASSES, self._pm_r):
            terms.append(self._pm(torch.full_like(w, pw / G_STD_FPS2), pr, cg))
        for i in range(4):
            terms.append(self._pm(fuel[..., i] / G_STD_FPS2, self._r[i], cgt))
        for a, b, c, d in terms:
            ixx, iyy, izz, ixz = ixx + a, iyy + b, izz + c, ixz + d
        mass_slugs = w / G_STD_FPS2
        mp = RB.MassProps(mass=mass_slugs * SLUG, ixx=ixx * SLUGFT2,
                          iyy=iyy * SLUGFT2, izz=izz * SLUGFT2, ixz=ixz * SLUGFT2)
        return mp, cg, mass_slugs

    def advance(self, fuel: torch.Tensor, flow_pps: torch.Tensor) -> torch.Tensor:
        """한 물리 프레임: 소모 뒤 (켜져 있으면) 급유.  탱크 사이 이송·투하는 없다."""
        need = (flow_pps * DT_PHYS).unsqueeze(-1)
        has = fuel > 0.0
        # 개수(int64)는 연료 dtype 으로 바꿔 나눈다 -- 파이썬 실수/정수 텐서는 float32 로 승격된다.
        per = need / has.sum(-1, keepdim=True).clamp_min(1).to(fuel.dtype)
        left = fuel - per
        fuel = torch.where(has, torch.where(left >= 0.0, left, torch.zeros_like(left)), fuel)
        if self.refuel:
            open_ = (100.0 * fuel / self._cap) < 99.99
            k = open_.sum(-1, keepdim=True).clamp_min(1).to(fuel.dtype)
            add = torch.where(open_, (self.REFUEL_PPS * DT_PHYS) / k, torch.zeros_like(fuel))
            fuel = torch.minimum(fuel + add, self._cap)
        return fuel

    @classmethod
    def internal_first(cls, total_lbs: torch.Tensor) -> torch.Tensor:
        """연료 합계 [lb] -> 탱크 4 개.  내부 두 탱크를 먼저 채우고 넘치면 외부로."""
        cap_in = cls.TANK_CAP_LBS[0] + cls.TANK_CAP_LBS[1]
        t = total_lbs.clamp(0.0, sum(cls.TANK_CAP_LBS))
        inner = t.clamp(max=cap_in) / 2.0
        outer = (t - cap_in).clamp_min(0.0) / 2.0
        return torch.stack((inner, inner, outer, outer), -1)


# =============================================================================
# 트림 격자 -- JSBSim do_trim(1) 을 (고도 x 속도 x 연료) 로 잰 표
# =============================================================================

TRIM_TABLE = os.path.join(_HERE, "f16_trim.npz")
#: 표의 값 열 이름 (npz 키와 같다).
TRIM_KEYS = ("theta", "phi", "pitch_trim", "elevator_rad", "throttle", "n2")


class TrimGrid:
    """`f16_trim_build.py` 가 만든 표를 삼선형 보간한다 (그래프 안에서 돈다).

    축은 해면고도 [ft], 진대기속도 [kt], 연료 합계 [lb] (탱크 배치는
    `TankMass.internal_first`).  트림이 안 잡힌 칸은 `ok=False` 로 표시돼 있고,
    보간에 쓰이는 여덟 모서리 중 하나라도 그러면 결과의 `ok` 가 False 다
    (JSBSim `do_trim` 이 실패하는 곳과 같다 -- 값은 가장 가까운 잡힌 칸 것을 쓴다).
    """

    def __init__(self, path: str = TRIM_TABLE, device="cpu", dtype=torch.float32):
        z = np.load(path)
        t = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float64), device=device, dtype=dtype)
        self.h_ft, self.v_kt, self.fuel_lbs = (t(z["h_ft"]), t(z["v_kt"]), t(z["fuel_lbs"]))
        self._axes_py = tuple(tuple(float(x) for x in z[k]) for k in ("h_ft", "v_kt", "fuel_lbs"))
        ok = np.asarray(z["ok"], dtype=bool)
        vals = np.stack([np.asarray(z[k], dtype=np.float64) for k in TRIM_KEYS], -1)
        if not ok.all():
            good = np.argwhere(ok)
            for bad in np.argwhere(~ok):
                j = good[np.abs(good - bad).sum(-1).argmin()]
                vals[tuple(bad)] = vals[tuple(j)]
        self.vals = t(vals)                                   # (H, V, F, K)
        self.ok = torch.as_tensor(ok, device=device)

    @staticmethod
    def _loc(x: torch.Tensor, axis: torch.Tensor, lo: float, hi: float):
        xc = x.clamp(lo, hi)
        i = torch.bucketize(xc, axis).clamp(1, axis.numel() - 1)
        x0, x1 = axis[i - 1], axis[i]
        return i, ((xc - x0) / (x1 - x0)).clamp(0.0, 1.0), (x >= lo) & (x <= hi)

    def __call__(self, h_ft: torch.Tensor, v_kt: torch.Tensor, fuel_lbs: torch.Tensor):
        """-> (dict 값 `(N,)`, ok `(N,)` bool)."""
        (hl, hh), (vl, vh), (fl, fh) = ((a[0], a[-1]) for a in self._axes_py)
        ih, wh, inh = self._loc(h_ft, self.h_ft, hl, hh)
        iv, wv, inv = self._loc(v_kt, self.v_kt, vl, vh)
        iff, wf, inf_ = self._loc(fuel_lbs, self.fuel_lbs, fl, fh)
        out = 0.0
        ok = inh & inv & inf_
        for a in (0, 1):
            for b in (0, 1):
                for c in (0, 1):
                    w = ((wh if a else 1 - wh) * (wv if b else 1 - wv)
                         * (wf if c else 1 - wf)).unsqueeze(-1)
                    ii, jj, kk = ih - 1 + a, iv - 1 + b, iff - 1 + c
                    out = out + w * self.vals[ii, jj, kk]
                    ok = ok & self.ok[ii, jj, kk]
        return dict(zip(TRIM_KEYS, out.unbind(-1))), ok


# =============================================================================
# 조종간 직접 입력 플랜트
# =============================================================================

class F16Stick:
    """F-16 `N` 대를 조종간 네 개로 물리 프레임(1/120 s)씩 전진시키는 배치 플랜트.

        dyn = F16Stick(4096, device="cuda")
        ok = dyn.reset(pos_ned, psi, vt_ms)            # 수평 트림으로 시작
        for _ in range(1200):
            dyn.step(stick)                            # (N, 4) = aileron, elevator, rudder, throttle
        s = dyn.state()                                # pos_ned, quat, euler, uvw, pqr, ...

    **스틱 규약** ("+ = 오른쪽 / 당김"): aileron·elevator·rudder 는 [-1, 1],
    throttle 은 [0, 1] (1 = 애프터버너 최대).  JSBSim `fcs/*-cmd-norm` 으로는
    (aileron, -elevator, -rudder, throttle) 이다 (`BatchFLCS.from_stick`).

    **`step(u)` 한 번 = JSBSim 의 `set_controls(u); run()` 한 번.**  JSBSim 은
    프레임을 적분(Propagate)으로 시작하므로 `u` 가 만든 힘은 **다음** 프레임의
    적분에 들어간다.  그래서 이 플랜트도 직전 스틱을 들고 있다가 한 프레임 늦게
    쓴다 (`self.stick`).  리셋 직후 들고 있는 스틱은 트림 조종값이다.  상태
    (위치·자세·속도·각속도)는 JSBSim 의 `run()` 직후와 같은 시점이다.

    FullDynamics 와의 관계: `_substep` 이 `FullDynamics._substep` 과 같은 식, 같은
    순서이고 오토파일럿·목표만 빠졌다.  `F16Stick.compat_gym(...)` + `reset_contract`
    는 FullDynamics 와 같은 질량 표·트림 표·위도·중력을 쓰고, 그러면 FullDynamics 가
    실제로 쓴 스틱을 먹였을 때 **비트까지 같다** (`guards.py`).
    """

    _RB_STATE = ("pos_ned", "uvw", "quat", "pqr", "_fresh")

    def __init__(self, n: int, device="cuda", dtype=torch.float32, *,
                 lat0_deg: float = 0.0, mass: str = "tanks", refuel: bool = False,
                 fuel_lbs=None, gravity_ms2: float | None = None,
                 integrator: str = "jsbsim", tables: str | None = None,
                 trim_table: str | None = TRIM_TABLE,
                 gym_projection: bool = False,  # [export:drop-line]
                 ) -> None:
        self.n = self.N = int(n)
        self.device = torch.device(device)
        self.dtype = dtype
        self.lat0_deg = float(lat0_deg)
        dev = str(self.device)
        tab = tables or os.path.join(_HERE, "f16_tables.npz")
        g = gravity_j2_ms2(lat0_deg, RB.H_REF / FT) if gravity_ms2 is None else gravity_ms2
        self.rb = RB.RigidBody6DOF((self.N,), dt=DT_PHYS, device=self.device,
                                   dtype=dtype, integrator=integrator,
                                   lat0_deg=lat0_deg, gravity=g)
        # 학습 환경 백엔드의 좌표(구면 투영) -- `rbdyn.RigidBody6DOF(gym_projection)`  # [export:drop-line]
        self.rb._gym_proj = bool(gym_projection)  # [export:drop-line]
        self.flcs = BatchFLCS(self.N, device=dev, dtype=dtype, dt=DT_PHYS)
        self.aero = F16Aero(tab, device=dev, dtype=dtype)
        self.turbine = F100Turbine(tab, device=dev, dtype=dtype)
        self.atmos = StdAtmosphere(device=dev, dtype=dtype)
        if mass == "tanks":
            self.mass = TankMass(self.N, self.device, dtype, refuel=refuel, fuel_lbs=fuel_lbs)
        # [export:drop-begin]
        elif mass == "table":
            if not refuel:
                raise ValueError("mass='table' 은 급유 램프(refuel=True) 전용 표다")
            self.mass = MassModel(self.N, self.device, dtype, enabled=True)
        # [export:drop-end]
        else:
            raise ValueError(f"mass={mass!r}")
        self.trim = (TrimGrid(trim_table, device=self.device, dtype=dtype)
                     if trim_table and os.path.exists(trim_table) else None)

        self._rp = tuple(float(v) for v in self.aero.aerorp_in)
        self._trim_vt = torch.tensor(_TRIM_VT, device=self.device, dtype=dtype)  # [export:drop-line]
        self._trim = torch.tensor(_TRIM_ROWS, device=self.device, dtype=dtype)   # [export:drop-line]
        self.rb.mass_props = self.mass.props(self.mass.fuel)[0]

        z = torch.zeros(self.N, device=self.device, dtype=dtype)
        self.n2 = z.clone()
        self.n2norm = z.clone()
        self.fuel = self.mass.fuel
        self.ff_pps = z.clone()
        self.pitch_trim = z.clone()
        self.a_body = torch.zeros(self.N, 3, device=self.device, dtype=dtype)
        self.wdot_i = torch.zeros(self.N, 3, device=self.device, dtype=dtype)
        self.n_pilot = torch.zeros(self.N, 3, device=self.device, dtype=dtype)
        self.n_pilot[:, 2] = -1.0
        #: JSBSim 이 지금 들고 있는 스틱 (다음 프레임의 힘에 쓰인다).
        self.stick = torch.zeros(self.N, 4, device=self.device, dtype=dtype)
        #: 엔진 스냅 대기 (리셋 뒤 두 번째 프레임) / 트림 프레임 (리셋 뒤 첫 프레임).
        self._engine_trim = torch.zeros(self.N, dtype=torch.bool, device=self.device)
        self._trim_frame = torch.zeros(self.N, dtype=torch.bool, device=self.device)
        self._s9 = torch.zeros(self.N, 9, device=self.device, dtype=dtype)  # [export:drop-line]
        #: 탱크 평행축 항의 기준 무게중심 (직전 프레임) [in].  탱크 모델에서만 쓴다.
        self._tank = isinstance(self.mass, TankMass)
        self._cg_tank = self.mass.props(self.mass.fuel)[1].clone()

    # [export:drop-begin]
    @classmethod
    def compat_gym(cls, n: int, device="cuda", dtype=torch.float32, **kw) -> "F16Stick":
        """학습 환경(FullDynamics)과 같은 설정: 급유 램프 표, 20,000 ft 트림표, 교전장 위도·중력."""
        return cls(n, device, dtype, lat0_deg=RB.CENTER_LAT_DEG, mass="table",
                   refuel=True, gravity_ms2=RB.G0, gym_projection=True, **kw)
    # [export:drop-end]

    # -- 리셋 -----------------------------------------------------------------

    def _mask(self, mask):
        return (torch.ones(self.N, dtype=torch.bool, device=self.device)
                if mask is None else mask.reshape(self.N).to(device=self.device,
                                                             dtype=torch.bool))

    def _seed_common(self, m0, alpha0, ptrim, ele_rad, n2_0, v_ned, h_ft, speed,
                     stick0, fuel0, a_trim=None, npz0=None) -> None:
        """강체를 뺀 나머지 상태를 트림 값으로 민다.  `FullDynamics.reset` 과 같은 식·순서."""
        m1 = m0.unsqueeze(-1)

        def put(buf, val):
            buf.copy_(torch.where(m1 if buf.ndim == 2 else m0, val, buf))

        _, P_psf, _, a_fps = self.atmos(h_ft)
        mach0 = (speed / FT) / a_fps
        vc0 = vcalibrated_kts(mach0, P_psf)
        vg0 = torch.hypot(v_ned[..., 0], v_ned[..., 1]) / FT
        tef = tef_control_seed(vc0, mach0)
        self.flcs.reset(mask=m0, alpha_rad=alpha0,
                        n_pilot_z_norm=(torch.full_like(speed, -1.0) if npz0 is None
                                        else npz0),
                        mach=mach0, vc_kts=vc0, vg_fps=vg0,
                        ele_pos_norm=ele_rad / ELEVATOR_RANGE_RAD,
                        tef_control=tef)
        put(self.pitch_trim, ptrim)
        put(self.n2, n2_0)
        self._engine_trim.logical_or_(m0)
        self._trim_frame.logical_or_(m0)
        self.n2norm.copy_((self.n2 - self.turbine.idle_n2) / self.turbine.n2_factor)
        put(self.fuel, fuel0)
        if self._tank:
            put(self._cg_tank, self.mass.props(fuel0)[1])
        put(self.ff_pps, torch.zeros_like(speed))
        if a_trim is None:
            ct, st_ = torch.cos(alpha0), torch.sin(alpha0)
            a_trim = torch.stack((G_STD_FPS2 * st_, torch.zeros_like(ct),
                                  -G_STD_FPS2 * ct), dim=-1)
            npil = torch.zeros_like(self.n_pilot)
            npil[:, 0], npil[:, 2] = st_, -ct
        else:
            # 트림 표가 잰 트림 프레임의 비중력 비력을 그대로 (`reset_contract`)
            npil = a_trim / G_STD_FPS2
        put(self.a_body, a_trim)
        put(self.wdot_i, torch.zeros_like(self.wdot_i))
        put(self.n_pilot, npil)
        put(self.stick, stick0)

    # [export:drop-begin]
    def reset_contract(self, S: torch.Tensor, mask: torch.Tensor | None = None) -> None:
        """FullDynamics 와 같은 리셋: ENU 9 값 계약 `(N, 9)` + 학습 환경 트림 표
        (`gym_trim.GymTrim` -- 같은 함수를 불러 비트까지 같다).  **`S` 를 되받아
        쓴다** (트림 뱅크·피치·트림 속도 벡터).
        """
        from student.gpu.gym_trim import GymTrim
        if getattr(self, "_gym_trim", None) is None:
            self._gym_trim = GymTrim(self.device, self.dtype)
        s = S.reshape(self.N, 9).to(device=self.device, dtype=self.dtype)
        x, y, h, _phi, _theta, psi, vx, vy, vz = s.unbind(-1)
        speed = torch.linalg.vector_norm(torch.stack((vy, vx, -vz), dim=-1), dim=-1)
        tr = self._gym_trim.reset_values(psi, speed)
        v_ned = tr["v_ned"]
        vx, vy, vz = v_ned[..., 1], v_ned[..., 0], -v_ned[..., 2]
        h_ft = h / FT
        m0 = self._mask(mask)
        self._s9[:, 0], self._s9[:, 1], self._s9[:, 2] = x, y, h
        self._s9[:, 3], self._s9[:, 4], self._s9[:, 5] = tr["phi"], tr["theta"], psi
        self._s9[:, 6], self._s9[:, 7], self._s9[:, 8] = vx, vy, vz
        self.rb.reset_masked(m0, self._s9)
        stick0 = torch.zeros_like(self.stick)
        stick0[:, 3] = tr["throttle"]
        fuel0 = (torch.full_like(speed, MassModel.FUEL0_LBS) if self.fuel.ndim == 1
                 else torch.as_tensor(TankMass.DEFAULT_LBS, device=self.device,
                                      dtype=self.dtype).expand(self.N, 4))
        self._seed_common(m0, tr["alpha"], tr["pitch_trim"], tr["elevator_rad"], tr["n2"],
                          v_ned, h_ft, speed, stick0, fuel0,
                          a_trim=tr["a_trim"], npz0=tr["npz"])
        S9 = S.reshape(self.N, 9)
        S9[..., 3] = torch.where(m0, tr["phi"], S9[..., 3])
        S9[..., 4] = torch.where(m0, tr["theta"], S9[..., 4])
        for j, v in ((6, vx), (7, vy), (8, vz)):
            S9[..., j] = torch.where(m0, v, S9[..., j])
    # [export:drop-end]

    def reset(self, pos_ned: torch.Tensor, psi: torch.Tensor, vt_ms: torch.Tensor,
              fuel_lbs: torch.Tensor | None = None,
              mask: torch.Tensor | None = None) -> torch.Tensor:
        """수평 트림 비행으로 시작한다 (JSBSim `do_trim(1)` 과 같은 자리).

        pos_ned  (N, 3) [m]   북·동·아래.  아래 = -해면고도.
        psi      (N,)   [rad] 진방위 (북 0, 동 +pi/2).
        vt_ms    (N,)   [m/s] 진대기속도.
        fuel_lbs (N, 4) [lb]  탱크별 연료.  없으면 f16.xml 기본 (1,500, 1,500, 0, 0).
        mask     (N,)   bool  켜진 기체만 리셋 (그래프 안에서 돈다).

        돌려주는 `(N,)` bool 은 트림 표 안(트림이 잡히는 영역)인지다.
        """
        if self.trim is None:
            raise RuntimeError("트림 표(f16_trim.npz)가 없다 -- f16_trim_build.py 를 돌려라")
        if not isinstance(self.mass, TankMass):
            raise RuntimeError("reset() 은 탱크 질량 모델 전용이다 (표 모델은 reset_contract)")
        dt, dev = self.dtype, self.device
        pos = pos_ned.to(device=dev, dtype=dt).reshape(self.N, 3)
        psi = psi.to(device=dev, dtype=dt).reshape(self.N)
        speed = vt_ms.to(device=dev, dtype=dt).reshape(self.N)
        fuel0 = (torch.as_tensor(TankMass.DEFAULT_LBS, device=dev, dtype=dt).expand(self.N, 4)
                 if fuel_lbs is None else fuel_lbs.to(device=dev, dtype=dt).reshape(self.N, 4))
        h_ft = -pos[:, 2] / FT
        tr, ok = self.trim(h_ft, speed / KT_TO_MS, fuel0.sum(-1))
        quat = RB.quat_from_euler(tr["phi"], tr["theta"], psi)
        v_ned = torch.stack((speed * torch.cos(psi), speed * torch.sin(psi),
                             torch.zeros_like(speed)), -1)
        uvw = torch.einsum("...ij,...j->...i", RB.dcm_l2b(quat), v_ned)
        alpha0 = torch.atan2(uvw[:, 2], uvw[:, 0])
        m0 = self._mask(mask)
        m1 = m0.unsqueeze(-1)
        rb = self.rb
        torch.where(m1, pos, rb.pos_ned, out=rb.pos_ned)
        torch.where(m1, quat, rb.quat, out=rb.quat)
        torch.where(m1, uvw, rb.uvw, out=rb.uvw)
        rb.pqr.mul_(~m1)
        rb._fresh |= m1
        stick0 = torch.zeros_like(self.stick)
        stick0[:, 3] = tr["throttle"]
        self._seed_common(m0, alpha0, tr["pitch_trim"], tr["elevator_rad"], tr["n2"],
                          v_ned, h_ft, speed, stick0, fuel0)
        return ok

    # -- 전진 -----------------------------------------------------------------

    def step(self, stick: torch.Tensor, substeps: int = 1) -> None:
        """`substeps` 번의 `set_controls(stick); run()`.  `stick` 은 (N, 4)."""
        stick = stick.to(device=self.device, dtype=self.dtype).reshape(self.N, 4)
        carry = (self.n_pilot, self.n2, self.n2norm, self.fuel,
                 self.a_body, self.wdot_i, self.ff_pps)
        held = self.stick
        for _ in range(int(substeps)):
            carry = self._substep(*carry, stick=held)
            held = stick
        for buf, val in zip((self.n_pilot, self.n2, self.n2norm, self.fuel,
                             self.a_body, self.wdot_i, self.ff_pps), carry):
            buf.copy_(val)
        self.stick.copy_(stick)

    def _substep(self, n_pilot, n2, n2norm, fuel, a_body, wdot_i, ff_pps, *, stick):
        """물리 한 프레임.  `FullDynamics._substep` 에서 오토파일럿만 뺀 같은 식·순서."""
        rb = self.rb
        if self._tank:
            mp, cg_in, mass_slugs = self.mass.props(fuel, self._cg_tank)
            self._cg_tank.copy_(cg_in)
        else:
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

        w_i = pqr + torch.einsum("...ij,...j->...i", RB.dcm_l2b(quat),
                                 rb.w_earth_ned.expand_as(pqr))
        n_pilot = pilot_accel_g(a_body, wdot_i, w_i, eye_arm_ft(cg_in))
        npz, npy = n_pilot[..., 2], n_pilot[..., 1]

        # --- FLCS: 스틱 -> 조종면 (한 프레임 지연은 BatchFLCS 가 스스로 한다) ----
        ail_u, ele_u, rud_u, thr_u = stick.unbind(-1)
        ail_c, ele_c, rud_c, thr_c = BatchFLCS.from_stick(
            ail_u, ele_u, rud_u, thr_u)
        fl = self.flcs.step(ail_c, ele_c, rud_c, thr_c,
                            alpha_rad=alpha, p_aero=p, q_aero=q, r_aero=r,
                            n_pilot_z_norm=npz, n_pilot_y_norm=npy,
                            mach=mach, vc_kts=vc_kts, vg_fps=vg_fps,
                            theta_rad=theta, phi_rad=phi,
                            pitch_trim_cmd=self.pitch_trim)

        # --- 추진 (`fcs/throttle-cmd-norm` 을 넣는다 -- 2 배는 터빈이 곱한다) ----
        pos_cmd, aug_cmd = F100Turbine.split_throttle(thr_c)
        thrust, n2, n2norm = self.turbine.step(
            n2, n2norm, thr_c, mach, h_ft, DT_PHYS, rho=rho)
        # 트림 뒤 첫 "진짜" 프레임(리셋 뒤 두 번째)은 N2 를 목표로 스냅한다
        # (JSBSim tpTrim 한 프레임).  스냅이 없는 기체는 where 가 값을 그대로 둔다.
        snap = self._engine_trim & ~self._trim_frame
        n2 = torch.where(snap, self.turbine.idle_n2
                         + pos_cmd * self.turbine.n2_factor, n2)
        n2norm = torch.where(snap, pos_cmd, n2norm)
        thrust = torch.where(
            snap, self.turbine.thrust(pos_cmd, aug_cmd, mach, h_ft), thrust)
        ff_pps = torch.where(
            snap, fuel_flow_pps(thrust, aug_cmd, n2norm), ff_pps)
        self._engine_trim.logical_and_(~snap)
        self._trim_frame.zero_()

        # --- 공력 -------------------------------------------------------------
        st = AeroState(alpha=alpha, beta=beta, mach=mach, qbar=qbar, vt=vt_fps,
                       p=p, q=q, r=r,
                       elevator=fl.elevator_pos_rad,
                       aileron=fl.aileron_pos_rad,
                       rudder=fl.rudder_pos_rad,
                       lef=fl.lef_pos_rad,
                       speedbrake=fl.speedbrake_pos_rad,
                       flaperon_mix=fl.flaperon_mix_rad,
                       gear=fl.gear_pos_norm)
        out = self.aero(st)
        l_cg, m_cg, n_cg = self._moments_about_cg(out, cg_in)

        # --- 합력 -> 적분 -----------------------------------------------------
        fbx = out["fbx"] + thrust
        f_lbs = torch.stack((fbx, out["fby"], out["fbz"]), dim=-1)
        m_lbsft = torch.stack(
            (l_cg, m_cg + (cg_in[..., 2] / 12.0) * thrust, n_cg), dim=-1)
        wrench = RB.Wrench(force=f_lbs * LBF, moment=m_lbsft * LBFFT)
        wdot_i = RB._solve_inertia(mp, RB._moment_minus_gyro(mp, w_i,
                                                             wrench.moment))
        a_body = f_lbs / mass_slugs.unsqueeze(-1)
        rb.step(wrench, mp)
        ff_pps = fuel_flow_seek(ff_pps, fuel_flow_pps(thrust, aug_cmd, n2norm))
        fuel = self.mass.advance(fuel, ff_pps)
        return n_pilot, n2, n2norm, fuel, a_body, wdot_i, ff_pps

    def _moments_about_cg(self, out: dict, cg_in: torch.Tensor):
        """공력 모멘트를 기준점(AERORP)에서 무게중심으로 옮긴다."""
        rp = self._rp
        dx = (cg_in[..., 0] - rp[0]) / 12.0
        dy = (rp[1] - cg_in[..., 1]) / 12.0
        dz = (cg_in[..., 2] - rp[2]) / 12.0
        fx, fy, fz = out["fbx"], out["fby"], out["fbz"]
        return (out["l"] + dy * fz - dz * fy,
                out["m"] + dz * fx - dx * fz,
                out["n"] + dx * fy - dy * fx)

    # -- 읽기 -----------------------------------------------------------------

    def state(self) -> dict:
        """지금 상태 (복사본).  단위는 SI 와 라디안, 연료만 [lb]."""
        rb = self.rb
        phi, theta, psi = RB.euler_from_quat(rb.quat)
        u, v, w = rb.uvw.unbind(-1)
        return dict(pos_ned=rb.pos_ned.clone(), quat=rb.quat.clone(),
                    euler=torch.stack((phi, theta, psi), -1), uvw=rb.uvw.clone(),
                    pqr=rb.pqr.clone(), vel_ned=rb.velocity_ned(),
                    alpha=torch.atan2(w, u),
                    beta=torch.atan2(v, torch.sqrt(u * u + w * w).clamp_min(1e-9)),
                    n2=self.n2.clone(), fuel_lbs=self.fuel.clone(),
                    n_pilot=self.n_pilot.clone())

    def watched_tensors(self) -> dict:
        """스텝을 건너 사는 상태 전부 (CUDA 그래프에서 주소가 안 바뀌어야 한다)."""
        out = {f"rb.{k}": getattr(self.rb, k) for k in self._RB_STATE}
        for key, lst in getattr(self.rb, "_hist", {}).items():
            for i, t in enumerate(lst):
                out[f"rb._hist.{key}[{i}]"] = t
        out.update({f"flcs.{k}": getattr(self.flcs, k) for k in BatchFLCS.N_STATE_KEYS})
        out.update({f"plant.{k}": getattr(self, k) for k in
                    ("n2", "n2norm", "fuel", "ff_pps", "pitch_trim", "a_body",
                     "wdot_i", "n_pilot", "stick", "_engine_trim", "_trim_frame",
                     "_cg_tank")})
        return out
