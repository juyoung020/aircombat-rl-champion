"""`aircombat_gym/core/control/autopilot.py` 를 torch 배치로.

정책이 말을 거는 계층이다.  (기수, 속도, 고도) 목표를 스틱·스로틀로 바꾸고,
그 스틱은 아래층 FLCS(`gpu/flcs.py`)가 다시 조종면으로 바꾼다.

    정책 (20 Hz, 기수 델타 ±30 deg / 속도 델타 ±20 kt)
      -> BatchTargets     목표를 다시 뽑거나(델타≠0) 얼린다(델타=0)
      -> BatchAutopilot   120 Hz, substep 6
      -> BatchFLCS        120 Hz
      -> 조종면

원본은 순수 파이썬 스칼라 코드다.  어려운 데가 아니라 **분기가 많은** 것이
문제라 전부 `torch.where` 로 옮기고 하나도 빼지 않았다.  옮긴 분기 목록은
`update()` 주석에 번호를 붙여 뒀고, `autopilot_verify.py` 가 원본을 그대로
돌린 값과 대조한다.

--------------------------------------------------------------------------
빼먹으면 조용히 틀리는 곳
--------------------------------------------------------------------------
1. **하중 예산 순서**.  고도 보정이 g 를 먼저 가져가고 뱅크 한계가 나머지를
   받는다 (`n_turn = n_avail - n_climb`).  순서를 뒤집으면 기체가 고도 대신
   선회율을 지키게 되고, 원본 주석이 말하는 3,278 ft 손실이 돌아온다.
2. **안티와인드업이 자른 뒤에 되돌린다**.  원본은 `i = clip(i + e*dt)` 를 먼저
   하고, 스틱이 포화했으면 `i -= e*dt` 로 되돌린다.  자른 값에서 빼는 것이라
   "직전 값으로 복원" 과 **같지 않다**.  그대로 옮겨야 한다.
3. **스로틀 되돌림 조건이 `thr_raw != throttle`** 이다.  캡에 정확히 닿은
   경우(`thr_raw == cap`)는 포화로 치지 않는다.  `>=` 로 쓰면 달라진다.
4. **nz 부호**.  `AircraftState.nz` 는 수평비행에서 **+1** 이다 (백엔드가
   `accelerations/n-pilot-z-norm` 을 뒤집어 준다).  FLCS 에 넣는 값은 뒤집기
   **전** 값이다 -- 두 계층이 반대 부호를 쓴다.
5. **출력 부호**.  여기서 나오는 elevator/rudder 는 "+ = pull / right" 규약이고,
   `set_controls` 가 JSBSim 으로 넘기며 뒤집는다.  `BatchFLCS.from_stick()` 이
   그 변환이다.
6. **wrap_pi 는 파이썬 `%` 규약**.  `torch.remainder` 는 맞고 `torch.fmod` 는
   음수에서 틀린다.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

Tensor = torch.Tensor

# --- envelope.py 에서 그대로 --------------------------------------------------
H0_FT = 20000.0
ALT_MIN_FT, ALT_MAX_FT = 5000.0, 30000.0
V_MIN_KT, V_MAX_KT = 300.0, 650.0
THROTTLE_CAP = 1.00
N_RESERVE = 0.35
N_STRUCT = 9.0
FT = 0.3048
KT_TO_MS = 0.514444

_SPD0, _DSPD, _NSPD = 250.0, 50.0, 10
_ALT0, _DALT, _NALT = 5000.0, 5000.0, 6
# (고도 6) x (속도 10).  측정값이라 손대면 안 된다.
_N_MAX_TABLE = [
    [3.16, 4.08, 5.04, 6.09, 7.26, 8.50, 9.00, 9.00, 9.00, 9.00],   # 5,000
    [2.81, 3.66, 4.56, 5.56, 6.68, 7.86, 8.05, 8.04, 8.22, 9.00],   # 10,000
    [2.47, 3.26, 4.09, 5.04, 6.09, 7.20, 7.05, 6.96, 7.37, 8.45],   # 15,000
    [2.14, 2.86, 3.63, 4.52, 5.50, 6.30, 6.10, 5.92, 6.55, 7.54],   # 20,000
    [1.83, 2.48, 3.18, 4.01, 4.92, 5.40, 5.14, 4.96, 5.78, 6.66],   # 25,000
    [1.56, 2.12, 2.75, 3.50, 4.33, 4.55, 4.25, 4.29, 5.06, 5.82],   # 30,000
]


def wrap_pi(a: Tensor) -> Tensor:
    """원본 `wrap_pi` 와 같은 식.  `remainder` 여야 한다 (`fmod` 아님)."""
    return torch.remainder(a + math.pi, 2.0 * math.pi) - math.pi


@dataclass
class AutopilotGainsT:
    """원본 `AutopilotGains` 의 기본값 그대로.  왜 이 값인지는 원본 주석에 있다."""
    k_psi: float = 20.0
    k_psi_r: float = 0.6
    k_phi: float = 3.0
    k_p: float = 0.35
    k_h: float = 0.50
    k_hd: float = 0.045
    hdot_limit: float = 250.0
    k_nz: float = 0.30
    k_nzi: float = 0.60
    i_nz_limit: float = 2.5
    thr_bias: float = 0.45
    k_v: float = 0.10
    k_vi: float = 0.004
    i_v_limit: float = 60.0
    phi_ff_limit_deg: float = 84.0
    n_reserve: float = N_RESERVE
    n_climb_max: float = 1.20


@dataclass
class AutopilotOutputT:
    aileron: Tensor        # "+ = right", [-1, 1]
    elevator: Tensor       # "+ = pull",  [-1, 1]
    rudder: Tensor         # 항상 0
    throttle: Tensor       # [0, throttle_cap]
    phi_cmd: Tensor        # [rad]
    nz_cmd: Tensor         # [g]
    max_bank: Tensor       # [rad]


class NMaxTable:
    """`envelope.n_max` 의 배치판.  속도·고도 양축 clamp 후 이중선형, 9 g 로 물림.

    브레이크포인트가 등간격(속도 50 kt, 고도 5,000 ft)이라 searchsorted 없이
    인덱스 산술로 끝난다.  경계에서의 동작은 원본 `bisect_left` 와 일치한다
    (표 위 값에 정확히 걸리면 그 행/열 값을 그대로 낸다).
    """

    def __init__(self, device, dtype):
        self.tab = torch.tensor(_N_MAX_TABLE, device=device, dtype=dtype)
        #: NaN/inf 입력을 만난 횟수.  **장치 텐서다** -- 파이썬 int 로 세면
        #: `bool(...)`/`int(...)` 가 호스트 동기화라 **CUDA 그래프 캡처가 깨진다**
        #: (실제로 한 번 깨뜨렸다: `cudaErrorStreamCaptureInvalidated`).
        #: 제자리 덧셈만 하고 읽는 것은 그래프 **밖**에서 한다 (`nan_count()`).
        self._nan = torch.zeros((), device=device, dtype=torch.int64)

    def __call__(self, v_kt: Tensor, h_ft: Tensor) -> Tensor:
        """속도·고도로 표를 이중선형 보간.  **NaN 이 와도 안 죽는다.**

        🔴 **`torch.clamp` 는 NaN 을 통과시킨다.**  전에는 실수 공간에서 clamp 한 뒤
        `.long()` 으로 캐스트했는데, 그 캐스트가 NaN 을 **`INT64_MIN`** 으로 만든다
        (CPU·CUDA 둘 다).  그것이 `flat[base]` 에 들어가 커널이 죽었다:

            IndexKernel.cu:111  Assertion `-sizes[i] <= index && index < sizes[i]`

        2026-09-17 이터 225, 2026-09-18 이터 4,570 의 크래시가 **둘 다 이것**이다.
        `--retry` 가 자동 재개로 가려 주고 있었다.  `inf` 는 clamp 가 잡으므로
        **NaN 하나만이 유일한 경로**다.

        **고친 방법: clamp 를 정수에 건다.**  NaN -> `INT64_MIN` -> clamp -> 0 이라
        인덱스가 항상 표 안이다.  이 저장소의 형제 자리들(`obs._interp`,
        `combat._interp1`, `combat.TurnRateDynamics.n_max`, `f16_interp.bracket`,
        `propulsion`, `combat_plant.props`)은 전부 **정수를 만든 뒤 clamp** 해서
        원래 안전했다.  **여기만 순서가 반대였다.**

        ⚠ **인덱스를 살린다고 물리가 맞는 것은 아니다.**  `ts`/`ta` 가 NaN 이면 결과도
        NaN 이고, 그것은 그대로 흘러간다.  그래서 `self._nan` 에 세어 두고
        `nan_count()` 로 **읽어서 알린다** --
        관측(`_finite`)과 보상이 NaN 을 걸러 내기 때문에 **플랜트 안의 NaN 은 기존
        검사에 안 보인다.**  이 카운터가 유일한 눈이다.
        """
        fs = ((v_kt - _SPD0) / _DSPD).clamp(0.0, _NSPD - 1.0)
        fa = ((h_ft - _ALT0) / _DALT).clamp(0.0, _NALT - 1.0)
        # 🔴 **여기서 값을 읽으면 안 된다.**  이 함수는 CUDA 그래프 안에서 돈다 --
        # `bool(...)`/`int(...)` 는 호스트 동기화라 캡처를 무효화한다.  제자리로 더하고
        # 읽기는 `nan_count()` 가 그래프 밖에서 한다.
        self._nan.add_((~(torch.isfinite(fs) & torch.isfinite(fa))).sum())
        # 🔴 **캐스트 앞에서 NaN 을 없앤다.**  `clamp` 는 `inf` 는 잡지만 **NaN 은
        # 통과시키고**, 그 뒤 `.long()` 이 NaN 을 `INT64_MIN` 으로 만든다.
        # `nan_to_num` 이 그 한 자리를 막는다 -- `inf` 는 위 clamp 가 이미 잡았으므로
        # 표 끝 칸으로 제대로 간다 (그 거동을 바꾸면 안 된다).
        i = fs.floor().nan_to_num(nan=0.0).long().clamp(0, _NSPD - 2)
        j = fa.floor().nan_to_num(nan=0.0).long().clamp(0, _NALT - 2)
        # 보간 비율은 실수 그대로.  **NaN 이면 NaN 이 남고 그것이 의도다** --
        # 여기서 0 으로 덮으면 깨진 상태가 멀쩡한 값으로 둔갑한다.
        ts = fs - i
        ta = fa - j
        flat = self.tab.reshape(-1)
        base = j * _NSPD + i
        r0 = torch.lerp(flat[base], flat[base + 1], ts)
        r1 = torch.lerp(flat[base + _NSPD], flat[base + _NSPD + 1], ts)
        return torch.lerp(r0, r1, ta).clamp(max=N_STRUCT)

    def nan_count(self, reset: bool = False) -> int:
        """NaN/inf 입력을 만난 누적 횟수.  **그래프 밖에서만 불러라** (동기화한다).

        0 이 아니면 **물리 어딘가에서 상태가 깨졌다**는 뜻이다.  관측(`_finite`)과
        보상이 NaN 을 걸러 내기 때문에 **플랜트 안의 NaN 은 다른 검사에 안 보인다** --
        이 카운터가 유일한 눈이다.
        """
        n = int(self._nan.item())
        if reset:
            self._nan.zero_()
        return n


class BatchTargets:
    """`aircombat_gym/core/aircraft.py` 의 목표 갱신 규약을 그대로.

    델타 != 0  목표 = 현재 상태 + 델타 를 **매 결정마다 다시 뽑는다**.  그래서
               쥐고 있으면 rate 명령이 된다.
    델타 == 0  목표를 **얼린다**.  다시 뽑으면 오차가 0 이 되어 드리프트를
               못 잡는다 (원본 주석: 10 초에 400 -> 420 kt).
    """

    def __init__(self, batch: int, device="cpu", dtype=torch.float32,
                 h0_ft: float = H0_FT):
        z = torch.zeros(batch, device=device, dtype=dtype)
        self.psi_cmd = z.clone()
        self.v_cmd_kt = z + 400.0
        self.alt_cmd_ft = z + h0_ft
        self.h0_ft = h0_ft

    def reset(self, psi: Tensor, v_kt: Tensor, idx: Tensor | None = None,
              mask: Tensor | None = None, alt_ft: Tensor | None = None):
        """목표를 스폰 상태로 되돌린다.

            mask=(B,) bool   **그래프 안에서 쓸 수 있는 형태** (`torch.where`).
            idx=(n,) long    호스트 쪽 편의용.  둘 다 주면 mask 가 이긴다.
            alt_ft           없으면 `h0_ft`.  판마다 스폰 고도가 다르면 넣어라.
        """
        if mask is not None:
            self.psi_cmd.copy_(torch.where(mask, psi, self.psi_cmd))
            self.v_cmd_kt.copy_(torch.where(mask, v_kt, self.v_cmd_kt))
            if alt_ft is None:
                self.alt_cmd_ft.masked_fill_(mask, self.h0_ft)
            else:
                self.alt_cmd_ft.copy_(torch.where(mask, alt_ft,
                                                  self.alt_cmd_ft))
        elif idx is None:
            self.psi_cmd.copy_(psi)
            self.v_cmd_kt.copy_(v_kt)
            if alt_ft is None:
                self.alt_cmd_ft.fill_(self.h0_ft)
            else:
                self.alt_cmd_ft.copy_(alt_ft)
        else:
            # 씨앗은 mask 경로와 똑같이 (B,) 로 받는다.  (n,) 로 줘도 받아준다 --
            # 여기서 모양을 갈라 놓으면 호출부가 두 경로에서 다른 코드를 써야 한다.
            def _sel(v):
                return v[idx] if v.numel() == self.psi_cmd.numel() else v
            self.psi_cmd[idx] = _sel(psi)
            self.v_cmd_kt[idx] = _sel(v_kt)
            self.alt_cmd_ft[idx] = (self.h0_ft if alt_ft is None
                                    else _sel(alt_ft))

    def apply(self, d_heading_deg: Tensor, d_speed_kt: Tensor,
              d_alt_ft: Tensor | float, psi: Tensor, v_kt: Tensor,
              h_ft: Tensor) -> None:
        """`Aircraft.step` 의 앞부분.  0 인 축은 건드리지 않는다."""
        if torch.is_tensor(d_heading_deg):
            self.psi_cmd.copy_(torch.where(
                d_heading_deg != 0.0,
                wrap_pi(psi + d_heading_deg * (math.pi / 180.0)), self.psi_cmd))
        if torch.is_tensor(d_speed_kt):
            self.v_cmd_kt.copy_(torch.where(
                d_speed_kt != 0.0,
                (v_kt + d_speed_kt).clamp(V_MIN_KT, V_MAX_KT), self.v_cmd_kt))
        if torch.is_tensor(d_alt_ft):
            self.alt_cmd_ft.copy_(torch.where(
                d_alt_ft != 0.0,
                (h_ft + d_alt_ft).clamp(ALT_MIN_FT, ALT_MAX_FT),
                self.alt_cmd_ft))


class BatchAutopilot:
    """배치 B 대의 오토파일럿 내부 루프.  적분기 두 개가 상태다 -- 리셋하라.

    `aircombat_gym/core/aircraft.py` 의 `hold()` 와 같은 순서로 부른다:
    결정 한 번(20 Hz)당 substep 6 회, 매 substep 마다

        상태 읽기 -> update() -> set_controls -> 물리 한 스텝

    이다.  즉 오토파일럿이 보는 상태는 **직전 물리 스텝이 끝난 상태**다.

    ------------------------------------------------------------------------
    `nz` 는 **이번 서브스텝 값**을 쓴다 (`nz_lag=False`, 기본값 -- 2026-09-23)
    ------------------------------------------------------------------------
    오토파일럿이 보는 하중배수는 배선이 **같은 서브스텝에** 계산한 `n_pilot` 이다.
    한 프레임 더 미루면 틀린다.  2026-09-17 부터 09-23 까지는 미뤘다(`nz_lag=True`).

    **프레임 짝 (직접 잰 것)**.  원본 `Aircraft.hold()` 는 `run()` 전에 상태를
    읽으므로 서브스텝 m 의 오토파일럿이 받는 `s.nz` 는 **행 m-1 의**
    `accelerations/n-pilot-z-norm` 이다 (실측 차 정확히 0.0).  그 출력 u_m 은
    행 m 의 힘이 된다.  배선에서 u_m 을 만드는 것은 **상태가 S_{m-1} 인 서브스텝**
    이고 (`combat_plant._substep` 의 `ap_cmd` 한 프레임 지연 -- 출력이 다음
    서브스텝의 힘이 된다), 그 서브스텝이 방금 계산한 `n_pilot` 이 바로 행 m-1 의
    값이다 (`a_body` 가 직전 프레임 힘이라 `FGAuxiliary` 의 지연을 이미 품고 있다).
    **지연은 이미 한 번 들어가 있다.**  여기서 또 미루면 두 번이다.

    **대조 (`autopilot_verify.py --closed`)**.  원본 `Aircraft` 를 돌리며 JSBSim
    상태·오토파일럿 적분기·목표를 서브스텝마다 적어 두고, 그 상태를 배선에 통째로
    심은 뒤 서브스텝 몇 개를 자유로 돌려 원본의 다음 출력과 맞춘다 (첫 서브스텝은
    `_nz_prev` 를 원본에서 심으므로 둘 다 맞는다 -- 둘째부터가 시험이다):

                        둘째 서브스텝 엘리베이터 |차|    셋째
        nz_lag=True     2.76e-02  (스틱 전폭의 3 %)     2.96e-02
        nz_lag=False    2.34e-05                         2.30e-05

    **스펙트럼**.  600 kt / 20,000 ft 에서 +30 deg 를 20 초 물고 도는 지속선회의
    엘리베이터 위치(120 Hz, 앞 2 초 제외):

                        떨림       표준편차
        JSBSim          27.0 Hz    1.302 deg
        nz_lag=True     17.2 Hz    1.666 deg     <- 09-23 까지 학습이 난 기체
        nz_lag=False    26.9 Hz    1.287 deg

    09-17 의 기록("지연 없음 60 Hz / 지연 넣음 27.2 Hz, JSBSim 27.2 Hz")은 **지금
    코드에서 재현되지 않는다** -- 지연을 빼면 60 Hz 가 아니라 27 Hz 가 나온다.  그
    사이 플랜트가 여러 번 고쳐졌다 (코리올리 계수, 원심가속도, 질량표, 연료유량,
    관성계 속도 적분 -- `docs/학습환경_원본대조.md`).  그때의 60 Hz 를 무엇이
    만들었는지는 되짚지 않았다.

    `autopilot_verify.py` 의 개방 대조(원본이 본 `s.nz` 를 재생)도 `nz_lag=False`
    다 -- 이제 배선 기본값과 같다.
    """

    def __init__(self, batch: int, device="cpu", dtype=torch.float32,
                 h0_ft: float = H0_FT, gains: AutopilotGainsT | None = None,
                 throttle_cap: float = THROTTLE_CAP, nz_lag: bool = False):
        self.B = int(batch)
        self.device = torch.device(device)
        self.dtype = dtype
        self.h0_ft = float(h0_ft)
        self.g = gains or AutopilotGainsT()
        self.throttle_cap = float(throttle_cap)
        self.nz_lag = bool(nz_lag)
        z = torch.zeros(self.B, device=self.device, dtype=self.dtype)
        # 지속 상태 셋은 **한 덩어리로 잡고 이름별 뷰**로 쓴다 (`BatchFLCS._state`
        # 와 같은 구조).  배선의 상태 목록(`combat_plant._AP_STATE`)은 손으로 적은
        # 것이라 `_i_nz`/`_i_v` 둘만 올라 있는데, `guards.py` [1] 은 **저장소
        # 단위**로 덮였는지를 보므로 같은 storage 를 쓰는 `_nz_prev` 가 자동으로
        # 같이 덮인다.  CUDA 그래프 고정 버퍼에도 이미 묶여 있다는 뜻이다.
        self._state = torch.zeros(3, self.B, device=self.device,
                                  dtype=self.dtype)
        self._i_nz, self._i_v, self._nz_prev = self._state.unbind(0)
        self._nz_prev.fill_(1.0)          # 수평비행 = +1 g (스폰 상태)
        self._zero = z.clone()
        self.n_max = NMaxTable(self.device, self.dtype)
        self._phi_ff_lim = math.radians(self.g.phi_ff_limit_deg)
        # 고정 출력 버퍼 (CUDA 그래프용).  `update(..., into_buffer=True)` 일 때만 쓴다.
        self._out = AutopilotOutputT(
            aileron=z.clone(), elevator=z.clone(), rudder=self._zero,
            throttle=z.clone(), phi_cmd=z.clone(), nz_cmd=z.clone(),
            max_bank=z.clone())

    def reset(self, idx: Tensor | None = None,
              mask: Tensor | None = None) -> None:
        """적분기 두 개와 `nz` 지연 버퍼를 민다.

            mask=(B,) bool   **그래프 안에서 쓸 수 있는 형태.**  `masked_fill_`
                             만 쓰고 호스트 동기화를 안 한다.
            idx=(n,) long    호스트 쪽 편의용.
            둘 다 없음        전부.  둘 다 주면 mask 가 이긴다.

        `_nz_prev` 는 0 이 아니라 **+1** 로 민다.  스폰은 수평 트림이고
        `combat_plant.reset` 도 `n_pilot_z = -1` 로 심는다 (부호 반대 규약).
        0 으로 밀면 리셋 첫 프레임에 nz 오차가 1 g 튀어 엘리베이터가 한 번
        걷어차인다.
        """
        if mask is not None:
            self._i_nz.masked_fill_(mask, 0.0)
            self._i_v.masked_fill_(mask, 0.0)
            self._nz_prev.masked_fill_(mask, 1.0)
        elif idx is None:
            self._i_nz.zero_()
            self._i_v.zero_()
            self._nz_prev.fill_(1.0)
        else:
            self._i_nz[idx] = 0.0
            self._i_v[idx] = 0.0
            self._nz_prev[idx] = 1.0

    def state_dict(self):
        return {"i_nz": self._i_nz.clone(), "i_v": self._i_v.clone(),
                "nz_prev": self._nz_prev.clone()}

    def load_state_dict(self, d):
        self._i_nz.copy_(d["i_nz"])
        self._i_v.copy_(d["i_v"])
        # 옛 체크포인트 호환: 없으면 수평비행 값으로 둔다 (한 프레임이면 씻긴다).
        if "nz_prev" in d:
            self._nz_prev.copy_(d["nz_prev"])
        else:
            self._nz_prev.fill_(1.0)

    # -- 한 substep ----------------------------------------------------------

    def update(self, *, h_m: Tensor, v_ms: Tensor, h_dot_ms: Tensor,
               psi: Tensor, phi: Tensor, p: Tensor, r: Tensor, nz: Tensor,
               psi_cmd: Tensor, v_cmd_kt: Tensor, dt: float,
               alt_cmd_ft: Tensor | None = None,
               into_buffer: bool = False) -> AutopilotOutputT:
        """원본 `Autopilot.update` 와 1:1.

        상태 단위는 `AircraftState` 그대로 SI 다 (h [m], v [m/s], h_dot [m/s],
        각도 [rad]).  `nz` 는 **수평비행에서 +1** 인 쪽이다.

        `nz` 는 배선이 **이 서브스텝에** 계산한 값 그대로 쓴다 (클래스 머리말).
        `nz_lag=True` 는 09-23 전의 거동(한 프레임 더 미룸)을 재현할 때만 쓴다.

        옮긴 분기 (원본 순서대로, 하나도 안 뺐다):
          (1) alt_cmd 를 [5,000, 30,000] ft 로 자름 -- alt_cmd_ft 를 준 경우만
          (2) hdot_cmd 를 ±250 ft/s 로 자름
          (3) n_climb 을 [0, 1.20] g 로 자름
          (4) n_avail = max(1.05, n_max(V,h) - 0.35)
          (5) n_turn  = max(1.02, n_avail - n_climb)      <- 고도가 먼저
          (6) phi_cmd 를 ±max_bank 로 자름
          (7) aileron 을 ±1 로 자름
          (8) phi_ff = min(|phi|, 84 deg), cos 를 0.10 으로 바닥 침
          (9) nz_cmd 를 [-1, n_avail] 로 자름
         (10) i_nz 를 ±2.5 로 자름
         (11) |u| > 1 이면 적분 되돌리고 스틱을 ±1 로 자름 (안티와인드업)
         (12) v_cmd 를 [300, 650] kt 로 자름
         (13) i_v 를 ±60 으로 자름
         (14) 스로틀을 [0, cap] 으로 자름
         (15) 잘렸으면 적분 되돌림
        """
        g = self.g
        h_ft = h_m * (1.0 / FT)
        v_kt = v_ms * (1.0 / KT_TO_MS)
        hdot_ft = h_dot_ms * (1.0 / FT)

        # (1)
        if alt_cmd_ft is None:
            alt_cmd = torch.full_like(h_ft, self.h0_ft)
        else:
            alt_cmd = alt_cmd_ft.clamp(ALT_MIN_FT, ALT_MAX_FT)

        # --- 하중 예산: 고도가 먼저, 선회는 나머지 -------------------------
        h_err_ft = alt_cmd - h_ft
        hdot_cmd = (g.k_h * h_err_ft).clamp(-g.hdot_limit, g.hdot_limit)   # (2)
        hdot_gap = hdot_cmd - hdot_ft
        n_climb = (g.k_hd * hdot_gap).clamp(0.0, g.n_climb_max)            # (3)
        n_avail = (self.n_max(v_kt, h_ft) - g.n_reserve).clamp_min(1.05)   # (4)
        n_turn = (n_avail - n_climb).clamp_min(1.02)                       # (5)
        mb = torch.acos(1.0 / n_turn)

        # --- 기수 -> 목표 뱅크 -> 에일러론 ---------------------------------
        psi_err = wrap_pi(psi_cmd - psi)
        phi_cmd = torch.clamp(g.k_psi * psi_err - g.k_psi_r * r, -mb, mb)  # (6)
        aileron = (g.k_phi * wrap_pi(phi_cmd - phi)
                   - g.k_p * p).clamp(-1.0, 1.0)                           # (7)

        # --- 고도 -> Nz -> 엘리베이터 --------------------------------------
        phi_ff = phi.abs().clamp(max=self._phi_ff_lim)                     # (8)
        nz_turn = 1.0 / torch.cos(phi_ff).clamp_min(0.10)
        # (9) 원본 `_clip` 은 하한을 먼저 본다.  n_avail >= 1.05 라 두 경계가
        # 겹치지 않으므로 clamp_min -> minimum 순서로 같은 결과가 된다.
        nz_cmd = torch.minimum((nz_turn + g.k_hd * hdot_gap).clamp_min(-1.0),
                               n_avail)

        # 이 서브스텝의 nz 를 그대로 쓴다 (머리말).  `nz_lag=True` 면 09-23 전의
        # 거동 -- 한 프레임 더 미뤄 JSBSim 보다 떨림이 느리고(17 Hz) 크다.
        nz_used = self._nz_prev if self.nz_lag else nz
        err = nz_cmd - nz_used
        e_dt = err * dt
        i_nz = (self._i_nz + e_dt).clamp_(-g.i_nz_limit, g.i_nz_limit)     # (10)
        u = g.k_nz * err + g.k_nzi * i_nz
        sat = u.abs() > 1.0                                                # (11)
        # 되돌림은 **자른 값에서** 뺀다 (원본과 같게).  "직전 값 복원" 이 아니다.
        self._i_nz.copy_(torch.where(sat, i_nz - e_dt, i_nz))
        elevator = torch.where(sat, u.clamp(-1.0, 1.0), u)

        # --- 속도 -> 스로틀 -------------------------------------------------
        v_cmd = v_cmd_kt.clamp(V_MIN_KT, V_MAX_KT)                         # (12)
        v_err = v_cmd - v_kt
        ve_dt = v_err * dt
        i_v = (self._i_v + ve_dt).clamp_(-g.i_v_limit, g.i_v_limit)        # (13)
        thr_raw = g.thr_bias + g.k_v * v_err + g.k_vi * i_v
        throttle = thr_raw.clamp(0.0, self.throttle_cap)                   # (14)
        # 조건이 `!=` 다.  캡에 정확히 닿은 경우는 포화로 안 친다.
        self._i_v.copy_(torch.where(thr_raw != throttle, i_v - ve_dt, i_v))  # (15)

        # 지연 버퍼 갱신은 **맨 마지막**.  `err` 는 이미 위에서 떴다.  제자리
        # 복사라 주소가 안 바뀐다 (`guards.py` [4], `combat_verify` [8]).
        if self.nz_lag:
            self._nz_prev.copy_(nz)

        if not into_buffer:
            return AutopilotOutputT(aileron=aileron, elevator=elevator,
                                    rudder=self._zero, throttle=throttle,
                                    phi_cmd=phi_cmd, nz_cmd=nz_cmd,
                                    max_bank=mb)
        o = self._out
        o.aileron.copy_(aileron)
        o.elevator.copy_(elevator)
        o.throttle.copy_(throttle)
        o.phi_cmd.copy_(phi_cmd)
        o.nz_cmd.copy_(nz_cmd)
        o.max_bank.copy_(mb)
        return o
