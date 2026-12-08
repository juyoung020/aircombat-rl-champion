"""관측 v3 (389 칸)의 torch 배치판.  `student/my_observation_v3.py` 와 **수치가 같다**.

`gpu/obs_v2.py` 의 `BatchState` 를 **상속**한다 -- 앞 343 칸은 v2 코드가 그대로 만들고
(`_more` 훅으로 뒤에 46 칸을 붙인다), 여기는 새 누적만 든다.  계약·CUDA 그래프 규약은
v2 와 같다 (지속 상태는 제자리 갱신, 리셋은 마스크, 상수는 생성자, `STATE` 에 전부 등록).

    obs = BatchState(B, dt=0.05, t_max=200.0, device="cuda")
    v = obs(S)                         # (B, 389) float32
    obs.note_action(a)

학습은 융합 커널(`gpu/fused_obs.py`, `bs.version == 3` 이면 v3 커널)을 쓰고, 이 파일은
그 정답지 겸 검증 경로다 (`gpu/obs_v3_verify.py`).

채널 배치·눈금·상수는 **CPU 판에서 가져온다** (`my_observation_v3`).  포락선 표는
`aircombat_gym.core.envelope` 에서 읽기만 한다.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import torch

_HERE = Path(__file__).resolve().parent
if str(_HERE.parent) not in sys.path:
    sys.path.insert(0, str(_HERE.parent))

from aircombat_gym.core import envelope as ENV             # noqa: E402

import my_observation_v3 as M                               # noqa: E402
from gpu import obs_v2 as G2                                # noqa: E402
from gpu.obs_v2 import DEG, _clip, _mv, _wrap180                  # noqa: E402

DIM = M.DIM
NAMES = M.NAMES
VERSION = M.VERSION
FT = M.FT_M

#: 포락선 표 (읽기만).  `envelope.n_max` 의 격자 그대로.
SPD_PTS = tuple(float(x) for x in ENV._SPD_PTS)
ALT_PTS = tuple(float(x) for x in ENV._ALT_PTS)
NMAX_ROWS = tuple(tuple(float(x) for x in ENV.N_MAX_TABLE[a]) for a in ALT_PTS)


def n_max(v_kt, h_ft, spd, alt, tbl):
    """`envelope.n_max` 의 배치판 -- 같은 규칙 (표 밖은 가장자리, `bisect_left`, 식 순서도).

    `spd` (10,) · `alt` (6,) · `tbl` (6, 10) 은 호출자가 생성자에서 만든 상수 텐서다.
    """
    x = v_kt.clamp(SPD_PTS[0], SPD_PTS[-1])
    i = torch.searchsorted(spd, x.contiguous()).clamp(1, len(SPD_PTS) - 1)
    t = (x - spd[i - 1]) / (spd[i] - spd[i - 1])
    h = h_ft.clamp(ALT_PTS[0], ALT_PTS[-1])
    j = torch.searchsorted(alt, h.contiguous()).clamp(1, len(ALT_PTS) - 1)

    def row(jj):
        y0, y1 = tbl[jj, i - 1], tbl[jj, i]
        return y0 + (y1 - y0) * t

    lo, hi = row(j - 1), row(j)
    h0, h1 = alt[j - 1], alt[j]
    return (lo + (hi - lo) * (h - h0) / (h1 - h0)).clamp(max=ENV.N_STRUCT)


class BatchState(G2.BatchState):
    """B 개 판의 389 칸.  `my_observation_v3.State` 와 채널 순서·값이 같다."""

    dim = DIM
    names = NAMES
    version = VERSION
    #: 고도 칸 방식 (`my_observation_v3.State.alt_linear`).  판 8 은 True (`gpu/obs_v8.py`).
    alt_linear = False

    STATE = G2.BatchState.STATE + ("clock", "lmem", "lmem_w", "los_turn", "prev_az",
                                   "opp_hist", "prev_phi", "prev_p", "prev_s", "v0")

    def __init__(self, n: int, dt: float = 0.05, t_max: float = 200.0,
                 device="cpu", dtype=torch.float32, hist_dtype=None):
        super().__init__(n, dt=dt, t_max=t_max, device=device, dtype=dtype,
                         hist_dtype=hist_dtype)
        f = dict(device=self.device, dtype=dtype)
        # --- 상수 ---
        self._spd = torch.tensor(SPD_PTS, **f)
        self._alt = torch.tensor(ALT_PTS, **f)
        self._tbl = torch.tensor(NMAX_ROWS, **f)
        self._lmem_a = torch.tensor([1.0 - math.exp(-self.dt / t) for t in M.LMEM_TAUS_S], **f)
        self._los_e = math.exp(-self.dt / M.LOS_TURN_TAU_S)
        self._clk_den = math.log1p(M.CLOCK_MAX_S / M.CLOCK_T0_S)
        # --- 지속 상태 (CPU `State.reset` 과 같은 뜻) ---
        z = lambda *s: torch.zeros(*s, **f)                     # noqa: E731
        self.clock = z(self.n, 4)
        self.lmem = z(self.n, len(M.LMEM_SIGNALS), len(M.LMEM_TAUS_S))
        self.lmem_w = z(self.n, len(M.LMEM_TAUS_S))
        self.los_turn = z(self.n, 2)
        self.prev_az = z(self.n)
        self.opp_hist = z(self.n, M.OPP_HIST_LEN, 2)
        self.prev_phi = z(self.n)
        self.prev_p = z(self.n)
        self.prev_s = z(self.n)
        self.v0 = z(self.n, 2)
        # 출력 버퍼는 389 폭 (v2 생성자가 만든 343 폭을 생성자 안에서 한 번 갈아 끼운다)
        self._out = torch.zeros(self.n, DIM, device=self.device, dtype=torch.float32)

    # -- 리셋 ---------------------------------------------------------------

    def reset(self, mask=None) -> None:
        super().reset(mask)
        m = self._all if mask is None else G2._as_bool(mask, self.device, self.n)
        keep = (~m).to(self.dtype)
        k1, k2, k3 = keep, keep[:, None], keep[:, None, None]
        self.clock.mul_(k2)
        self.lmem.mul_(k3)
        self.lmem_w.mul_(k2)
        self.los_turn.mul_(k2)
        self.prev_az.mul_(k1)
        self.opp_hist.mul_(k3)
        self.prev_phi.mul_(k1)
        self.prev_p.mul_(k1)
        self.prev_s.mul_(k1)
        self.v0.mul_(k2)

    # -- 누적 ---------------------------------------------------------------

    def _mb_deg(self, v_kt, h_ft):
        """오토파일럿 뱅크 한계 [deg] (CPU `max_bank_deg`)."""
        n = n_max(v_kt, h_ft, self._spd, self._alt, self._tbl)
        n_turn = (n - ENV.N_RESERVE).clamp(min=1.05).clamp(min=1.02)
        return torch.acos(1.0 / n_turn) * DEG

    def _turn_rate(self, v_kt, h_ft):
        """지금 낼 수 있는 선회율 [deg/s] (CPU `turn_rate_deg_s`)."""
        n = (n_max(v_kt, h_ft, self._spd, self._alt, self._tbl) - ENV.N_RESERVE).clamp(min=1.05)
        return DEG * (M.G_MS2 * torch.sqrt(n * n - 1.0) / (v_kt.clamp(min=1.0) * M.KT_MS))

    def _nz(self, g):
        """(B, 2) 하중배수 nz [g] -- v2 G 미터와 같은 식 (지금 `acc` 로)."""
        f = _mv(g["nrm"], self.acc - self._g_ned) / M.G_MS2
        return -f[..., 2]

    def _accumulate(self, g) -> None:
        first = self.first.clone()
        super()._accumulate(g)
        run = ~first
        dt = self.dt
        dp = g["dp"]
        az = torch.atan2(dp[:, 1], dp[:, 0]) * DEG
        phi = g["prot"][:, 0] * DEG
        # 판 첫 스텝의 속도
        spd = torch.stack((g["speed_own"], g["speed_opp"]), dim=-1)
        torch.where(first[:, None], spd, self.v0, out=self.v0)
        # 교착 시계
        ev = torch.stack((g["in_wez_own"], g["in_wez_opp"], self.hit[:, 0] > 0.0,
                          self.hit[:, 1] > 0.0), dim=-1)
        nc = torch.where(ev, torch.zeros_like(self.clock), self.clock + dt)
        torch.where(run[:, None], nc, self.clock, out=self.clock)
        # 긴 기억 (편향 보정)
        x = self._lmem_signals(g)                                    # (B, 4)
        nl = self.lmem + self._lmem_a * (x.unsqueeze(-1) - self.lmem)
        torch.where(run[:, None, None], nl, self.lmem, out=self.lmem)
        nw = self.lmem_w + self._lmem_a * (1.0 - self.lmem_w)
        torch.where(run[:, None], nw, self.lmem_w, out=self.lmem_w)
        # 시선 누적 회전
        d = _wrap180(az - self.prev_az)
        e = self._los_e
        nt = torch.stack((self.los_turn[:, 0] * e + d, self.los_turn[:, 1] * e + d.abs()), dim=-1)
        torch.where(run[:, None], nt, self.los_turn, out=self.los_turn)
        # 상대 행동 추정 -- 칸 0 = t-2 스텝의 실효 명령
        p = _wrap180(phi - self.prev_phi) / dt
        s = self._thrust_est(g)
        h_ft = -g["pp"][:, 2] / FT
        mb = self._mb_deg(g["speed_opp"] / M.KT_MS, h_ft)
        b = (phi + M.EST_T1_S * p + M.EST_T2_S2 * (p - self.prev_p) / dt) / mb
        ok = self.steps >= 2                                          # v2 가 방금 셌다
        one, zero = torch.ones_like(b), torch.zeros_like(b)

        def snap(v, thr):
            return torch.where(v > thr, one, torch.where(v < -thr, -one, zero))

        est = torch.stack((snap(b, M.EST_BANK_THR), snap(self.prev_s, M.EST_ACC_THR)), dim=-1)
        est = torch.where(ok[:, None], est, torch.zeros_like(est))
        new = torch.cat((est.unsqueeze(1), self.opp_hist[:, :-1]), dim=1)
        torch.where(run[:, None, None], new, self.opp_hist, out=self.opp_hist)
        torch.where(run, p, self.prev_p, out=self.prev_p)
        torch.where(run, s, self.prev_s, out=self.prev_s)
        self.prev_phi.copy_(phi)
        self.prev_az.copy_(az)

    def _thrust_est(self, g):
        """상대 추력 - 항력 추정 [m/s^2] (CPU `State._thrust_est`)."""
        v = g["pv"]
        spd = v.norm(dim=-1)
        sc = spd.clamp(min=1.0)
        a = (v * self.acc[:, 1]).sum(-1) / sc + M.G_MS2 * (-v[:, 2]) / sc
        x = (spd / M.KT_MS / 100.0).clamp(min=1.0)
        nz = self._nz(g)[:, 1]
        return a + M.EST_K_IND * nz * nz / (x * x) + M.EST_A0

    def _lmem_signals(self, g):
        """(B, 4) 거리 [m] · 내 ATA [deg] · 상대 ATA [deg] · 거리 변화율 [m/s]."""
        ata = torch.atan2(g["ata_s"], g["ata_c"]) * DEG
        ata_opp = 180.0 - torch.atan2(g["aa_s"], g["aa_c"]) * DEG
        return torch.stack((g["r"], ata, ata_opp, g["range_rate"]), dim=-1)

    # -- 새 46 칸 -------------------------------------------------------------

    def _more(self, g) -> tuple:
        out = []
        # --- A. 결판 ---
        left = (self.t_max - self.steps.to(self.dtype) * self.dt).clamp(min=0.0)
        hp_own = _clip(1.0 - self.dmg[:, 1], 0.0, 1.0)
        hp_opp = _clip(1.0 - self.dmg[:, 0], 0.0, 1.0)
        for trk, hp in ((self.track[:, 0], hp_opp), (self.track[:, 1], hp_own)):
            need = (M.TRACK_LOCK_S - trk).clamp(min=0.0) + hp / M.FLAT_DAMAGE
            out.append(torch.tanh((left - need) / M.KILL_REF_S))
        clk = (torch.log1p(self.clock / M.CLOCK_T0_S) / self._clk_den).clamp(max=1.0)
        out += [clk[:, 0], clk[:, 1], clk[:, 2], clk[:, 3]]
        w = self.lmem_w                                               # (B, 2)
        live = w > 0.0
        m = self.lmem / torch.where(live, w, torch.ones_like(w))[:, None, :]   # (B, 4, 2)
        codes = (G2._range_code(m[:, 0]),
                 1.0 - m[:, 1] / 90.0, 1.0 - m[:, 2] / 90.0,
                 torch.tanh(m[:, 3] / M.V2.CLOSURE_REF_MS))
        for c in codes:
            c = torch.where(live, c, torch.zeros_like(c))
            out += [c[:, 0], c[:, 1]]
        out += [torch.tanh(self.los_turn[:, 0] / M.LOS_TURN_REF_DEG),
                torch.tanh(self.los_turn[:, 1] / M.LOS_TURN_REF_DEG)]
        out += self._point(g)
        # --- B. 고도 벌점 대비 ---
        v_kt = torch.stack((g["speed_own"], g["speed_opp"]), dim=-1) / M.KT_MS   # (B, 2)
        h_ft = torch.stack((-g["op"][:, 2], -g["pp"][:, 2]), dim=-1) / FT
        ap = (((h_ft - M.ALT_LIN_LO_FT) / M.ALT_LIN_SPAN_FT).clamp(0.0, 1.0) if self.alt_linear
              else torch.tanh((h_ft - M.ALT_PENALTY_FT) / M.ALT_PEN_REF_FT))
        lm = torch.tanh((n_max(v_kt, h_ft, self._spd, self._alt, self._tbl) - self._nz(g))
                        / M.LIFT_REF_G)
        sm = torch.tanh((v_kt - M.V_MIN_KT) / M.SPD_MARGIN_REF_KT)
        out += [ap[:, 0], ap[:, 1], lm[:, 0], lm[:, 1], sm[:, 0], sm[:, 1]]
        new = torch.stack(out, dim=1)
        # --- C. 상대 행동 추정 / D. 판 시작 ---
        span = M.V_HI_MS - M.V_LO_MS
        init = _clip(2.0 * (self.v0 - M.V_LO_MS) / span - 1.0)
        return (new, self.opp_hist.reshape(self.n, -1), init)

    def _point(self, g) -> list:
        """선회 싸움 (CPU `State._point`)."""
        dp, dv = g["dp"], g["dv"]
        rh2 = (dp[:, 0] * dp[:, 0] + dp[:, 1] * dp[:, 1]).clamp(min=1.0)
        w_los = (dp[:, 0] * dv[:, 1] - dp[:, 1] * dv[:, 0]) / rh2 * DEG
        aim = dp + dv * (g["r"] / M.V2.MUZZLE_MS)[:, None]
        out = []
        for k, (sgn_aim, lead) in enumerate(((1.0, g["lead_own"]), (-1.0, g["lead_opp"]))):
            rot = g["orot"] if k == 0 else g["prot"]
            spd = g["speed_own"] if k == 0 else g["speed_opp"]
            h = -(g["op"] if k == 0 else g["pp"])[:, 2] / FT
            c, s = torch.cos(rot[:, 2]), torch.sin(rot[:, 2])
            side = sgn_aim * (-s * aim[:, 0] + c * aim[:, 1])
            sgn = torch.where(side >= 0.0, torch.ones_like(side), -torch.ones_like(side))
            closure = self._turn_rate(spd / M.KT_MS, h) - sgn * w_los
            a = lead - M.WEZ_CONE_DEG
            tp = torch.tanh(a / (closure * M.POINT_REF_S))
            code = torch.where(closure > 0.0, tp, torch.ones_like(tp))
            out.append(torch.where(a > 0.0, code, torch.zeros_like(code)))
        return out
