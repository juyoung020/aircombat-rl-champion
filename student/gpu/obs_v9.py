"""배치 관측 판 9 (`my_observation_v9` 의 배치판) -- 94 칸.  설계는 `docs/관측_판9_설계.md`.

CPU 판과 같은 짜임이다: **판 8 관측 (389 칸) 을 안에서 그대로 돌리고** 그 값과 엔진 상태로 94 칸을 모은다.

    bs = BatchState(B, device="cuda")          # 판 8 의 BatchState 그대로 (융합 커널 `fused_obs.FusedObs(bs)` 도 그대로 붙는다)
    bs.snap()                                  # 판 8 갱신 **전** -- 상대 명령 추정이 읽을 직전 값을 떠 둔다
    x = bs(S)            # 또는 FusedObs(bs)(S, done=...)   -> (B, 389)
    bs.post(S)                                 # 판 8 갱신 **뒤** -- 자르기 전 상대 명령 추정을 이력에 민다
    o = bs.compose(S, x, pqr, nv, health, track, t_rem)        # (B, 94)

`S` 는 그 좌석 시점 (B, 2, 9) = 나 · 상대 x (x 동, y 북, 고도, phi, theta, psi, vx 동, vy 북, vz 위).
`pqr` · `nv` (B, 2, 3) 는 그 좌석 시점의 몸체 각속도 [rad/s] · 하중배수 (nx, ny, nz -- 수평 비행 nz = +1),
`health` · `track` (B, 2), `t_rem` (B,) 은 39 채널의 체력 · 조준 유지 시간 [s] · 남은 시간 [s] 이다.

잘린 판의 부트스트랩 관측은 `snap()` 뒤 · `post()` 전에 `compose(S_final, x_term, ..., cmd=bs.cmd_candidate(S_final))`.

모듈의 `DIM` 은 94 (스택 폭), `BatchState.dim` 은 안의 판 8 폭 389 (융합 커널이 쓰는 폭) 다.
대조: `gpu/obs_v9_verify.py` (CPU `State` 대 배치판, torch · 융합 커널).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import torch

_HERE = Path(__file__).resolve().parent
if str(_HERE.parent) not in sys.path:
    sys.path.insert(0, str(_HERE.parent))

import my_observation_v8 as M8                               # noqa: E402
import my_observation_v9 as M9                               # noqa: E402
from gpu import obs_v8 as G8                                 # noqa: E402
from gpu.obs_v2 import DEG, _as_bool, _wrap180               # noqa: E402

M = M9                         # `GpuVec` 의 검사가 `OM.M.FIRST_ZERO_IDX` 를 읽는다
DIM = M9.DIM
NAMES = M9.NAMES
PRIV_DIM = M9.PRIV_DIM
VERSION = G8.VERSION            # 안의 계산 경로는 판 3 커널 (`fused_obs` 가 `bs.version` 으로 고른다)
CORE_DIM = M8.DIM               # 389

_I8 = {n: i for i, n in enumerate(M8.NAMES)}
_I9 = {n: i for i, n in enumerate(NAMES)}

#: 판 8 칸을 그대로 옮기는 칸 (판 9 이름 -> 판 8 이름)
COPY = {
    "range": "range", "range_rate": "range_rate",
    "los_x": "los@hdg_x", "los_y": "los@hdg_y", "los_z": "los@hdg_z",
    "lead_offset": "v1_lead_offset", "energy_diff": "energy_diff",
    "own_speed": "own_speed", "opp_speed": "opp_speed",
    "own_alpha": "alpha_own", "own_beta": "beta_own", "opp_alpha": "alpha_opp", "opp_beta": "beta_opp",
    "since_wez_own": "since_wez_own", "since_wez_opp": "since_wez_opp",
    "t_point_own": "t_point_own", "t_point_opp": "t_point_opp", "t_cpa": "t_cpa", "d_cpa": "d_cpa",
    "pred2_dist": "pred2_dist", "pred2_x": "pred2_hdg_x", "pred2_y": "pred2_hdg_y",
    "in_his_circle": "v1_in_his_circle", "he_in_my_circle": "v1_he_in_my_circle",
    "circle_bearing": "v1_circle_bearing", "circle_ahead": "v1_circle_ahead",
    "lift_align": "lift_align", "lift_side": "lift_side",
    "cmd_heading_err": "cmd_heading_err", "cmd_speed_err": "cmd_speed_err",
    "mem2_opp_nz": "mem2_opp_nz", "mem2_opp_turn": "mem2_opp_turn",
    "mem2_ata_rate_own": "mem2_ata_rate_own", "mem2_ata_rate_opp": "mem2_ata_rate_opp",
    "mem2_los_rate": "mem2_los_rate_right", "mem2_ps_own": "mem2_ps_own", "mem2_ps_opp": "mem2_ps_opp",
    "lmem8_range": "lmem8_range", "lmem30_range": "lmem30_range", "lmem30_range_rate": "lmem30_range_rate",
    "lmem8_ata_own": "lmem8_ata_own", "lmem30_ata_own": "lmem30_ata_own",
    "lmem8_ata_opp": "lmem8_ata_opp", "lmem30_ata_opp": "lmem30_ata_opp",
    "los_turn_net": "los_turn_net", "los_turn_abs": "los_turn_abs",
}
#: 엔진 값 (각속도 · 하중배수 · 체력 · 조준 시간 · 시계) 에서 나오는 칸.  끝난 판의 부트스트랩 관측에서는 엔진이
#: 이미 새 판 값으로 덮었으므로 `GpuVec` 이 직전 관측의 값으로 채운다 (한 스텝 묵은 값, 판 8 의 뒤 칸과 같은 처리).
TRUTH = tuple(f"{w}_{k}" for w in ("own", "opp") for k in ("p", "q", "turn_rate", "ny", "nz", "ps")) + (
    "hp_own", "hp_opp", "track_own", "track_opp", "t_remaining")
TRUTH_IDX = tuple(_I9[n] for n in TRUTH)
_HIST0 = _I8["act_t-1_hdg"]


class BatchState(G8.BatchState):
    """B 개 판의 판 9 관측.  호출 (`bs(S)`) 은 판 8 의 389 칸을 내고, 94 칸은 `compose` 가 만든다 (머리말)."""

    STATE = G8.BatchState.STATE + ("opp_cmd",)

    def __init__(self, n: int, dt: float = 0.05, t_max: float = 200.0,
                 device="cpu", dtype=torch.float32, hist_dtype=None):
        super().__init__(n, dt=dt, t_max=t_max, device=device, dtype=dtype, hist_dtype=hist_dtype)
        f = dict(device=self.device, dtype=dtype)
        #: 상대 명령 추정 (행 0 = t-2 스텝): [명령 뱅크 / 최대 뱅크, 추력 - 항력 m/s^2] -- 자르기 전 값
        self.opp_cmd = torch.zeros(self.n, M9.V3.OPP_HIST_LEN, 2, **f)
        # `snap()` 이 떠 두는 판 8 갱신 전 값
        self._s_phi = torch.zeros(self.n, **f)
        self._s_p = torch.zeros(self.n, **f)
        self._s_s = torch.zeros(self.n, **f)
        self._s_steps = torch.zeros(self.n, device=self.device, dtype=torch.int64)
        self._src = torch.tensor([_I8[v] for v in COPY.values()], device=self.device)
        self._dst = torch.tensor([_I9[k] for k in COPY], device=self.device)
        self._comp = tuple(n for n in NAMES if n not in COPY)
        self._cdst = torch.tensor([_I9[k] for k in self._comp], device=self.device)
        self._act_k = torch.tensor([M9.V2.HIST_HDG_REF_DEG / M9.ACT_HDG_REF_DEG,
                                    M9.V2.HIST_SPD_REF_KT / M9.ACT_SPD_REF_KT], **f)
        self._ux = torch.tensor([1.0, 0.0, 0.0], **f)
        self._o9 = torch.zeros(self.n, DIM, device=self.device, dtype=torch.float32)

    def reset(self, mask=None) -> None:
        super().reset(mask)
        m = self._all if mask is None else _as_bool(mask, self.device, self.n)
        self.opp_cmd.mul_((~m).to(self.dtype)[:, None, None])

    # -- 상대 명령 추정 (자르기 전) -------------------------------------------------

    def snap(self) -> None:
        """판 8 갱신 전에 한 번 -- 상대 롤각 · 롤 각속도 · 추력 추정 · 스텝 수의 직전 값."""
        self._s_phi.copy_(self.prev_phi)
        self._s_p.copy_(self.prev_p)
        self._s_s.copy_(self.prev_s)
        self._s_steps.copy_(self.steps)

    def cmd_candidate(self, S) -> torch.Tensor:
        """`snap()` 한 값과 지금 상태 `S` 로, 이번 스텝 추정을 맨 앞에 민 이력 (B, 10, 2).  상태는 안 바꾼다.

        `my_observation_v3.State._accumulate3` 의 `b` 와 `_prev_s` 다 (CPU `my_observation_v9._Core`)."""
        S = S.reshape(self.n, 2, 9).to(self.dtype)
        o = S[:, 1]
        phi = o[:, 3] * DEG
        p = _wrap180(phi - self._s_phi) / self.dt
        spd = torch.sqrt(o[:, 6] * o[:, 6] + o[:, 7] * o[:, 7] + o[:, 8] * o[:, 8])
        mb = self._mb_deg(spd / M9.KT_MS, o[:, 2] / M9.FT_M)
        b = (phi + M9.V3.EST_T1_S * p + M9.V3.EST_T2_S2 * (p - self._s_p) / self.dt) / mb
        est = torch.stack((b, self._s_s), dim=-1)
        est = torch.where((self._s_steps >= 1)[:, None], est, torch.zeros_like(est))
        return torch.cat((est.unsqueeze(1), self.opp_cmd[:, :-1]), dim=1)

    def post(self, S) -> None:
        """판 8 갱신 뒤에 한 번 -- 이력을 민다.  이번 호출이 판의 첫 스텝이었으면 (리셋 · 위치 점프) 0."""
        new = self.cmd_candidate(S)
        first = (self.steps == 0)[:, None, None]
        self.opp_cmd.copy_(torch.where(first, torch.zeros_like(new), new))

    # -- 94 칸 --------------------------------------------------------------------

    def compose(self, S, x, pqr, nv, health, track, t_rem, cmd=None, out=None) -> torch.Tensor:
        """판 8 의 389 칸 `x` 와 그 좌석 시점의 엔진 값 -> (B, 94) float32 (고정 버퍼, `out` 을 주면 거기에)."""
        dt = self.dtype
        S = S.reshape(self.n, 2, 9).to(dt)
        x = x[:, :CORE_DIM].to(dt)
        pqr, nv = pqr.to(dt), nv.to(dt)
        cmd = self.opp_cmd if cmd is None else cmd
        phi, th, psi = S[..., 3], S[..., 4], S[..., 5]                 # (B, 2)
        vn, ve, vd = S[..., 7], S[..., 6], -S[..., 8]
        h_ft = S[..., 2] / M9.FT_M
        v: dict[str, torch.Tensor] = {}

        # --- 기하 (NED) ---
        dp = torch.stack((S[:, 1, 1] - S[:, 0, 1], S[:, 1, 0] - S[:, 0, 0], -(S[:, 1, 2] - S[:, 0, 2])), -1)
        dv = torch.stack((vn[:, 1] - vn[:, 0], ve[:, 1] - ve[:, 0], vd[:, 1] - vd[:, 0]), -1)
        r2 = (dp * dp).sum(-1)
        r = torch.sqrt(r2)
        good = r > 1e-6
        r = torch.where(good, r, torch.full_like(r, 1e-6))
        u = torch.where(good[:, None], dp / r[:, None], self._ux.expand_as(dp))
        om = torch.linalg.cross(dp, dv) / (r * r).clamp(min=1e-6)[:, None]
        ch = torch.sqrt(u[:, 0] * u[:, 0] + u[:, 1] * u[:, 1]).clamp(min=1e-3)
        v["los_rate_az"] = torch.tanh(om[:, 2] / M9.LOS_RATE_REF)
        v["los_rate_el"] = torch.tanh(-(om[:, 0] * u[:, 1] - om[:, 1] * u[:, 0]) / ch / M9.LOS_RATE_REF)
        dpsi = psi[:, 1] - psi[:, 0]
        v["opp_hdg_cos"], v["opp_hdg_sin"] = torch.cos(dpsi), torch.sin(dpsi)
        cps, sps = torch.cos(psi), torch.sin(psi)
        v["me_from_opp_x"] = -(cps[:, 1] * u[:, 0] + sps[:, 1] * u[:, 1])
        v["me_from_opp_y"] = -(-sps[:, 1] * u[:, 0] + cps[:, 1] * u[:, 1])

        # --- 원뿔 여유 (환경 기수벡터, 조준점 기준 리드각) ---
        sth, cth = torch.sin(th), torch.cos(th)
        aim = dp + dv * (r / M9.V2.MUZZLE_MS)[:, None]
        nose = torch.stack((cps, sps, -sth), -1)                       # (B, 2, 3)

        def lead(a, n):
            na, nn = a.norm(dim=-1), n.norm(dim=-1)
            c = ((a * n).sum(-1) / (na * nn).clamp(min=1e-12)).clamp(-1.0, 1.0)
            c = torch.where((na < 1e-6) | (nn < 1e-6), torch.ones_like(c), c)
            return torch.acos(c) * DEG

        v["cone_own"] = ((M9.WEZ_CONE_DEG - lead(aim, nose[:, 0])) / M9.CONE_REF_DEG).clamp(-1.0, 1.0)
        v["cone_opp"] = ((M9.WEZ_CONE_DEG - lead(-aim, nose[:, 1])) / M9.CONE_REF_DEG).clamp(-1.0, 1.0)

        # --- 나 · 상대 (엔진의 실제 각속도 · 하중배수) ---
        sph, cph = torch.sin(phi), torch.cos(phi)
        spd = torch.sqrt(vn * vn + ve * ve + vd * vd).clamp(min=1.0)
        sgn = torch.where(cth >= 0.0, torch.ones_like(cth), -torch.ones_like(cth))
        psidot = (pqr[..., 1] * sph + pqr[..., 2] * cph) / cth.abs().clamp(min=0.05) * sgn
        ub = cth * cps * vn + cth * sps * ve - sth * vd
        vb = (sph * sth * cps - cph * sps) * vn + (sph * sth * sps + cph * cps) * ve + sph * cth * vd
        wb = (cph * sth * cps + sph * sps) * vn + (cph * sth * sps - sph * cps) * ve + cph * cth * vd
        fv = (nv[..., 0] * ub + nv[..., 1] * vb - nv[..., 2] * wb) / spd
        kin = {
            "alt": (h_ft - M9.ALT_CENTER_FT) / M9.ALT_BAND_FT,
            "climb": S[..., 8] / M9.CLIMB_REF_MS,
            "roll_sin": sph, "roll_cos": cph, "pitch": sth,
            "p": torch.tanh(pqr[..., 0] / M9.P_REF), "q": pqr[..., 1] / M9.Q_REF,
            "turn_rate": torch.tanh(psidot / M9.TURN_REF),
            "ny": nv[..., 1] / M9.NY_REF, "nz": nv[..., 2] / M9.NZ_REF,
            "ps": torch.tanh(spd * fv / M9.PS_REF_MS),
            "turn_max": self._turn_rate(spd / M9.KT_MS, h_ft) / M9.TURN_MAX_REF_DPS,
        }
        for k, t in kin.items():
            v[f"own_{k}"], v[f"opp_{k}"] = t[:, 0], t[:, 1]

        # --- 무기 · 판정 ---
        health, track = health.to(dt), track.to(dt)
        v["hp_own"], v["hp_opp"] = health[:, 0], health[:, 1]
        tt = torch.tanh(track)
        v["track_own"], v["track_opp"] = tt[:, 0], tt[:, 1]
        v["t_remaining"] = t_rem.to(dt) / M9.T_REF_S

        # --- 내 명령 ---
        e_hdg = x[:, _I8["cmd_heading_err"]] * M9.V2.CMD_HDG_REF_DEG
        mb = self._mb_deg(torch.sqrt(vn[:, 0] ** 2 + ve[:, 0] ** 2 + vd[:, 0] ** 2) / M9.KT_MS, h_ft[:, 0])
        v["cmd_bank"] = (M9.K_PSI * e_hdg / mb).clamp(-1.0, 1.0)
        act = (x[:, _HIST0:_HIST0 + 2 * M9.V2.HIST_LEN].reshape(self.n, M9.V2.HIST_LEN, 2)
               * self._act_k).clamp(-1.0, 1.0)
        v["act1_hdg"], v["act1_spd"] = act[:, 0, 0], act[:, 0, 1]
        v["act2_hdg"], v["act2_spd"] = act[:, 1, 0], act[:, 1, 1]
        am = act.mean(1)
        v["act_mean_hdg"], v["act_mean_spd"] = am[:, 0], am[:, 1]

        # --- 상대 명령 추정 ---
        ob = cmd[..., 0].clamp(-1.0, 1.0)
        ot = torch.tanh(cmd[..., 1] / M9.OPP_THRUST_REF)
        v["opp_cmd_bank"], v["opp_cmd_thrust"] = ob[:, 0], ot[:, 0]
        v["opp_cmd_bank_mean"], v["opp_cmd_thrust_mean"] = ob.mean(1), ot.mean(1)

        o = self._o9 if out is None else out
        o.index_copy_(1, self._dst, x.index_select(1, self._src).to(torch.float32))
        o.index_copy_(1, self._cdst, torch.stack([v[k] for k in self._comp], 1).to(torch.float32))
        torch.nan_to_num(o, nan=0.0, posinf=1.0, neginf=-1.0, out=o)
        return o.clamp_(-1.5, 1.5)
