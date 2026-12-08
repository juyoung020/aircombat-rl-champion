"""관측 v2 (343 채널)의 torch 배치판.  `student/my_observation_v2.py` 와 **수치가 같다**.

`gpu/obs.py`(v1) 와 같은 계약이다 -- 쓰는 쪽(`gpu/vec.py`)은 모듈만 바꿔 끼운다.

    S          (B, 2, 9)  축 2 = [내 기체, 상대], 축 9 = 서버 패킷 순서
               [x, y, h, phi, theta, psi, vx, vy, vz]

    obs = BatchState(B, dt=0.05, t_max=200.0, device="cuda")
    obs.reset()                        # 전부 새 판
    v = obs(S)                         # (B, 343) float32 -- 한 스텝에 한 번만
    obs.note_action(a)                 # (B,) 행동 인덱스.  obs() 다음, 물리 전에
    obs.reset(done)                    # 끝난 판만 이력을 비운다

채널 배치·눈금·좌표계는 **CPU 판에서 가져온다** (`my_observation_v2.LAYOUT` 등).
숫자를 두 군데 적지 않는다 -- v1 은 상수를 옮겨 적고 `assert_in_sync` 로 묶었는데,
v2 는 옮겨 적을 것 자체를 없앴다.

## CUDA 그래프 -- `gpu/obs.py` 와 같은 세 규약

1. 지속 상태는 **제자리로만** 갱신한다 (`copy_` / `mul_` / `out=`).  `STATE` 에 전부
   올린다 (`gpu/vec._mirror` 가 이 목록으로 거울을 맞추고, `gpu/obs_v2_verify.py`
   가 `data_ptr()` 불변을 본다 -- `guards` [1] · [4] 규약).
2. 리셋은 **마스크**로만.  `.any()` / `.item()` / 불리언 인덱싱 없음.
3. 상수 텐서는 **생성자에서** 만든다.

v2 자체의 각속도는 **이웃한 두 회전행렬의 상대 회전**이라 값이 자라지 않는다 --
float32 로 충분하다.  다만 A 블록(v1 전술 21 칸)은 **v1 의 `BatchState` 를 안에 들고
그대로 돌린다** (CPU 판이 v1 `State` 를 들고 도는 것과 짝).  그쪽 선회율은 v1 처럼 기수
이력을 float64 로 든다 (`gpu/obs.py` 의 `hist_dtype`).  안의 v1 지속 상태는 `v1_<이름>`
별칭으로 `STATE` 에 올라가 있어 거울(`gpu/vec._mirror`)이 같이 맞춘다.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import torch

_HERE = Path(__file__).resolve().parent
if str(_HERE.parent) not in sys.path:
    sys.path.insert(0, str(_HERE.parent))

import my_observation_v2 as M                               # noqa: E402
from gpu import obs as G1                                   # noqa: E402

DIM = M.DIM
NAMES = M.NAMES
VERSION = M.VERSION
KT = 0.514444
DEG = 180.0 / math.pi

#: 행동 격자.  `gpu/obs.py` 와 같다 (인덱스 `a // 3` 이 기수, `a % 3` 이 속도).
DELTA_HEADING_DEG, DELTA_SPEED_KT = G1.DELTA_HEADING_DEG, G1.DELTA_SPEED_KT
N_HEADING, N_SPEED = G1.N_HEADING, G1.N_SPEED


# ---------------------------------------------------------------- 작은 함수들

def _as_bool(mask, device, n):
    return torch.as_tensor(mask, device=device, dtype=torch.bool).reshape(n)


def _clip(x, lo: float = -1.0, hi: float = 1.0):
    """CPU `_clip`.  **비유한값은 0** 이다."""
    return torch.where(torch.isfinite(x), x.clamp(lo, hi), torch.zeros_like(x))


def _finite(x):
    return torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)


def _wrap180(x):
    return torch.remainder(x + 180.0, 360.0) - 180.0


def _cross(a, b):
    return torch.stack((a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1],
                        a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
                        a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]), dim=-1)


def _mv(m, v):
    """(..., 3, 3) @ (..., 3) -> (..., 3)."""
    return (m * v.unsqueeze(-2)).sum(-1)


def rot_n2b(phi, theta, psi):
    """NED -> body (..., 3, 3).  CPU `rot_n2b` 와 같은 원소식."""
    cr, sr = torch.cos(phi), torch.sin(phi)
    cp, sp = torch.cos(theta), torch.sin(theta)
    cy, sy = torch.cos(psi), torch.sin(psi)
    r0 = torch.stack((cy * cp, sy * cp, -sp), dim=-1)
    r1 = torch.stack((cy * sp * sr - sy * cr, sy * sp * sr + cy * cr, cp * sr), dim=-1)
    r2 = torch.stack((cy * sp * cr + sy * sr, sy * sp * cr - cy * sr, cp * cr), dim=-1)
    return torch.stack((r0, r1, r2), dim=-2)


def heading_frame(psi):
    """내 기수 수평 좌표계 (..., 3, 3)."""
    c, s = torch.cos(psi), torch.sin(psi)
    z = torch.zeros_like(c)
    o = torch.ones_like(c)
    return torch.stack((torch.stack((c, s, z), -1), torch.stack((-s, c, z), -1),
                        torch.stack((z, z, o), -1)), dim=-2)


def dir_frame(x, down, north, east, eye):
    """CPU `dir_frame` 의 배치판 (분기 없음).  x (..., 3) -> (..., 3, 3)."""
    n = x.norm(dim=-1, keepdim=True)
    ok = n[..., 0] >= 1e-8
    xn = x / n.clamp(min=1e-30)

    def proj(ref):
        return ref - (xn * ref).sum(-1, keepdim=True) * xn

    z_d, z_n, z_e = proj(down), proj(north), proj(east)
    use_d = z_d.norm(dim=-1) >= 1e-6
    use_n = z_n.norm(dim=-1) >= 1e-6
    z = torch.where(use_d.unsqueeze(-1), z_d,
                    torch.where(use_n.unsqueeze(-1), z_n, z_e))
    z = z / z.norm(dim=-1, keepdim=True).clamp(min=1e-30)
    y = _cross(z, xn)
    y = y / y.norm(dim=-1, keepdim=True).clamp(min=1e-30)
    z = _cross(xn, y)
    f = torch.stack((xn, y, z), dim=-2)
    return torch.where(ok[..., None, None], f, eye)


def log_so3(rd):
    """CPU `log_so3` 의 배치판.  (..., 3, 3) -> (..., 3)."""
    a = 0.5 * torch.stack((rd[..., 2, 1] - rd[..., 1, 2],
                           rd[..., 0, 2] - rd[..., 2, 0],
                           rd[..., 1, 0] - rd[..., 0, 1]), dim=-1)
    s = a.norm(dim=-1)
    c = 0.5 * ((rd[..., 0, 0] + rd[..., 1, 1] + rd[..., 2, 2]) - 1.0)
    th = torch.atan2(s, c)
    k = torch.where(s > 1e-6, th / s.clamp(min=1e-30), 1.0 + th * th / 6.0)
    return a * k.unsqueeze(-1)


def _angle_cs(d, n):
    """CPU `_angle_cs` -- (cos, sin).  0 벡터면 (1, 0), 비유한이면 0."""
    rd, rn = d.norm(dim=-1), n.norm(dim=-1)
    c = _clip((d * n).sum(-1) / (rd * rn))
    s = _clip(_cross(d, n).norm(dim=-1) / (rd * rn))
    deg = (rd < 1e-6) | (rn < 1e-6)
    return (torch.where(deg, torch.ones_like(c), c),
            torch.where(deg, torch.zeros_like(s), s))


def _range_code(r):
    """CPU `_range_code`."""
    return 2.0 / (1.0 + r / M.R_REF_M) - 1.0


def _unit_pair(a, b):
    """CPU `_unit_pair` -- (a/h, b/h), 길이 0 이면 (0, 1)."""
    h = torch.hypot(a, b)
    tiny = h < 1e-12
    hc = h.clamp(min=1e-30)
    return (torch.where(tiny, torch.zeros_like(a), a / hc),
            torch.where(tiny, torch.ones_like(b), b / hc))


# ---------------------------------------------------------------- 본체

class BatchState:
    """B 개 판의 343 채널.  `my_observation_v2.State` 와 채널 순서·값이 같다."""

    dim = DIM
    names = NAMES
    version = VERSION

    #: `data_ptr()` 이 불변이어야 하는 지속 상태 (그래프 · `gpu/vec._mirror`).
    #: 뒤에 안의 v1 상태가 `v1_<이름>` 으로 붙는다 (`__init__` 끝).
    STATE = ("dmg", "track", "hit", "steps", "first", "prev_pos", "has_pos", "now",
             "cmd", "has_cmd", "alt_cmd", "new_episode", "prev_rot", "prev_vel",
             "rate", "acc", "hist", "mem", "_out") + tuple(f"v1_{k}" for k in G1.BatchState.STATE)

    def __init__(self, n: int, dt: float = 0.05, t_max: float = 200.0,
                 device="cpu", dtype=torch.float32, hist_dtype=None):
        """`hist_dtype` 은 v1 과 인자 모양을 맞추려고 받기만 한다 (안의 v1 은 기본값
        float64 기수 이력을 쓴다 -- 머리말)."""
        self.n = int(n)
        self.dt = float(dt)
        self.t_max = float(t_max)
        self.device = torch.device(device)
        self.dtype = dtype
        f = dict(device=self.device, dtype=dtype)
        # --- 상수 (생성자에서만) ---
        self._hgrid = torch.tensor(DELTA_HEADING_DEG, **f)
        self._sgrid = torch.tensor(DELTA_SPEED_KT, **f)
        self._hscale = torch.tensor((M.HIST_HDG_REF_DEG, M.HIST_SPD_REF_KT), **f)
        self._all = torch.ones(self.n, device=self.device, dtype=torch.bool)
        self._down = torch.tensor((0.0, 0.0, 1.0), **f)
        self._north = torch.tensor((1.0, 0.0, 0.0), **f)
        self._east = torch.tensor((0.0, 1.0, 0.0), **f)
        self._eye = torch.eye(3, **f)
        self._ux = torch.tensor((1.0, 0.0, 0.0), **f)
        nf = len(M.FRAMES)
        self._idx = torch.tensor([(v * nf + fr) * 3 + c for v, fr, c in M.LAYOUT],
                                 device=self.device, dtype=torch.int64)
        self._idx2 = torch.tensor([(v * nf + fr) * 3 + c for v, fr, c in M.LAYOUT2],
                                  device=self.device, dtype=torch.int64)
        self._v1idx = torch.tensor(M.V1_IDX, device=self.device, dtype=torch.int64)
        self._g_ned = torch.tensor((0.0, 0.0, M.G_MS2), **f)
        self._gref = torch.tensor((M.G_REF_X, M.G_REF_Y, M.G_REF_Z), **f)
        self._gsign = torch.tensor((1.0, 1.0, -1.0), **f)
        self._mem_a = torch.tensor([1.0 - math.exp(-self.dt / t) for t in M.MEM_TAUS_S], **f)
        self._mem_ref = torch.tensor([r for _s, r in M.MEM_SIGNALS], **f)
        kinds = [M.KIND_SCALE[M.VECTORS[v][1]] for v, _f, _c in M.LAYOUT]
        self._vscale = torch.tensor([k[0] for k in kinds], **f)
        self._vsquash = torch.tensor([k[1] for k in kinds], device=self.device,
                                     dtype=torch.bool)

        z = lambda *s: torch.zeros(*s, **f)                     # noqa: E731
        self.dmg = z(self.n, 2)        # [상대에게 넣은, 내가 받은]  (v1 과 같다)
        self.track = z(self.n, 2)      # [own, opp]
        self.hit = z(self.n, 2)        # 이번 스텝에 피해가 들어갔나 [준, 받은]
        self.alt_cmd = z(self.n)       # 내 오토파일럿 고도 목표 [m] = 판 첫 고도
        self.steps = torch.zeros(self.n, device=self.device, dtype=torch.int64)
        self.first = torch.ones(self.n, device=self.device, dtype=torch.bool)
        self.prev_pos = z(self.n, 3)
        self.has_pos = torch.zeros(self.n, device=self.device, dtype=torch.bool)
        self.now = z(self.n, 2)        # (기수 도, 속도 kt)
        self.cmd = z(self.n, 2)        # 오토파일럿 목표
        self.has_cmd = torch.zeros(self.n, device=self.device, dtype=torch.bool)
        self.new_episode = torch.zeros(self.n, device=self.device, dtype=torch.bool)
        self.prev_rot = z(self.n, 2, 3, 3)   # 직전 NED -> body (나, 상대)
        self.prev_vel = z(self.n, 2, 3)      # 직전 NED 속도
        self.rate = z(self.n, 2, 3)          # body 각속도 [rad/s]
        self.acc = z(self.n, 2, 3)           # NED 가속도 [m/s^2]
        self.hist = z(self.n, M.HIST_LEN, 2)  # (기수 델타, 속도 델타), 0 = 최근
        self.mem = z(self.n, len(M.MEM_SIGNALS), len(M.MEM_TAUS_S))   # 기억 블록
        self._out = torch.zeros(self.n, DIM, device=self.device, dtype=torch.float32)
        # A 블록 -- v1 을 안에서 그대로 돌린다.  지속 상태는 별칭으로 `STATE` 에 올린다
        # (같은 텐서 객체라 제자리 갱신이 그대로 보인다).
        #
        # 🔴 **안의 v1 은 늘 float64 다.**  v1 의 float32 판은 조준각 변화율·상대 가감속
        # (한 스텝 차분 / 0.05 초)에서 7e-4 까지 벌어졌다 (`obs_v2_verify` float32 대조) --
        # `acos` 로 낸 각의 float32 오차를 차분이 20 배로 키운다.  입력 S 는 float32
        # 패킷이라 float64 로 올려도 값이 그대로이고, 판 65,472 개의 원소별 연산이라
        # float64 비용은 커널 실행 대기에 묻힌다.  출력(`_out`)은 어차피 float32 다.
        self._v1 = G1.BatchState(self.n, dt=self.dt, t_max=self.t_max,
                                 device=self.device, dtype=torch.float64)
        for k in G1.BatchState.STATE:
            setattr(self, f"v1_{k}", getattr(self._v1, k))

    # -- 리셋 ---------------------------------------------------------------

    def reset(self, mask=None) -> None:
        """`mask` 인 판만 이력을 비운다.  None 이면 전부.  CPU `State.reset` 과 같은 것."""
        m = self._all if mask is None else _as_bool(mask, self.device, self.n)
        keep = (~m).to(self.dtype)
        k2 = keep[:, None]
        self.dmg.mul_(k2)
        self.track.mul_(k2)
        self.hit.mul_(k2)
        self.alt_cmd.mul_(keep)
        self.steps.masked_fill_(m, 0)
        self.first.logical_or_(m)
        self.prev_pos.mul_(k2)
        self.has_pos.logical_and_(~m)
        self.now.mul_(k2)
        self.cmd.mul_(k2)
        self.has_cmd.logical_and_(~m)
        self.prev_rot.mul_(keep[:, None, None, None])
        self.prev_vel.mul_(keep[:, None, None])
        self.rate.mul_(keep[:, None, None])
        self.acc.mul_(keep[:, None, None])
        self.hist.mul_(keep[:, None, None])
        self.mem.mul_(keep[:, None, None])
        self._v1.reset(m)

    # -- 행동 ---------------------------------------------------------------

    def note_action(self, action, mask=None) -> None:
        """오토파일럿 목표 추적(v1 과 같다) + 행동 이력 한 칸 밀기.

        `__call__` **다음**, 물리를 밀기 **전에** 한 번.  `mask` 가 False 인 판은
        안 건드린다.  그래프 안에서는 `action` 이 고정 디바이스 텐서여야 한다.
        """
        a = torch.as_tensor(action, device=self.device,
                            dtype=torch.int64).reshape(self.n).clamp(min=0)
        dh = self._hgrid[torch.remainder(torch.div(a, N_SPEED, rounding_mode="floor"), N_HEADING)]
        dv = self._sgrid[torch.remainder(a, N_SPEED)]
        self.note_deltas(dh, dv, mask)

    def note_deltas(self, dh, dv, mask=None) -> None:
        """`note_action` 의 몸통 -- 기수 [deg] · 속도 [kt] 변화량을 그대로 받는다 (연속 행동, 2026-11-20)."""
        dh = dh.to(self.cmd.dtype).reshape(self.n)
        dv = dv.to(self.cmd.dtype).reshape(self.n)
        psi, v = self.now[:, 0], self.now[:, 1]
        base = torch.where(self.has_cmd[:, None], self.cmd, self.now)
        cpsi = torch.where(dh != 0.0, _wrap180(psi + dh), base[:, 0])
        cv = torch.where(dv != 0.0, (v + dv).clamp(M.V_MIN_KT, M.V_MAX_KT), base[:, 1])
        m = self._all if mask is None else _as_bool(mask, self.device, self.n)
        torch.where(m[:, None], torch.stack((cpsi, cv), dim=-1), self.cmd, out=self.cmd)
        self.has_cmd.logical_or_(m)
        # 한 칸 민다.  `cat` 이 새 텐서라 아래 `out=self.hist` 와 겹치지 않는다.
        new = torch.cat((torch.stack((dh, dv), dim=-1).unsqueeze(1),
                         self.hist[:, :-1]), dim=1)
        torch.where(m[:, None, None], new, self.hist, out=self.hist)
        self._v1.note_deltas(dh, dv, mask=m)

    # -- 기하 ---------------------------------------------------------------

    def _plane(self, S):
        """(B,2,9) -> 위치 NED, 자세 rad, 속도 NED 각 (B,2,3)."""
        pos = _finite(torch.stack((S[..., 1], S[..., 0], -S[..., 2]), dim=-1))
        rot = _finite(S[..., 3:6])
        vel = _finite(torch.stack((S[..., 7], S[..., 6], -S[..., 8]), dim=-1))
        return pos, rot, vel

    def _geometry(self, pos, rot, vel) -> dict:
        op, pp = pos[:, 0], pos[:, 1]
        orot, prot = rot[:, 0], rot[:, 1]
        ov, pv = vel[:, 0], vel[:, 1]
        dp, dv = pp - op, pv - ov
        r0 = dp.norm(dim=-1)
        bad = ~(r0 > 1e-6) | ~torch.isfinite(r0)
        r = torch.where(bad, torch.full_like(r0, 1e-6), r0)
        ux = self._ux.expand_as(dp)
        u = torch.where(bad[:, None], ux, dp / r0.clamp(min=1e-30)[:, None])
        u = torch.where(torch.isfinite(u), u, ux)
        nrm = rot_n2b(rot[..., 0], rot[..., 1], rot[..., 2])          # (B,2,3,3)
        n_own, n_opp = nrm[:, 0], nrm[:, 1]

        # --- 무기 모델 (환경 기수벡터) --------------------------------------
        nose = torch.stack((torch.cos(rot[..., 2]), torch.sin(rot[..., 2]),
                            -torch.sin(rot[..., 1])), dim=-1)          # (B,2,3)
        tof = r / M.MUZZLE_MS
        aim = dp + dv * tof[:, None]
        in_band = (r >= M.WEZ_R_MIN_M) & (r <= M.WEZ_R_MAX_M)
        lead_own = torch.acos(_angle_cs(aim, nose[:, 0])[0]) * DEG
        lead_opp = torch.acos(_angle_cs(-aim, nose[:, 1])[0]) * DEG
        n_lift = rot_n2b(orot[:, 0], torch.atan(torch.sin(orot[:, 1])), orot[:, 2])

        def flow(n, v):
            vb = _mv(n, v)
            return (torch.atan2(vb[:, 2], vb[:, 0]) * DEG,
                    torch.atan2(vb[:, 1], torch.hypot(vb[:, 0], vb[:, 2])) * DEG)

        f_own = dir_frame(ov, self._down, self._north, self._east, self._eye)
        f_opp = dir_frame(pv, self._down, self._north, self._east, self._eye)
        f_los = dir_frame(u, self._down, self._north, self._east, self._eye)

        def vbank(f, n):
            yv = _mv(f, n[:, 1])
            return _unit_pair(yv[:, 2], yv[:, 1])

        e_own = -op[:, 2] + (ov * ov).sum(-1) / (2.0 * M.G_MS2)
        e_opp = -pp[:, 2] + (pv * pv).sum(-1) / (2.0 * M.G_MS2)
        ata_c, ata_s = _angle_cs(u, nose[:, 0])
        aa_c, aa_s = _angle_cs(u, nose[:, 1])
        return dict(
            op=op, pp=pp, dp=dp, dv=dv,
            ov=ov, pv=pv, orot=orot, prot=prot, u=u, r=r, nrm=nrm,
            n_own=n_own, n_opp=n_opp, vel=vel,
            f_own=f_own, f_opp=f_opp, f_los=f_los,
            in_band=in_band, lead_own=lead_own, lead_opp=lead_opp,
            in_wez_own=in_band & (lead_own <= M.WEZ_CONE_DEG),
            in_wez_opp=in_band & (lead_opp <= M.WEZ_CONE_DEG),
            ata_c=ata_c, ata_s=ata_s, aa_c=aa_c, aa_s=aa_s,
            lift_b=_mv(n_lift, u).clamp(-1.0, 1.0),
            range_rate=(dp * dv).sum(-1) / r,
            los_rate_b=_mv(n_own, _cross(dp, dv) / (r * r).clamp(min=1e-6)[:, None]),
            los_b=_mv(n_own, u),
            flow_own=flow(n_own, ov), flow_opp=flow(n_opp, pv),
            vbank_own=vbank(f_own, n_own), vbank_opp=vbank(f_opp, n_opp),
            speed_own=ov.norm(dim=-1), speed_opp=pv.norm(dim=-1),
            e_diff=e_own - e_opp,
        )

    # -- 누적 ---------------------------------------------------------------

    def _accumulate(self, g) -> None:
        """CPU `State._accumulate`.  판의 첫 호출은 직전 자세·속도만 심는다."""
        first = self.first
        run = ~first
        dt = self.dt

        inw = torch.stack((g["in_wez_own"], g["in_wez_opp"]), dim=-1) & run[:, None]
        nt = torch.where(inw, self.track + dt, torch.zeros_like(self.track))
        hit = inw & (nt >= M.TRACK_LOCK_S)
        add = torch.where(hit, torch.full_like(self.dmg, M.FLAT_DAMAGE * dt),
                          torch.zeros_like(self.dmg))
        nd = (self.dmg + add).clamp(max=1.0)
        torch.where(run[:, None], nd, self.dmg, out=self.dmg)
        torch.where(run[:, None], nt, self.track, out=self.track)
        torch.where(run[:, None], hit.to(self.dtype), self.hit, out=self.hit)
        torch.where(first, -g["op"][:, 2], self.alt_cmd, out=self.alt_cmd)

        # body 각속도 = log(R_prev^T R_now) / dt, R = body -> NED = n^T
        rd = self.prev_rot @ g["nrm"].transpose(-1, -2)
        w = log_so3(rd) / dt
        a = (g["vel"] - self.prev_vel) / dt
        r3 = run[:, None, None]
        torch.where(r3, w, torch.zeros_like(w), out=self.rate)
        torch.where(r3, a, torch.zeros_like(a), out=self.acc)
        self.prev_rot.copy_(g["nrm"])
        self.prev_vel.copy_(g["vel"])
        # 기억 블록 -- 이번 스텝 값으로 한 번 민다.  판 첫 호출은 그대로 (= 0)
        x = self._mem_signals(g)                                    # (B, 9)
        new = self.mem + self._mem_a * (x.unsqueeze(-1) - self.mem)
        torch.where(run[:, None, None], new, self.mem, out=self.mem)

        self.steps.add_(run.to(torch.int64))
        self.first.fill_(False)

    # -- 343 채널 ------------------------------------------------------------

    def _vector(self, g) -> torch.Tensor:
        s = []
        span = M.V_HI_MS - M.V_LO_MS
        s.append(_clip(2.0 * (g["speed_own"] - M.V_LO_MS) / span - 1.0))
        s.append(_clip(2.0 * (g["speed_opp"] - M.V_LO_MS) / span - 1.0))
        s.append(_range_code(g["r"]))
        s.append(torch.tanh(g["range_rate"] / M.CLOSURE_REF_MS))
        s += [g["ata_s"], g["ata_c"], g["aa_s"], g["aa_c"]]
        b = g["los_b"]
        s += list(_unit_pair(b[:, 1], b[:, 0]))
        s += [_clip(-b[:, 2]), torch.hypot(b[:, 0], b[:, 1])]
        for a_deg, b_deg in (g["flow_own"], g["flow_opp"]):
            s += [torch.tanh(a_deg / M.ALPHA_REF_DEG), torch.tanh(b_deg / M.BETA_REF_DEG)]
        for rot in (g["orot"], g["prot"]):
            s += [torch.sin(rot[:, 0]), torch.cos(rot[:, 0]),
                  torch.sin(rot[:, 1]), torch.cos(rot[:, 1])]
        s += list(g["vbank_own"]) + list(g["vbank_opp"])
        s.append(torch.tanh(g["e_diff"] / M.ENERGY_REF_M))
        hp_own = _clip(1.0 - self.dmg[:, 1], 0.0, 1.0)
        hp_opp = _clip(1.0 - self.dmg[:, 0], 0.0, 1.0)
        s += [hp_own, hp_opp, hp_own - hp_opp]
        s += [_clip(self.track[:, 0] / M.TRACK_LOCK_S, 0.0, 1.0),
              _clip(self.track[:, 1] / M.TRACK_LOCK_S, 0.0, 1.0)]
        minus1 = torch.full_like(g["r"], -1.0)
        for lead in (g["lead_own"], g["lead_opp"]):
            s.append(torch.where(g["in_band"],
                                 _clip((M.WEZ_CONE_DEG - lead) / M.WEZ_CONE_DEG), minus1))
        left = (self.t_max - self.steps.to(self.dtype) * self.dt).clamp(min=0.0)
        s.append(_clip(1.0 - torch.exp(-left / M.TIME_TAU_S), 0.0, 1.0))
        yaw = g["orot"][:, 2] * DEG
        zero = torch.zeros_like(yaw)
        c0 = _clip(_wrap180(self.cmd[:, 0] - yaw) / M.CMD_HDG_REF_DEG)
        c1 = _clip((self.cmd[:, 1] - g["speed_own"] / KT) / M.CMD_SPD_REF_KT)
        s += [torch.where(self.has_cmd, c0, zero), torch.where(self.has_cmd, c1, zero)]
        y_b, z_b = g["lift_b"][:, 1], g["lift_b"][:, 2]
        h_b = torch.hypot(y_b, z_b) + M.LIFT_EPS
        s += [-z_b / h_b, y_b / h_b]
        scal = torch.stack(s, dim=1)

        # --- 벡터 블록: 좌표계 (B,6,3,3) x 벡터 (B,9,3) -> 골라서 눈금 ---------
        frames = torch.stack((heading_frame(g["orot"][:, 2]), g["n_own"], g["n_opp"],
                              g["f_own"], g["f_opp"], g["f_los"]), dim=1)
        nt = g["nrm"].transpose(-1, -2)                               # body -> NED
        rate_ned = _mv(nt, self.rate)                                 # (B,2,3)
        vecs = torch.stack((self._down.expand_as(g["u"]), g["u"], g["ov"], g["pv"],
                            g["pv"] - g["ov"], rate_ned[:, 0], rate_ned[:, 1],
                            self.acc[:, 0], self.acc[:, 1]), dim=1)   # (B,9,3)
        comp = torch.einsum("bfij,bvj->bvfi", frames, vecs).reshape(self.n, -1)
        x = comp.index_select(1, self._idx) / self._vscale
        vec = torch.where(self._vsquash, torch.tanh(x), x)

        hist = (self.hist / self._hscale).reshape(self.n, -1)
        v1 = g["v1"].index_select(1, self._v1idx).to(self.dtype)

        att = torch.stack((g["n_own"][:, 0], -g["n_own"][:, 2],
                           g["n_opp"][:, 0], -g["n_opp"][:, 2]), dim=1)   # (B,4,3)
        comp2 = torch.einsum("bfij,bvj->bvfi", frames, att).reshape(self.n, -1)
        attv = comp2.index_select(1, self._idx2)

        out = self._out
        mem = torch.tanh(self.mem / self._mem_ref[:, None]).reshape(self.n, -1)
        out.copy_(torch.cat((scal, vec, hist, v1, self._tact(g), self._phys(g), attv, mem)
                            + self._more(g), dim=1))
        torch.nan_to_num(out, nan=0.0, posinf=1.0, neginf=-1.0, out=out)
        return out.clamp_(-1.0, 1.0)

    def _more(self, g) -> tuple:
        """343 칸 뒤에 붙일 블록 (v2 는 없다 -- 관측 v3 `gpu/obs_v3.py` 가 덮어쓴다)."""
        return ()

    def _mem_signals(self, g) -> torch.Tensor:
        """CPU `State.mem_signals` -- (B, 9), 눈금 전 단위."""
        f = _mv(g["nrm"], self.acc - self._g_ned) / M.G_MS2                # (B,2,3)
        vel = g["vel"]
        ps = -vel[..., 2] + (vel * self.acc).sum(-1) / M.G_MS2              # (B,2)
        v1 = self._v1
        lr = g["los_rate_b"]
        return torch.stack((v1.opp_turn.to(self.dtype), -f[:, 1, 2],
                            v1.ata_rate[:, 0].to(self.dtype),
                            v1.ata_rate[:, 1].to(self.dtype),
                            lr[:, 1], lr[:, 2], g["range_rate"],
                            ps[:, 0], ps[:, 1]), dim=1)

    def _tact(self, g) -> torch.Tensor:
        """B 블록 (CPU `State._tact`)."""
        ata = torch.atan2(g["ata_s"], g["ata_c"]) * DEG
        ata_opp = 180.0 - torch.atan2(g["aa_s"], g["aa_c"]) * DEG
        span = M.WEZ_R_MAX_M - M.WEZ_R_MIN_M
        r = g["r"]
        pursuit = ((1.0 - ata / M.PURSUIT_ATA_DEG).clamp(min=0.0)
                   * (1.0 - r / M.PURSUIT_RANGE_M).clamp(min=0.0))
        return torch.stack((
            2.0 * torch.exp(-(ata / M.AIM_WIDTH_DEG) ** 2) - 1.0,
            2.0 * torch.exp(-(ata_opp / M.AIM_WIDTH_DEG) ** 2) - 1.0,
            torch.tanh((r - M.WEZ_R_MIN_M) / span),
            torch.tanh((M.WEZ_R_MAX_M - r) / span),
            2.0 * self.hit[:, 0] - 1.0, 2.0 * self.hit[:, 1] - 1.0,
            2.0 * pursuit - 1.0,
            torch.tanh((-g["op"][:, 2] - M.ALT_FLOOR_M) / M.ALT_MARGIN_REF_M),
            torch.tanh((-g["pp"][:, 2] - M.ALT_FLOOR_M) / M.ALT_MARGIN_REF_M),
        ), dim=1)

    def _phys(self, g) -> torch.Tensor:
        """C 블록 (CPU `State._phys`)."""
        out = []
        f = _mv(g["nrm"], self.acc - self._g_ned) / M.G_MS2            # (B,2,3)
        gm = torch.tanh(f * self._gsign / self._gref)
        out += [gm[:, 0, 0], gm[:, 0, 1], gm[:, 0, 2], gm[:, 1, 0], gm[:, 1, 1], gm[:, 1, 2]]
        vel = g["vel"]
        v2 = (vel * vel).sum(-1)                                       # (B,2)
        ok = v2 > 1e-6
        v2c = v2.clamp(min=1e-30)
        a_perp = self.acc - ((self.acc * vel).sum(-1) / v2c).unsqueeze(-1) * vel
        kap = torch.where(ok, a_perp.norm(dim=-1) / v2c, torch.zeros_like(v2))
        x = kap * M.TURN_R_REF_M
        tr = (x - 1.0) / (x + 1.0)
        out += [tr[:, 0], tr[:, 1]]
        ps = torch.tanh((-vel[..., 2] + (vel * self.acc).sum(-1) / M.G_MS2) / M.PS_REF_MS)
        out += [ps[:, 0], ps[:, 1]]
        r, dp, dv = g["r"], g["dp"], g["dv"]
        out.append(torch.tanh(M.TTC_REF_S * (-g["range_rate"]) / r))
        dv2 = (dv * dv).sum(-1)
        t_cpa = torch.where(dv2 > 1e-6, -(dp * dv).sum(-1) / dv2.clamp(min=1e-30),
                            torch.zeros_like(dv2))
        out.append(torch.tanh(t_cpa / M.TCPA_REF_S))
        out.append(_range_code((dp + dv * t_cpa.clamp(min=0.0).unsqueeze(-1)).norm(dim=-1)))
        da = self.acc[:, 1] - self.acc[:, 0]
        hdg = heading_frame(g["orot"][:, 2])
        for tau in M.PRED_HORIZONS_S:
            p = dp + dv * tau + 0.5 * da * (tau * tau)
            pn = p.norm(dim=-1, keepdim=True)
            e = torch.where(pn > 1e-9, p / pn.clamp(min=1e-30), self._ux.expand_as(p))
            eo, eh, et = _mv(g["n_own"], e), _mv(hdg, e), _mv(g["n_opp"], -e)
            out += [eo[:, 0], eo[:, 1], eo[:, 2], eh[:, 0], eh[:, 1], eh[:, 2],
                    _range_code(pn[:, 0]), et[:, 0], et[:, 1], et[:, 2]]
        err = torch.tanh((self.alt_cmd + g["op"][:, 2]) / M.ALT_ERR_REF_M)
        out.append(torch.where(self.first, torch.zeros_like(err), err))
        return torch.stack(out, dim=1)

    # -- 진입점 -------------------------------------------------------------

    def _prep(self, S):
        return torch.as_tensor(S, device=self.device, dtype=self.dtype).reshape(self.n, 2, 9)

    def __call__(self, S) -> torch.Tensor:
        """(B,2,9) -> (B,343) float32.  **한 스텝에 한 번만** -- 누적이 진행된다.

        돌려주는 텐서는 주소가 고정된 내부 버퍼다.  들고 있어야 하면 복사해라.
        """
        S = self._prep(S)
        S64 = S.to(torch.float64)
        pos, rot, vel = self._plane(S)
        own_pos = pos[:, 0]
        jumped = self.has_pos & ((own_pos - self.prev_pos).norm(dim=-1)
                                 > 5.0 * M.V_REF_MS * self.dt)
        self.reset(jumped)
        self.new_episode.copy_(jumped)
        self.prev_pos.copy_(own_pos)
        self.has_pos.fill_(True)
        self.now.copy_(torch.stack((rot[:, 0, 2] * DEG, vel[:, 0].norm(dim=-1) / KT),
                                   dim=-1))
        torch.where(self.has_cmd[:, None], self.cmd, self.now, out=self.cmd)
        self.has_cmd.fill_(True)
        v1 = self._v1(S64)                # 같은 점프 기준 -- v1 은 위 `reset` 이 비웠다
        g = self._geometry(pos, rot, vel)
        g["v1"] = v1
        self._accumulate(g)
        return self._vector(g)

    def channels(self, S) -> torch.Tensor:
        """지금 누적으로 본 343 채널.  **누적을 안 건드린다** (출력 버퍼는 공유)."""
        pos, rot, vel = self._plane(self._prep(S))
        g = self._geometry(pos, rot, vel)
        g["v1"] = self._v1.channels(self._prep(S).to(torch.float64))
        return self._vector(g)
