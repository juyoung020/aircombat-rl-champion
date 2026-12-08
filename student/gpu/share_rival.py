"""교수님 공유 정책 (`tools.share` 형식) 을 GPU 리그의 라이벌 좌석에 앉힌다 (2026-11-20).

공유 정책 폴더 = `policy.py` + `wrappers.py` (State, 17 채널) + `policy_net.zip` (층 목록 npz).
이 파일은 그 17 채널을 GPU 엔진 상태에서 **라이벌 시점**(좌석 1 = 라이벌 자신, 좌석 0 = 학습자)으로
그대로 계산하고, 층 목록을 fp32 로 돌려 argmax 행동을 낸다 -- `wrappers.State.channels` 와 같은 식.

    채널 (순서 그대로)  range lead_sin lead_cos aa_sin aa_cos closure own_speed opp_speed speed_margin
                       opp_bank opp_yaw own_health opp_health lock_progress threat_lock in_wez t_remaining

엔진 값의 출처: 위치 · 자세 · 속도 = `S (B, 2, 9)` [x, y, h, phi, theta, psi, vx, vy, vz],
상대 동체 yaw 각속도 r = `vec._v5_pqr[..., 2]`, 체력 · 사격 유지 시간 = `vec.eng.health / track`,
내 사거리 안 = `track > 0` (`rival_obs` 와 같은 규칙), 남은 시간 = `eng.t_max - eng.t`.

리그 쪽 연결: `league.sync_rivals` 가 `--rivals` 폴더 안의 하위 폴더 중 `policy_net.zip` 이 있는 것을
라이벌 `rival_share_<폴더 이름>` (profile `share`) 으로 넣고, `_bind_rivals` / `_bind_rival_obs` 가
`ShareActor` / `ShareObs` 를 붙인다.
"""
from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

PROFILE = "share"
MUZZLE_MS = 1050.0
WEZ_R_MAX = 1500.0
TRACK_LOCK_S = 1.0
OMEGA_MAX_RAD_S = 0.20943951023931956

_ACT = {
    "relu": lambda x, a: torch.relu(x),
    "tanh": lambda x, a: torch.tanh(x),
    "sigmoid": lambda x, a: torch.sigmoid(x),
    "silu": lambda x, a: F.silu(x),
    "leaky_relu": lambda x, a: F.leaky_relu(x, a),
    "elu": lambda x, a: F.elu(x, a),
}


def is_share_dir(d: Path) -> bool:
    return d.is_dir() and (d / "policy_net.zip").is_file() and (d / "wrappers.py").is_file()


def _is_sb3_zip(z: Path) -> bool:
    import zipfile
    try:
        with zipfile.ZipFile(z) as f:
            return "policy.pth" in f.namelist()
    except zipfile.BadZipFile:
        return False


def _load_sb3_mc(d: Path) -> dict:
    """외부 팀 폴더 (SB3 PPO 연속 zip + 33 칸 `wrappers.State`, 11-30 ext_team) -> 층 목록 sd.
    정책망 = `mlp_extractor.policy_net` (Linear · ReLU 반복) + `action_net`, 결정론 = 평균 (앞 두 값만 씀, 고도 0).
    가중치는 `policy.pth` 만 `weights_only=True` 로 읽는다 (`data` 의 피클은 안 푼다)."""
    import io
    import zipfile
    with zipfile.ZipFile(d / "policy_net.zip") as f:
        w = torch.load(io.BytesIO(f.read("policy.pth")), map_location="cpu", weights_only=True)
    idx = sorted({int(k.split(".")[2]) for k in w if k.startswith("mlp_extractor.policy_net.") and k.endswith(".weight")})
    sd = {"__share__": torch.tensor(1), "t_norm": torch.tensor(120.0, dtype=torch.float64),
          "obs_kind": "mc33", "head": "clip"}
    ops = []
    for j in idx:
        i = len(ops)
        sd[f"w{i}"] = w[f"mlp_extractor.policy_net.{j}.weight"].float().contiguous()
        sd[f"b{i}"] = w[f"mlp_extractor.policy_net.{j}.bias"].float().contiguous()
        ops.append("linear")
        sd[f"a{len(ops)}"] = torch.tensor(0.0, dtype=torch.float64)
        ops.append("relu")
    i = len(ops)
    sd[f"w{i}"] = w["action_net.weight"].float().contiguous()
    sd[f"b{i}"] = w["action_net.bias"].float().contiguous()
    ops.append("linear")
    sd["ops"] = ",".join(ops)
    if sd["w0"].shape[1] != MC_DIM:
        raise ValueError(f"{d}: 첫 층 입력 {sd['w0'].shape[1]} -- 33 칸 State 전용")
    return sd


def load_sd(d: Path) -> dict:
    """공유 폴더 -> 리그에 저장할 state dict (텐서 + 문자열만)."""
    d = Path(d)
    if _is_sb3_zip(d / "policy_net.zip"):
        return _load_sb3_mc(d)
    txt = (d / "wrappers.py").read_text(encoding="utf-8")
    m = re.search(r"^T_MAX_S\s*=\s*([0-9.]+)", txt, re.M)
    t_norm = float(m.group(1)) if m else 120.0
    sd = {"__share__": torch.tensor(1), "t_norm": torch.tensor(t_norm, dtype=torch.float64)}
    with np.load(d / "policy_net.zip", allow_pickle=False) as z:
        ops = [str(k) for k in z["ops"]]
        sd["head"] = str(z["head"])
        for i, kind in enumerate(ops):
            if kind == "linear":
                sd[f"w{i}"] = torch.from_numpy(np.array(z[f"w{i}"], dtype=np.float32))
                sd[f"b{i}"] = torch.from_numpy(np.array(z[f"b{i}"], dtype=np.float32))
            else:
                sd[f"a{i}"] = torch.tensor(float(z[f"a{i}"]), dtype=torch.float64)
    sd["ops"] = ",".join(ops)
    return sd


#: 연속 행동 크기 (`wvr/envs/base.py` `_scale` = 격자 끝값) -- 기수 [deg], 속도 [kt]
SCALE_HEADING_DEG, SCALE_SPEED_KT = 30.0, 20.0


class ShareActor:
    """층 목록 forward -> 행동 (m,) long.

    머리가 `argmax` 면 Discrete(9) 그대로.  `clip` (연속, 교수님 연습2) 이면 [-1, 1] 두 값을
    기수 x 30 도 · 속도 x 20 kt 델타로 풀어 `last_d (m, 3)` 에 제자리로 쓰고 (`league.foe_deltas` 가
    그 구간을 이 델타로 덮는다 -- 엔진엔 연속값이 그대로 들어간다), 돌려주는 인덱스는 가장 가까운 격자 칸이다
    (상대 관측의 행동 이력용, `GpuVec._deltas_to_index` 와 같은 뜻)."""

    def __init__(self, sd: dict, device):
        self.head = str(sd["head"])
        if self.head not in ("argmax", "clip"):
            raise ValueError(f"공유 정책 머리가 {self.head!r} -- argmax / clip 만 앉힌다")
        self.continuous = self.head == "clip"
        self.last_d = None
        # 잘게 자른 행동 격자 (`my_actions`) 를 켠 리그 -- 이 정책의 9 칸 번호를 리그 격자의 같은 값 칸으로 옮긴다
        import my_actions as ACT
        self._map = (torch.as_tensor(ACT.embed(ACT.LEGACY_TABLE), dtype=torch.int64, device=device)
                     if ACT.QUANT else None)
        self.layers = []
        for i, kind in enumerate(str(sd["ops"]).split(",")):
            if kind == "linear":
                self.layers.append((kind, sd[f"w{i}"].to(device, torch.float32),
                                    sd[f"b{i}"].to(device, torch.float32), 0.0))
            else:
                self.layers.append((kind, None, None, float(sd[f"a{i}"])))

    @torch.no_grad()
    def act_rows(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(torch.float32)
        for kind, w, b, a in self.layers:
            x = F.linear(x, w, b) if kind == "linear" else _ACT[kind](x, a)
        if self.continuous and (self.last_d is None or self.last_d.shape[0] != x.shape[0]
                                or self.last_d.device != x.device):
            # 속성 다시 걸기는 여기서 (파이썬은 늘 돈다) -- `_head` 는 생성 커널이라 파이썬이 안 돈다 (좌석 재배치로 구간
            # 행 수가 바뀌면 옛 크기 `last_d` 가 남아 `league.foe_deltas` 가 반 크기로 덮다 죽었다, 11-26 본학습)
            self.last_d = torch.zeros(x.shape[0], 3, device=x.device, dtype=torch.float32)
        return self._head(x)

    def _head(self, x: torch.Tensor) -> torch.Tensor:
        """마지막 층 뒤 (argmax 또는 연속 풀기 · 격자 칸) -- 행마다라 생성 커널 하나 (`gpu/kgen.apply`)."""
        if not self.continuous:
            a = x.argmax(-1)
            return a if self._map is None else self._map[a]
        u = x.clamp(-1.0, 1.0)
        dpsi, dv = u[:, 0] * SCALE_HEADING_DEG, u[:, 1] * SCALE_SPEED_KT
        self.last_d[:, 0].copy_(dpsi)               # `act_rows` 가 이 행 수로 맞춰 둔다
        self.last_d[:, 1].copy_(dv)
        i_h = torch.round(u[:, 0]).to(torch.int64) + 1
        i_v = torch.round(u[:, 1]).to(torch.int64) + 1
        a = i_h * 3 + i_v
        return a if self._map is None else self._map[a]


def _wrap(a):
    return torch.remainder(a + math.pi, 2.0 * math.pi) - math.pi


class ShareObs:
    """라이벌 좌석 구간 `[lo, hi)` 의 17 채널 (라이벌 시점)."""

    def __init__(self, vec, r, lo: int, hi: int, t_norm: float):
        self.vec, self.q, self.r, self.lo, self.hi = vec, PROFILE, r, int(lo), int(hi)
        self.t_norm = float(t_norm)
        self.hist = None

    def tensors(self):
        return []

    def note_action(self, a) -> None:
        return None

    def __call__(self, S, foe=None):
        lo, hi = self.lo, self.hi
        s = S[lo:hi].to(torch.float32)
        own, opp = s[:, 1], s[:, 0]                       # 라이벌 = 좌석 1
        eng = self.vec.eng
        d = opp[:, 0:3] - own[:, 0:3]
        dx, dy, dz = d[:, 0], d[:, 1], d[:, 2]
        r = torch.sqrt((d * d).sum(-1)) + 1e-9
        dv = opp[:, 6:9] - own[:, 6:9]
        tof = r / MUZZLE_MS
        ax, ay = dx + dv[:, 0] * tof, dy + dv[:, 1] * tof
        lead = _wrap(torch.atan2(ax, ay) - own[:, 5])
        nx, ny, nz = torch.sin(opp[:, 5]), torch.cos(opp[:, 5]), torch.sin(opp[:, 4])
        aa = torch.acos(((dx * nx + dy * ny + dz * nz) / r).clamp(-1.0, 1.0))
        r_dot = (d * dv).sum(-1) / r
        own_v = torch.sqrt((own[:, 6:9] ** 2).sum(-1))
        opp_v = torch.sqrt((opp[:, 6:9] ** 2).sum(-1))
        pqr = self.vec._v5_pqr[lo:hi].to(torch.float32)
        h = eng.health[lo:hi].to(torch.float32)
        tr = eng.track[lo:hi].to(torch.float32)
        t_rem = (eng.t_max - eng.t[lo:hi].to(torch.float32)).clamp(min=0.0)
        return torch.stack((
            torch.exp(-r / WEZ_R_MAX), torch.sin(lead), torch.cos(lead), torch.sin(aa), torch.cos(aa),
            r_dot / 340.0, own_v / 340.0, opp_v / 340.0, (own_v - opp_v) / 340.0,
            torch.sin(opp[:, 3]), pqr[:, 0, 2] / OMEGA_MAX_RAD_S,
            h[:, 1], h[:, 0],
            (tr[:, 1] / TRACK_LOCK_S).clamp(max=1.0), (tr[:, 0] / TRACK_LOCK_S).clamp(max=1.0),
            (tr[:, 1] > 0).to(torch.float32), t_rem / self.t_norm), dim=1)


# =============================================================================
# 외부 팀 33 칸 관측 (11-30 ext_team `wrappers.State`) -- 라이벌 시점 (좌석 1 = 자신)
# =============================================================================

MC_DIM = 33
_FT = 0.3048


class MCObs:
    """`wrappers.State.__call__` (33 칸) 을 엔진 상태로.  원시 관측 칸 -> 엔진 값:
    위치 · 속도 = `S[..., 0:3]` · `S[..., 6:9]`, 자세 = `S[..., 3:6]`, 동체 yaw 각속도 r = `_v5_pqr[..., 2]`,
    체력 · 사격 유지 시간 = `eng.health` · `eng.track`, 사거리 안 = `track > 0`, 경계까지 = 50 km - 원점 수평 거리,
    남은 시간 = `t_max - t`.  출력은 늘 같은 버퍼 (`val_kernel` 이 주소를 잡아 둔다)."""

    kind = "mc33"

    def __init__(self, vec, r, lo: int, hi: int, t_norm: float = 120.0):
        self.vec, self.q, self.r, self.lo, self.hi = vec, PROFILE, r, int(lo), int(hi)
        self.t_norm = float(t_norm)
        self.hist = None
        self.out = torch.zeros(self.hi - self.lo, MC_DIM, device=vec.device, dtype=torch.float32)

    def tensors(self):
        return []

    def note_action(self, a) -> None:
        return None

    def __call__(self, S, foe=None):
        lo, hi = self.lo, self.hi
        s = S[lo:hi].to(torch.float32)
        own, opp = s[:, 1], s[:, 0]
        eng = self.vec.eng
        d = opp[:, 0:3] - own[:, 0:3]
        dx, dy, dz = d[:, 0], d[:, 1], d[:, 2]
        dist = torch.sqrt((d * d).sum(-1)) + 1e-9
        vo, vp = own[:, 6:9], opp[:, 6:9]
        dv = vp - vo
        los = torch.atan2(dx, dy)
        err = _wrap(los - own[:, 5])
        tof = (dist / MUZZLE_MS).clamp(max=3.0)
        lead = _wrap(torch.atan2(dx + dv[:, 0] * tof, dy + dv[:, 1] * tof) - own[:, 5])
        threat = _wrap(torch.atan2(-dx - dv[:, 0] * tof, -dy - dv[:, 1] * tof) - opp[:, 5])
        aspect = _wrap(los - opp[:, 5])
        spd = torch.sqrt((vo * vo).sum(-1))
        ospd = torch.sqrt((vp * vp).sum(-1))
        rate = (d * dv).sum(-1) / dist
        pqr = self.vec._v5_pqr[lo:hi].to(torch.float32)
        h = eng.health[lo:hi].to(torch.float32)
        tr = eng.track[lo:hi].to(torch.float32)
        t_rem = (eng.t_max - eng.t[lo:hi].to(torch.float32))
        c = lambda x, a=-1.0, b=1.0: x.clamp(a, b)          # noqa: E731
        r12 = math.radians(12.0)
        bnd = 50_000.0 - torch.sqrt(own[:, 0] ** 2 + own[:, 1] ** 2)
        hf, ohf = own[:, 2] / _FT, opp[:, 2] / _FT
        cols = [c(dist / 5000.0, 0.0, 1.0), c((dist - 750.0) / 2500.0), c(rate / 300.0),
                torch.sin(err), torch.cos(err), torch.sin(lead), torch.cos(lead),
                torch.sin(threat), torch.cos(threat), torch.sin(aspect), torch.cos(aspect),
                c((spd - 225.0) / 125.0), c((ospd - 225.0) / 125.0), torch.sin(own[:, 3]), torch.sin(opp[:, 3]),
                c(pqr[:, 1, 2] / r12), c(pqr[:, 0, 2] / r12), h[:, 1], h[:, 0],
                c(tr[:, 1], 0.0, 1.0), c(tr[:, 0], 0.0, 1.0),
                (tr[:, 1] > 0).to(torch.float32), (tr[:, 0] > 0).to(torch.float32),
                c(bnd / 50_000.0), c(t_rem / 120.0, 0.0, 1.0)]
        ex = [(hf - 20000.0) / 950.0, (ohf - 20000.0) / 950.0, (ohf - hf) / 1900.0, vo[:, 2] / 30.0, vp[:, 2] / 30.0,
              torch.sin(own[:, 4]), torch.sin(opp[:, 4]),
              torch.atan2(dz, torch.sqrt(dx * dx + dy * dy)) / (math.pi / 2)]
        cols += [c(x, -2.0, 2.0) for x in ex]
        self.out.copy_(torch.stack(cols, dim=1))
        return self.out


def obs_for(sd: dict, vec, r, lo: int, hi: int):
    """공유 정책 sd 에 맞는 관측 -- 17 채널 (`ShareObs`) 또는 외부 33 칸 (`MCObs`)."""
    if str(sd.get("obs_kind", "")) == "mc33":
        return MCObs(vec, r, lo, hi, float(sd["t_norm"]))
    return ShareObs(vec, r, lo, hi, float(sd["t_norm"]))
