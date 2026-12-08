"""오토파일럿 식을 그대로 (벡터로) -- 모형 입력에 조종면 명령을 넣기 위해.  `core/control/autopilot.py` 와 같은 식."""
import numpy as np

from aircombat_gym.core import envelope as E
from aircombat_gym.core.control.autopilot import AutopilotGains

G = AutopilotGains()
_ALT = np.array(E._ALT_PTS, dtype=np.float64)
_SPD = np.array(E._SPD_PTS, dtype=np.float64)
_TAB = np.array([E.N_MAX_TABLE[a] for a in E._ALT_PTS], dtype=np.float64)


def n_max(v, h):
    h = np.clip(h, _ALT[0], _ALT[-1])
    rows = np.stack([np.interp(v, _SPD, _TAB[i]) for i in range(len(_ALT))], axis=0)      # (고도점, N)
    j = np.clip(np.searchsorted(_ALT, h, side="left"), 1, len(_ALT) - 1)
    k = np.arange(len(v))
    lo, hi = rows[j - 1, k], rows[j, k]
    return np.minimum(E.N_STRUCT, lo + (hi - lo) * (h - _ALT[j - 1]) / (_ALT[j] - _ALT[j - 1]))


def wrap(a):
    return np.arctan2(np.sin(a), np.cos(a))


def controls(phi, p, r, v, h, vz, nz, d_deg):
    """(에일러론 명령 [-1, 1], 뱅크 명령 - 뱅크 [rad], 최대 뱅크 [rad], 하중 명령 - 지금 하중 [g], 하중 명령 [g])."""
    h_err = E.H0_FT - h
    hdot_cmd = np.clip(G.k_h * h_err, -G.hdot_limit, G.hdot_limit)
    hd = vz / 0.3048
    n_climb = np.clip(G.k_hd * (hdot_cmd - hd), 0.0, G.n_climb_max)
    n_avail = np.maximum(1.05, n_max(v, h) - G.n_reserve)
    n_turn = np.maximum(1.02, n_avail - n_climb)
    mb = np.arccos(1.0 / n_turn)
    phi_cmd = np.clip(G.k_psi * np.radians(d_deg) - G.k_psi_r * r, -mb, mb)
    dphi = wrap(phi_cmd - phi)
    ail = np.clip(G.k_phi * dphi - G.k_p * p, -1.0, 1.0)
    phi_ff = np.minimum(np.abs(phi), np.radians(G.phi_ff_limit_deg))
    nz_cmd = np.clip(1.0 / np.maximum(np.cos(phi_ff), 0.10) + G.k_hd * (hdot_cmd - hd), -1.0, n_avail)
    return ail, dphi, mb, nz_cmd - nz, nz_cmd
