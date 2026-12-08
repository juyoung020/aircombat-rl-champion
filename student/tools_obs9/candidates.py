"""판 9 에 넣을지 재 본 후보 칸 -- 검증 도구 전용이다 (정책 입력이 아니다).

`collect.py` 가 `candidates.State` 로 특징을 모으므로 `distill.py --exp "v9+칸,칸"` · `"v9+후보"` 로 후보를 더했을
때의 숫자를 낸다.  판 9 에서 뺀 칸 (`mass`, `*_g_margin`, `since_hit_*`, 경기장, 직전 3 수 이후, 판 시작 속도 ...) 과 넣어 보려던
칸 (`opp_lift_*`, 1 초 예측 ...) 이 여기 있다.  결과는 `docs/관측_판9_설계.md` 6 절.
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
STUDENT = os.path.dirname(HERE)
for _p in (os.path.dirname(STUDENT), STUDENT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from aircombat_gym.core.envelope import N_RESERVE  # noqa: E402

import my_observation_v2 as V2  # noqa: E402
import my_observation_v3 as V3  # noqa: E402
import my_observation_v9 as V9  # noqa: E402

#: 연료 급유 램프 (`my_network.FUEL0_LBS` 등) 와 경기장 반경
FUEL0_LBS, FUEL_RATE_LBS, FUEL_MAX_LBS, EMPTY_LBS = 3000.0, 90.74, 12954.0, 17630.0
ARENA_R_M = 50000.0

CANDIDATES = (
    # 판 9 에서 뺀 것
    "mass", "own_g_margin", "opp_g_margin", "since_hit_dealt", "since_hit_taken",
    "edge_own", "edge_opp", "center_sin", "center_cos",
    "act3_hdg", "act3_spd", "act4_hdg", "act5_hdg", "init_speed",
    "opp_act_snap_hdg", "opp_act_snap_spd",
    "own_r", "opp_r", "own_nx", "opp_nx",
    "pred1_dist", "pred2_threat_x", "inv_ttc", "point_margin_own", "point_margin_opp",
    "lmem8_range_rate", "mem2_range_rate", "mem2_los_rate_down",
    "mem05_opp_nz", "mem05_ata_rate_own", "mem05_los_rate",
    "init_speed_opp", "hp_diff", "inwez_own", "inwez_opp", "kill_margin_own", "kill_margin_opp",
    "alt_cmd_err", "dalt",
    # 넣어 보려던 것
    "opp_lift_align", "opp_lift_side",
)

NAMES = V9.NAMES + CANDIDATES
assert len(set(NAMES)) == len(NAMES)


class State(V9.State):
    """판 9 `State` + 후보 칸."""

    names = NAMES
    dim = len(NAMES)

    def _features(self, d: dict, g: dict, x8: np.ndarray) -> dict:
        v = super()._features(d, g, x8)
        c = self.core
        x = lambda name: float(x8[V9._I8[name]])                    # noqa: E731
        t = c.steps * self.dt
        fuel = min(FUEL_MAX_LBS, FUEL0_LBS + FUEL_RATE_LBS * t)
        v["mass"] = (EMPTY_LBS + fuel) / (EMPTY_LBS + FUEL_MAX_LBS)
        for w in ("own", "opp"):
            spd = max(1.0, float(np.linalg.norm(g["ov"] if w == "own" else g["pv"])))
            nm = V3.n_max(spd / V9.KT_MS, float(d[f"{w}_h"]) / V9.FT_M)
            v[f"{w}_g_margin"] = (nm - N_RESERVE - float(d[f"{w}_nz"])) / V9.NZ_REF
            v[f"{w}_r"] = float(d[f"{w}_r"]) / V9.Q_REF
            v[f"{w}_nx"] = float(d[f"{w}_nx"]) / V9.NY_REF
        ang = math.atan2(-float(d["own_x"]), -float(d["own_y"])) - float(d["own_psi"])
        act = np.clip(c.hist / (V9.ACT_HDG_REF_DEG, V9.ACT_SPD_REF_KT), -1.0, 1.0)
        # 상대의 양력 방향이 나를 향하나 -- 내 `lift_align` · `lift_side` 와 같은 식을 상대 몸체에서
        prot = g["prot"]
        lb = np.clip(V2.rot_n2b(prot[0], math.atan(math.sin(prot[1])), prot[2]) @ (-g["u"]), -1.0, 1.0)
        hb = math.hypot(float(lb[1]), float(lb[2])) + V2.LIFT_EPS
        v.update({
            "since_hit_dealt": x("since_hit_dealt"), "since_hit_taken": x("since_hit_taken"),
            "edge_own": float(d["own_dist_to_boundary"]) / ARENA_R_M,
            "edge_opp": float(d["opp_dist_to_boundary"]) / ARENA_R_M,
            "center_sin": math.sin(ang), "center_cos": math.cos(ang),
            "act3_hdg": float(act[2, 0]), "act3_spd": float(act[2, 1]),
            "act4_hdg": float(act[3, 0]), "act5_hdg": float(act[4, 0]),
            "init_speed": x("init_speed_own"),
            "opp_act_snap_hdg": float(c.opp_hist[0, 0]), "opp_act_snap_spd": float(c.opp_hist[0, 1]),
            "pred1_dist": x("pred1_dist"), "pred2_threat_x": x("pred2_threat_x"), "inv_ttc": x("inv_ttc"),
            "point_margin_own": x("v1_point_margin_own"), "point_margin_opp": x("v1_point_margin_opp"),
            "lmem8_range_rate": x("lmem8_range_rate"), "mem2_range_rate": x("mem2_range_rate"),
            "mem2_los_rate_down": x("mem2_los_rate_down"),
            "mem05_opp_nz": x("mem0.5_opp_nz"), "mem05_ata_rate_own": x("mem0.5_ata_rate_own"),
            "mem05_los_rate": x("mem0.5_los_rate_right"),
            "init_speed_opp": x("init_speed_opp"),
            "hp_diff": float(d["own_health"]) - float(d["opp_health"]),
            "inwez_own": float(d["own_in_wez"]), "inwez_opp": float(d["opp_in_wez"]),
            "kill_margin_own": x("kill_margin_own"), "kill_margin_opp": x("kill_margin_opp"),
            "alt_cmd_err": x("alt_cmd_err"),
            "dalt": math.tanh((float(d["opp_h"]) - float(d["own_h"])) / 300.0),
            "opp_lift_align": -float(lb[2]) / hb, "opp_lift_side": float(lb[1]) / hb,
        })
        return v
