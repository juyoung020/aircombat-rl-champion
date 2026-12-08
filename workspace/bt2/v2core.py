"""v2 개발판 본체.

    서두 (T1 초까지): 강하 전술의 먼 거리 접근과 같다 (상대를 b_far 도 비껴 두고 v_in kt).  그동안 상대의 움직임을 적는다.
    T1: 상대 부류를 가른다 -> 전술
        dive    비낀 접근 -> 강하 -> 올려 쏘며 교차 -> 이탈
        level   고속으로 휘어 들어와 정조준 교차 -> 이탈 (v1 꼴, 값은 x512 계열에 맞춘 것)
        evade   등지고 끝까지 이탈
    (level 로 가던 중 T2 에 한 번 더 갈라 evade 로 바꿀 수 있다)

params["tactic"]: "auto" (부류를 갈라 고름) · "dive" · "level" · "evade".  값은 params 의 dive_* · lvl_* 로 덮어쓴다.
"""
import math

from dive import Dive

MUZZLE = 1050.0
KT = 0.514444
FT = 0.3048
KN = (1200.0, 1800.0, 2500.0, 3500.0, 5000.0, 8000.0)


def wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def clip(v, lo, hi):
    return lo if v < lo else hi if v > hi else v


def interp(xs, ys, x):
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    for i in range(1, len(xs)):
        if x <= xs[i]:
            t = (x - xs[i - 1]) / (xs[i] - xs[i - 1])
            return ys[i - 1] + (ys[i] - ys[i - 1]) * t
    return ys[-1]


def geom(me, foe):
    dx, dy, dz = foe[0] - me[0], foe[1] - me[1], foe[2] - me[2]
    r = math.sqrt(dx * dx + dy * dy + dz * dz)
    rvx, rvy, rvz = foe[3] - me[3], foe[4] - me[4], foe[5] - me[5]
    tof = r / MUZZLE
    psi = me[11]
    bearing = wrap(math.atan2(dx, dy) - psi)
    lead = wrap(math.atan2(dx + rvx * tof, dy + rvy * tof) - psi)
    r_dot = (dx * rvx + dy * rvy + dz * rvz) / max(1e-6, r)
    return r, bearing, lead, r_dot


def level_loss(hdot_fts):
    """지금 날개를 펴면 더 잃는 고도 [ft] (단독 비행 보정)."""
    if hdot_fts >= 0.0:
        return 0.0
    return max(0.0, 0.0096 * hdot_fts * hdot_fts - 0.16 * abs(hdot_fts))


DEFAULT = dict(
    tactic="dive", T1=8.0, T2=0.0,
    # 강하 전술
    v_in=478.0, t_dive=10.3, b_dive=44.6, b_far=80.0, phi_ret=120.0, gain=4.6, k_trk=3.3, floor_tgt=19150.0, m_span=195.0,
    t_min=11.6, r_dive=5450.0, r_far=9000.0, floor=19150.0, v_lo=466.0, v_hi=483.0, r_bottom=1000.0, t_late=3.0,
    # 수평 전술 (x512 계열)
    lvl_b=(-1.04, -6.29, -4.09, 14.92, 55.72, 87.74), lvl_v=575.0, lvl_gain=4.2,
    # 이탈
    v_out=650.0, out_lim=3.0,
)


class Features:
    """상대 서두 움직임: 기수 변화 (나를 향한 쪽 +) [도], 속도 변화 [kt], 고도 [ft], 뱅크 (나를 향한 쪽 +) [도] -- 1 초 간격."""

    def __init__(self):
        self.psi0 = self.v0 = self.s0 = None
        self.acc = 0.0
        self.last_psi = None
        self.rows = {}          # 정수 초 -> (dpsi, dv, alt, bank)
        self.my_v0 = None

    def update(self, k, me, foe):
        v = math.sqrt(foe[3] ** 2 + foe[4] ** 2 + foe[5] ** 2) / KT
        if self.psi0 is None:
            self.psi0, self.v0, self.last_psi = foe[11], v, foe[11]
            dx, dy = me[0] - foe[0], me[1] - foe[1]
            self.s0 = 1.0 if wrap(math.atan2(dx, dy) - foe[11]) >= 0.0 else -1.0
            self.my_v0 = math.sqrt(me[3] ** 2 + me[4] ** 2 + me[5] ** 2) / KT
        self.acc += wrap(foe[11] - self.last_psi)
        self.last_psi = foe[11]
        if k % 20 == 0:
            self.rows[k // 20] = (self.s0 * math.degrees(self.acc), v - self.v0, foe[2] / FT - 20000.0, self.s0 * math.degrees(foe[9]))

    def vector(self, t_end):
        """이름 -> 값 (규칙이 읽는 꼴)."""
        f = {"v0": self.v0}
        for t in range(1, int(t_end) + 1):
            if t in self.rows:
                d, dv, alt, bank = self.rows[t]
                f[f"psi{t}"], f[f"dv{t}"], f[f"alt{t}"], f[f"bank{t}"] = d, dv, alt, bank
        return f


def classify1(f):
    """T1 의 부류 (자리만 -- 자료로 맞춘 규칙으로 바꾼다)."""
    return "dive"


def classify2(f):
    return "level"


class BT:
    def __init__(self, params=None):
        self.P = dict(DEFAULT)
        self.P.update(params or {})
        self.reset()

    def reset(self):
        self.passed = False
        self.side = 0.0
        self.last_xy = None
        self.k = 0
        self.dv = None
        self.dived = False
        self.mode = "IN"
        self.tactic = None if self.P["tactic"] == "auto" else self.P["tactic"]
        self.feat = Features()
        self.checked2 = False
        self.log = {}

    # ------------------------------------------------------------------------------------------------------------
    def act(self, obs):
        me = [float(v) for v in obs[0:15]]
        foe = [float(v) for v in obs[15:30]]
        if self.last_xy is not None and math.hypot(me[0] - self.last_xy[0], me[1] - self.last_xy[1]) > 500.0:
            self.reset()
        self.last_xy = (me[0], me[1])
        self.k += 1
        P = self.P
        t = self.k / 20.0
        self.feat.update(self.k, me, foe)
        r, bearing, lead, r_dot = geom(me, foe)
        v_kt = math.sqrt(me[3] ** 2 + me[4] ** 2 + me[5] ** 2) / KT
        h_ft, hdot = me[2] / FT, me[5] / FT

        if self.tactic is None and t >= P["T1"]:
            self.tactic = classify1(self.feat.vector(P["T1"]))
            self.log["cls1"] = self.tactic
        if self.tactic == "level" and P["T2"] > 0.0 and not self.checked2 and t >= P["T2"] and P["tactic"] == "auto":
            self.checked2 = True
            self.tactic = classify2(self.feat.vector(P["T2"]))
            self.log["cls2"] = self.tactic

        if not self.passed and r < 2500.0 and r_dot > 0.0:
            self.passed = True
            self.log.update(h_pass=h_ft, v_pass=v_kt, t_pass=t)

        # --- 이탈 (교차를 지났거나, 피하기로 했거나) ---
        if self.passed or self.tactic == "evade":
            err = math.degrees(wrap(bearing + math.pi))
            lim = P["out_lim"] if (r > 3000.0 or abs(err) < 25.0) else 30.0
            if self.tactic == "evade" and not self.passed and abs(err) > 25.0:
                lim = 30.0                                              # 피하기: 아직 상대가 앞에 있으면 최대로 돌아선다
            if abs(err) < 1.0:
                err = 0.0
            return clip(err, -lim, lim) or 1e-3, (20.0 if v_kt < P["v_out"] else -20.0)

        if self.side == 0.0 or (r > 6000.0 and not self.dived and self.mode == "IN" and self.tactic in (None, "level")):
            self.side = 1.0 if geom(foe, me)[1] >= 0.0 else -1.0

        # --- 수평 전술 ---
        if self.tactic == "level":
            beta = interp(KN, P["lvl_b"], r)
            err = math.degrees(lead) - self.side * beta
            return clip(err * P["lvl_gain"], -30.0, 30.0), (20.0 if v_kt < P["lvl_v"] else -20.0)

        # --- 서두 · 강하 전술 (서두는 강하 전술의 먼 거리 접근과 같다) ---
        if self.mode == "IN":
            closure = max(150.0, -r_dot)
            t_go = (r - P["r_bottom"]) / closure
            s = 1.0 if lead >= 0.0 else -1.0
            v_ok = P["v_lo"] <= v_kt <= P["v_hi"] + clip((t - 14.0) * 2.5, 0.0, 12.0)
            bank_ok = math.degrees(me[9]) * s > -15.0
            if (self.tactic == "dive" and not self.dived and t_go <= P["t_dive"] and t >= P["t_min"] and r_dot < 0.0 and v_ok and bank_ok
                    and t_go >= P["t_dive"] - P["t_late"]):
                self.mode = "DIVE"
                self.dv = Dive(s, phi_ret=P["phi_ret"], floor_ft=P["floor"])
                self.log.update(t_dive=t, v_dive=v_kt, r_dive=r, tgo=t_go)
            else:
                beta = interp((P["r_dive"], P["r_far"]), (P["b_dive"], P["b_far"]), r)
                err = math.degrees(lead) - self.side * beta
                cmd = clip(err * P["gain"], -30.0, 30.0)
                if not self.dived and t_go < P["t_dive"] + 2.0 and cmd * s < -1.0:
                    cmd = -1.0 * s
                return cmd, (20.0 if v_kt < P["v_in"] else -20.0)
        if self.mode == "DIVE":
            cmd, st = self.dv.step(me)
            if st == "run":
                return cmd, 20.0
            self.dived = True
            self.log["dive"] = st
            self.mode = "TRACK"
        # TRACK: 조준점으로.  바닥 여유가 없으면 뱅크를 줄여 (날개를 펴) 당겨 올린다
        err = math.degrees(lead)
        pb = h_ft - level_loss(hdot) - abs(min(0.0, hdot)) * abs(math.degrees(me[9])) / 200.0
        cap = 78.0 * clip((pb - P["floor_tgt"]) / P["m_span"], 0.0, 1.0)
        if h_ft > 19700.0 and hdot > -50.0:
            cap = 78.0
        d = clip(err * P["k_trk"], -cap / 20.0, cap / 20.0)
        return d or 1e-3, 20.0
