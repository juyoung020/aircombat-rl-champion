"""v3 개발판: 앞을 내다보는 교전.  기체 응답 모형으로 후보 조종을 H 초 앞까지 굴려, (내가 맞히는 틱 - 상대가 맞히는 틱) 이 큰 것을 고른다.

    먼 거리     v2 의 비낀 접근 (478 kt, 강하가 되는 속도 창 유지)
    가까이      후보 = [먼저 할 것] x [강하 여부] -> 그 뒤로는 3 차원 조준.  0.25 초마다 다시 고른다
    강하 중     시작한 강하는 끝까지 (실제 상태로 `Dive` 를 돌린다)
    교차 뒤     앞섰으면 이탈, 아니면 계속 고른다 (돌아서 다시 싸운다)
상대는 "나를 향해 돌 수 있는 만큼 돈다" 고 본다 (좌우 초당 13 도, 위로 13 도 -- 20,000 ft 아래일 때만 --, 아래로 3 도).
"""
import math
import sys

import numpy as np

sys.path.insert(0, r"C:\aircombat-ab\bt3")
sys.path.insert(0, r"C:\aircombat-rl-private\student")
import dyn
from dyn import I, DT, FT, KT

MUZZLE = 1050.0
D2R = math.pi / 180.0
TUNE = dict(
    H=7.0,                 # 내다보는 시간 [s]
    replan=5,              # 몇 스텝마다 다시 고르나
    r_mpc=6500.0,          # 이 거리 안에서 내다보기 시작
    w_opp=1.3,             # 상대가 맞히는 틱의 무게 (조심스러움)
    opp_turn=13.0, opp_up=13.0, opp_down=3.0,     # 상대 기수가 도는 한계 [도/초]
    k_h=20.0,              # 조준: 좌우 오차 1 도에 뱅크 몇 도
    floor=19150.0, span=190.0,
    v_in=478.0,
    w_ang=0.004,           # 끝 상태: 각도 우위 1 도의 값 [틱]
    w_alt=0.004,           # 끝 상태: 고도 우위 (내가 아래) 1 ft 의 값 [틱], 3 km 안에서
    lead_out=0.01,
    mode=0.0,              # 1 이면 후보를 조준 + 강하만
    again=1.0,             # 0 이면 교차 뒤 무조건 이탈
)


def wrap(a):
    return np.arctan2(np.sin(a), np.cos(a))


class Rollout:
    """후보 N 개를 한꺼번에 굴린다."""

    def __init__(self, model, P):
        self.m, self.P = model, P

    def run(self, me, opp, t, cands, lock_me, lock_opp):
        """me: 상태 한 줄 (dyn), opp: dict(x, y, h, psi, th, v).  cands: [(pre, T_pre, dive_side, phi_ret)]
        돌려주는 것: 점수 (N,), 각 후보의 첫 명령 (N,), 최저 고도 (N,)"""
        P = self.P
        N = len(cands)
        S = np.repeat(me[None, :], N, axis=0)
        ox, oy, oh = (np.full(N, opp[k]) for k in ("x", "y", "h"))
        opsi, oth, ov = (np.full(N, opp[k]) for k in ("psi", "th", "v"))
        pre = np.array([c[0] for c in cands])                  # 0 조준 · +-1 비낌 · +-2 급선회
        beta = np.array([c[1] for c in cands]) * D2R
        t_pre = np.array([c[2] for c in cands])
        dside = np.array([c[3] for c in cands])
        phi_ret = np.array([c[4] for c in cands])
        t_dive = np.array([c[5] for c in cands])               # 강하를 시작하는 시각 (후보 안의 초)
        phase = np.where(dside != 0, 0, 9)                     # 0 대기 1 PRE 2 WIND 3 FLICK 4 PUSH 5 RETURN 9 끝/없음
        pk = np.zeros(N)
        kh = np.zeros(N)
        over = np.zeros(N, bool)
        trk_me = np.full(N, lock_me)
        trk_op = np.full(N, lock_opp)
        dmg_me = np.zeros(N)
        dmg_op = np.zeros(N)
        hmin = np.full(N, 1e9)
        first = np.zeros(N)
        steps = int(P["H"] / DT)
        for k in range(steps):
            tk = k * DT
            x, y, h = S[:, I["x"]], S[:, I["y"]], S[:, I["h"]]
            psi, th, phi, v, vz = S[:, I["psi"]], S[:, I["th"]], S[:, I["phi"]], S[:, I["v"]], S[:, I["vz"]]
            vh = np.sqrt(np.maximum((v * KT) ** 2 - vz ** 2, 1.0))
            chi = psi + S[:, I["off"]]
            mvx, mvy = vh * np.sin(chi), vh * np.cos(chi)
            ovh = ov * KT * np.cos(oth)
            ovx, ovy, ovz = ovh * np.sin(opsi), ovh * np.cos(opsi), ov * KT * np.sin(oth)
            dx, dy, dz = ox - x, oy - y, (oh - h) * FT
            r = np.sqrt(dx * dx + dy * dy + dz * dz)
            tof = r / MUZZLE
            # 내 조준 오차
            ax, ay, az = dx + (ovx - mvx) * tof, dy + (ovy - mvy) * tof, dz + (ovz - vz) * tof
            e_h = wrap(np.arctan2(ax, ay) - psi)
            e_v = np.arctan2(az, np.hypot(ax, ay)) - np.arctan(np.sin(th))
            cosang = (ax * np.sin(psi) + ay * np.cos(psi) + az * np.sin(th)) / (np.sqrt(ax * ax + ay * ay + az * az) * np.sqrt(1.0 + np.sin(th) ** 2) + 1e-9)
            in_me = (np.arccos(np.clip(cosang, -1.0, 1.0)) <= 30.0 * D2R) & (r >= 150.0) & (r <= 1500.0)
            # 상대의 조준 (상대가 본 나)
            bx, by, bz = -dx + (mvx - ovx) * tof, -dy + (mvy - ovy) * tof, -dz + (vz - ovz) * tof
            o_az = np.arctan2(bx, by)
            o_el = np.arctan2(bz, np.hypot(bx, by))
            cosang = (bx * np.sin(opsi) + by * np.cos(opsi) + bz * np.sin(oth)) / (np.sqrt(bx * bx + by * by + bz * bz) * np.sqrt(1.0 + np.sin(oth) ** 2) + 1e-9)
            in_op = (np.arccos(np.clip(cosang, -1.0, 1.0)) <= 30.0 * D2R) & (r >= 150.0) & (r <= 1500.0)
            trk_me = np.where(in_me, trk_me + DT, 0.0)
            trk_op = np.where(in_op, trk_op + DT, 0.0)
            disc = 1.0 - 0.06 * tk                         # 같은 틱이면 이른 쪽 (미루기만 하는 계획을 막는다)
            dmg_me += (trk_me >= 1.0) * disc
            dmg_op += (trk_op >= 1.0)
            lockt = locals().get('lockt', 0.0) + in_me * disc * 0.2 - in_op * 0.2
            hmin = np.minimum(hmin, h)
            # --- 내 명령 ---
            hd = vz / FT
            bottom = h - np.where(hd < 0, np.maximum(0.0, 0.0096 * hd * hd - 0.16 * np.abs(hd)), 0.0) - np.abs(np.minimum(hd, 0.0)) * np.abs(phi) / D2R / 200.0
            cap = 78.0 * np.clip((bottom - P["floor"]) / P["span"], 0.0, 1.0)
            cap = np.where((h > 19700.0) & (hd > -50.0), 78.0, cap)
            eh_d, ev_d = e_h / D2R, e_v / D2R
            bank = np.minimum(P["k_h"] * np.abs(eh_d), 78.0)
            up = ev_d - 1.0
            bank = np.where(up > 0.0, np.minimum(bank, np.degrees(np.arctan2(np.abs(eh_d), np.maximum(up, 1e-6)))), bank)
            aim = np.sign(eh_d) * np.minimum(bank, cap) / 20.0
            cmd = aim.copy()
            in_pre = tk < t_pre
            m1 = in_pre & (np.abs(pre) == 1)                    # 비껴 두기
            cmd = np.where(m1, np.clip((eh_d - np.sign(pre) * beta / D2R) * 4.0, -cap / 20.0, cap / 20.0), cmd)
            m2 = in_pre & (np.abs(pre) == 2)                    # 급선회
            cmd = np.where(m2, np.sign(pre) * np.where(cap > 70.0, 30.0, cap / 20.0), cmd)
            # 강하 (my_bt2.Dive 와 같은 순서)
            s = dside
            ph = phi / D2R * np.where(s == 0, 1.0, s)
            start = (phase == 0) & (tk >= t_dive)
            phase = np.where(start, 1, phase)
            pk = np.where(start, 0, pk)
            m = phase == 1
            kh = np.where(m & (ph >= 76.0), kh + 1, kh)
            go = m & ((kh >= 8) | (pk > 80))
            cmd = np.where(m, 30.0 * s, cmd)
            phase = np.where(go, 2, phase); pk = np.where(go, 0, pk)
            m = (phase == 2) & ~go
            hit = m & (ph <= -72.0)
            cmd = np.where(m, np.where(hit, 30.0 * s, -30.0 * s), cmd)
            fail = m & ~hit & (pk > 50)
            phase = np.where(hit, 3, np.where(fail, 9, phase)); pk = np.where(hit, 0, pk)
            m = (phase == 3) & ~hit
            hit2 = m & (ph > 85.0)
            cmd = np.where(m, np.where(hit2, -30.0 * s, 30.0 * s), cmd)
            fail = m & ~hit2 & (pk > 40)
            phase = np.where(hit2, 4, np.where(fail, 9, phase)); pk = np.where(hit2, 0, pk)
            m = (phase == 4) & ~hit2
            over = over | (m & (ph > 101.0))
            fail = m & ~over & (pk > 14)
            low = (h + hd * (0.35 + np.abs(ph) / 200.0) - hd * hd / 250.0) < P["floor"]
            ret = m & ((over & (ph >= phi_ret)) | (low & (hd < 0)))
            cmd = np.where(m, np.where(ret | fail, 30.0 * s, -30.0 * s), cmd)
            phase = np.where(ret, 5, np.where(fail, 9, phase))
            m = (phase == 5) & ~ret
            done = m & (ph <= 88.0)
            cmd = np.where(m, 30.0 * s, cmd)
            phase = np.where(done, 9, phase)
            pk = pk + 1
            cmd = np.where(np.abs(cmd) < 1e-3, 1e-3, cmd)
            diving = (phase >= 1) & (phase <= 5)
            dv = np.where(diving | (phase == 9) & (dside != 0) | (r < 3500.0), 20.0, np.where(v < P["v_in"], 20.0, -20.0))
            if k == 0:
                first = cmd.copy()
                first_dv = dv.copy()
            S = self.m.step(S, cmd, dv)
            # --- 상대: 나를 향해 돌 수 있는 만큼 ---
            w = P["opp_turn"] * D2R * DT
            opsi = opsi + np.clip(wrap(o_az - opsi), -w, w)
            can_up = oh < 19950.0
            d_el = o_el - oth
            oth = oth + np.where(d_el > 0, np.where(can_up, np.minimum(d_el, P["opp_up"] * D2R * DT), np.minimum(d_el, 0.0) + np.clip(3.0 * D2R - oth, -w, 0.0) * 0), np.maximum(d_el, -P["opp_down"] * D2R * DT))
            oth = np.where(~can_up, np.minimum(oth, 3.0 * D2R), oth)
            ox, oy, oh = ox + ovx * DT, oy + ovy * DT, oh + ovz * DT / FT
        # 끝 상태의 값
        x, y, h, psi, th = S[:, I["x"]], S[:, I["y"]], S[:, I["h"]], S[:, I["psi"]], S[:, I["th"]]
        dx, dy = ox - x, oy - y
        r = np.hypot(dx, dy)
        my_off = np.abs(wrap(np.arctan2(dx, dy) - psi)) / D2R
        op_off = np.abs(wrap(np.arctan2(-dx, -dy) - opsi)) / D2R
        near = np.clip((6000.0 - r) / 3000.0, 0.0, 1.0)
        term = P["w_ang"] * (op_off - my_off) * near * 20.0 + P["w_alt"] * np.clip(oh - h, -600.0, 600.0) * near * (r > 300.0)
        score = dmg_me - P["w_opp"] * dmg_op + term + lockt
        score[0] += 0.3                                    # 같으면 지금 조준
        score = np.where(hmin < P["floor"] - 30.0, score - 200.0, score)
        return score, first, first_dv, hmin, dmg_me, dmg_op


class MPC:
    def __init__(self, model_path=r"C:\aircombat-ab\bt3\model.npz", tune=None):
        self.P = dict(TUNE, **(tune or {}))
        self.roll = Rollout(dyn.Model(model_path), self.P)
        from my_bt2 import Dive
        self.Dive = Dive
        self.reset()

    def reset(self):
        self.k = 0
        self.dive = None
        self.plan = None             # (cmd, dv, 남은 스텝, 강하 예약: (side, phi_ret, 시작 스텝) 또는 None)
        self.side = 0.0
        self.ev = []
        self._last_xy = None
        self.passed_ahead = False

    def act(self, obs):
        me = [float(v) for v in obs[0:15]]
        foe = [float(v) for v in obs[15:30]]
        if self._last_xy is not None and math.hypot(me[0] - self._last_xy[0], me[1] - self._last_xy[1]) > 500.0:
            self.reset()
        self._last_xy = (me[0], me[1])
        self.k += 1
        t = self.k / 20.0
        P = self.P
        dx, dy, dz = foe[0] - me[0], foe[1] - me[1], foe[2] - me[2]
        r = math.sqrt(dx * dx + dy * dy + dz * dz)
        rvx, rvy, rvz = foe[3] - me[3], foe[4] - me[4], foe[5] - me[5]
        r_dot = (dx * rvx + dy * rvy + dz * rvz) / max(r, 1e-6)
        psi = me[11]
        tof = r / MUZZLE
        bearing = math.atan2(math.sin(math.atan2(dx, dy) - psi), math.cos(math.atan2(dx, dy) - psi))
        lead = math.atan2(dx + rvx * tof, dy + rvy * tof) - psi
        lead = math.atan2(math.sin(lead), math.cos(lead))
        v_kt = math.sqrt(me[3] ** 2 + me[4] ** 2 + me[5] ** 2) / KT
        h_ft, hdot = me[2] / FT, me[5] / FT
        bank = math.degrees(me[9])
        lead_h = float(obs[30]) - float(obs[31])
        # 진행 중인 강하는 끝까지
        if self.dive is not None:
            cmd, st = self.dive.step(me)
            if st == "run":
                return cmd, 20.0
            self.ev.append((t, st, round(r), round(h_ft)))
            self.dive, self.plan = None, None
        # 앞선 채 교차를 지났으면 이탈
        if (lead_h > P["lead_out"] or P["again"] < 0.5) and r_dot > 0.0 and r < 2500.0 and self.k > 200:
            self.passed_ahead = True
        if self.passed_ahead:
            if lead_h <= P["lead_out"] and P["again"] > 0.5:
                self.passed_ahead = False
            else:
                err = math.degrees(math.atan2(math.sin(bearing + math.pi), math.cos(bearing + math.pi)))
                lim = 3.0 if (r > 3000.0 or abs(err) < 25.0) else 30.0
                if abs(bank) > 92.0:
                    return (30.0 if bank > 0 else -30.0), 20.0
                return (max(-lim, min(lim, err)) if abs(err) >= 1.0 else 1e-3) or 1e-3, (20.0 if v_kt < 650.0 else -20.0)
        if abs(bank) > 92.0:
            return (30.0 if bank > 0 else -30.0), 20.0
        # 먼 거리: 비낀 접근
        if r > P["r_mpc"] or t < 8.0:
            if self.side == 0.0 or r > 9000.0:
                ob = math.atan2(-dx, -dy) - foe[11]
                self.side = 1.0 if math.atan2(math.sin(ob), math.cos(ob)) >= 0.0 else -1.0
            beta = 80.0 if r > 9000.0 else 45.0 + 35.0 * (r - P["r_mpc"]) / (9000.0 - P["r_mpc"])
            if r_dot > -120.0 and t > 16.0:
                beta = 0.0                                  # 상대가 안 오면 곧장 쫓는다
            cmd = max(-30.0, min(30.0, (math.degrees(lead) - self.side * beta) * 4.6))
            self.plan = None
            return cmd or 1e-3, (20.0 if v_kt < P["v_in"] else -20.0)
        # 가까이: 내다보고 고른다
        if self.plan is None or self.plan[2] <= 0:
            S0 = dyn.from_obs(obs, t)
            ov = math.sqrt(foe[3] ** 2 + foe[4] ** 2 + foe[5] ** 2) / KT
            opp = dict(x=foe[0], y=foe[1], h=foe[2] / FT, psi=foe[11], th=math.atan(math.sin(foe[10])), v=ov)
            s_t = 1.0 if lead >= 0.0 else -1.0
            cands = [(0, 0.0, 0.0, 0, 120.0, 0.0)]
            for b in (() if P["mode"] > 0.5 else (35.0, 70.0)):
                for T in (1.5, 3.0, 5.0):
                    for sg in (1, -1):
                        cands.append((sg, b, T, 0, 120.0, 0.0))
            for T in (() if P["mode"] > 0.5 else (1.0, 2.0, 3.5)):
                for sg in (2, -2):
                    cands.append((sg, 0.0, T, 0, 120.0, 0.0))
            can_dive = h_ft > 19800.0 and abs(hdot) < 60.0 and 460.0 <= v_kt <= 483.0 + min(12.0, max(0.0, (t - 14.0) * 2.5)) + (8.0 if t > 28.0 else 0.0) and t >= 11.6
            if can_dive:
                for sd in (1, -1):
                    if bank * sd < -15.0:
                        continue
                    for pr in (114.0, 120.0, 126.0):
                        for td in (0.0, 1.0, 2.0):
                            cands.append((0, 0.0, 0.0, sd, pr, td))
            score, first, first_dv, hmin, dm, do = self.roll.run(S0, opp, t, cands, float(obs[32]), float(obs[33]))
            j = int(np.argmax(score))
            c = cands[j]
            self.plan = [float(first[j]), float(first_dv[j]), P["replan"], c]
            if c[3] != 0 and c[5] == 0.0:
                self.dive = self.Dive(float(c[3]), c[4], P["floor"])
                self.ev.append((t, "dive", round(r), round(v_kt), c[4], round(float(score[j]), 1)))
                cmd, _ = self.dive.step(me)
                return cmd, 20.0
        self.plan[2] -= 1
        return self.plan[0] or 1e-3, self.plan[1]
