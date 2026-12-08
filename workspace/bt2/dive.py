"""강하 조작 (스플릿-S 꼴) -- 관측의 자기 기체 15 칸만 읽는 상태 기계.  단독 비행 보정과 봇이 같은 코드를 쓴다.

    d = Dive(side=+1, phi_ret=125.0)
    cmd, state = d.step(me)        # me = [x, y, h, vx, vy, vz, nx, ny, nz, phi, theta, psi, p, q, r]
    state: "run" 진행 중, "done" 넘겼다가 되돌림 끝 (이제 수평으로 풀면 당겨 올라온다), "fail" 못 넘김

단계: PRE s 쪽 선회, 뱅크 76 도 넘고 hold 초 -> WIND 반대로 phi_w 까지 -> FLICK 되돌리기, 85 도 넘으면 -> PUSH 반대 명령으로
밀기, phi_ret 넘으면 -> RETURN s 쪽 명령으로 되돌려 88 도 아래면 끝.
"""
import math

FT = 0.3048


def predict_bottom(h_ft, hdot_fts, phi_deg, a_up=125.0, t0=0.35, roll_rate=200.0):
    """지금 날개를 펴면 어디서 멈추나 [ft].  하강률을 롤아웃 시간 동안 그대로 두고, 그 뒤 a_up [ft/s^2] 로 세운다."""
    if hdot_fts >= 0.0:
        return h_ft
    t_r = t0 + abs(phi_deg) / roll_rate
    return h_ft + hdot_fts * t_r - hdot_fts * hdot_fts / (2.0 * a_up)


class Dive:
    def __init__(self, side, phi_ret=125.0, hold=0.4, phi_w=-72.0, th_sw=85.0, floor_ft=19150.0):
        self.s = 1.0 if side >= 0 else -1.0
        self.phi_ret, self.hold, self.phi_w, self.th_sw, self.floor = phi_ret, hold, phi_w, th_sw, floor_ft
        self.phase, self.k, self.kh, self.over = "PRE", 0, 0, False

    def step(self, me):
        s = self.s
        phi = math.degrees(me[9]) * s
        h_ft, hdot = me[2] / FT, me[5] / FT
        self.k += 1
        ph = self.phase
        if ph == "PRE":
            if phi >= 76.0:
                self.kh += 1
            if self.kh >= self.hold * 20 or self.k > 80:
                self.phase, self.k = "WIND", 0
            return 30.0 * s, "run"
        if ph == "WIND":
            if phi <= self.phi_w:
                self.phase, self.k = "FLICK", 0
                return 30.0 * s, "run"
            if self.k > 50:
                return 30.0 * s, "fail"
            return -30.0 * s, "run"
        if ph == "FLICK":
            if phi > self.th_sw:
                self.phase, self.k = "PUSH", 0
                return -30.0 * s, "run"
            if self.k > 40:
                return 30.0 * s, "fail"
            return 30.0 * s, "run"
        if ph == "PUSH":
            if phi > 101.0:
                self.over = True
            if not self.over and self.k > 14:
                return 30.0 * s, "fail"                 # 100 도를 못 넘겼다
            guard = predict_bottom(h_ft, hdot, phi) < self.floor
            if (self.over and phi >= self.phi_ret) or guard:
                self.phase, self.k = "RETURN", 0
                return 30.0 * s, "run"
            return -30.0 * s, "run"
        if ph == "RETURN":
            if phi <= 88.0:
                self.phase = "DONE"
                return 30.0 * s, "done"
            return 30.0 * s, "run"
        return 30.0 * s, "done"
