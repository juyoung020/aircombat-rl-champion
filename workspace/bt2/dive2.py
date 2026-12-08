"""모델의 강하 순서를 그대로: 풀기 -> 반대로 감기 -> 꺾기 -> n 스텝 밀기 -> 작은 명령으로 되돌리기."""
import math

FT = 0.3048


class Dive2:
    def __init__(self, side, n_push=4, ret_cmd=3.5, floor_ft=19080.0, wind=-70.0, ret_end=88.0, max_bank=140.0):
        self.s = 1.0 if side >= 0 else -1.0
        self.n_push, self.ret_cmd, self.floor, self.wind, self.ret_end, self.max_bank = n_push, ret_cmd, floor_ft, wind, ret_end, max_bank
        self.phase, self.k, self.peak = "T", 0, 0.0

    def step(self, me):
        s = self.s
        phi = math.degrees(me[9]) * s
        h, hd = me[2] / FT, me[5] / FT
        self.k += 1
        self.peak = max(self.peak, phi)
        if self.phase == "T":                          # 먼저 그쪽으로 돌고 있어야 롤 운동량이 붙는다
            if phi >= 65.0 or self.k > 24:
                self.phase, self.k = "U", 0
            else:
                return 30.0 * s, "run"
        if self.phase == "U":
            if phi <= 0.0 or self.k > 24:
                self.phase, self.k = "W", 0
            else:
                return -3.5 * s, "run"
        if self.phase == "W":
            if phi <= self.wind:
                self.phase, self.k = "F0", 0
            elif self.k > 30:
                return 30.0 * s, "fail"
            else:
                return -30.0 * s, "run"
        if self.phase == "F0":
            if self.k > 3:
                self.phase, self.k = "F", 0
            else:
                return 3.5 * s, "run"
        if self.phase == "F":
            if phi >= 88.0:
                self.phase, self.k = "P", 0
            elif self.k > 34:
                return 30.0 * s, "fail"
            else:
                return 30.0 * s, "run"
        if self.phase == "P":
            if phi >= self.n_push:                       # n_push = 이 뱅크까지 민다
                self.phase, self.k = "R", 0
            elif self.k > 14 and phi < 100.0:
                return 30.0 * s, "fail"
            else:
                return -30.0 * s, "run"
        if self.phase == "R":
            low = (h + hd * (0.35 + abs(phi) / 200.0) - hd * hd / 250.0) < self.floor and hd < 0
            if phi <= self.ret_end:
                return 30.0 * s, "done"
            if low or phi > self.max_bank:
                return 30.0 * s, "run"
            return self.ret_cmd * s, "run"
        return 30.0 * s, "done"


import sys
sys.path.insert(0, "C:/aircombat-rl-private/student")
sys.path.insert(0, "C:/aircombat-rl-private")
sys.path.insert(0, "C:/aircombat-rl-private/student/test")


def run(job):
    t0, v0, n_push, ret_cmd = job
    import measure_overbank as M
    from aircombat_gym.wvr.obs import _aircraft
    ac = M.fresh(t0, v0)
    for _ in range(40):
        ac.step(30.0, 20.0 if ac.state.v_kt < v0 else -20.0, 0.0)
    d = Dive2(1.0, n_push, ret_cmd)
    psi0 = ac.state.psi
    k, st, hmin_d = 0, "run", 1e9
    while st == "run" and k < 300:
        cmd, st = d.step(_aircraft(ac.state))
        ac.step(cmd, 20.0 if ac.state.v_kt < v0 else -20.0, 0.0)
        k += 1
    if st != "done":
        return job, None
    t_done, h_done, th_done = k / 20, ac.state.h_ft, math.degrees(ac.state.theta)
    hmin, tmin = 1e9, 0
    for j in range(160):                        # 날개 펴고 당겨 올리기
        ac.step(1e-3, 20.0, 0.0)
        if ac.state.h_ft < hmin:
            hmin, tmin = ac.state.h_ft, (k + j) / 20
    return job, (t_done, d.peak, h_done - 20000, th_done, hmin - 20000, tmin, math.degrees(M._wrap(ac.state.psi - psi0)))



if __name__ == "__main__":
    import multiprocessing as mp
    jobs = [(t0, v, n, rc) for t0 in (24, 30, 38) for v in (495, 505) for n, rc in ((118, 3.5), (126, 3.5), (134, 3.5), (126, 30.0), (134, 30.0))]
    with mp.get_context("spawn").Pool(12) as pool:
        res = dict(pool.map(run, jobs))
    print("경과 속도 | 밀기 스텝·되돌림 명령 | 끝 [s] 최대 뱅크 끝 고도 끝 피치 | 바닥 [ft] 바닥 시각 [s] 기수 변화")
    for j in jobs:
        r = res[j]
        print(f"  {j[0]:2d} {j[1]} | {j[2]} {j[3]:4.1f} | " + ("못 넘김" if r is None else f"{r[0]:.2f} {r[1]:.0f} {r[2]:+.0f} {r[3]:+.0f} | {r[4]:+.0f} {r[5]:.2f} {r[6]:+.0f}"))
