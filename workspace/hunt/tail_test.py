"""꼬리 잡힌 출발 시험: 우리 (빨강) 가 앞, 상대가 d m 뒤에서 우리를 겨눈 채 시작.
    python tail_test.py <모델 zip> <상대 스펙,...> [판 수 12] [거리 m 2000]
판마다: 결과, 20 초 안에 맞은 체력, 끝 체력, 역전 시각 (내 ATA < 45 · 상대 ATA > 90 · 3 km 안), 상대 조준 이탈 시각 (상대 ATA > 60), 최저 고도."""
import sys, math
sys.path.insert(0, r"C:\aircombat-rl-private\student"); sys.path.insert(0, r"C:\aircombat-rl-private")
import multiprocessing as mp
ROWS = []
HOOK = False


def one(job):
    global HOOK
    import my_env_config, my_h2h
    from my_env_config import Initial
    seed, me, opp, dist = job
    if not HOOK:
        orig = my_env_config.Task.step

        def step(self, a):
            r = orig(self, a); i = r[4]
            A, B = self._combat.ac["red"].state, self._combat.ac["blue"].state
            los = math.atan2(B.x - A.x, B.y - A.y)                     # 빨강 -> 파랑 방위 (진행 방향 = (sin, cos))
            w = lambda v: abs((v + math.pi) % (2 * math.pi) - math.pi)  # noqa: E731
            ata_r = math.degrees(w(los - A.track)); ata_b = math.degrees(w(los + math.pi - B.track))
            rng_ = math.hypot(B.x - A.x, B.y - A.y)
            # 상대 3D 기수각 (기수 = (sin psi, cos psi, sin theta), GPU combat.look_batch 와 같은 꼴)
            dx, dy, dz = A.x - B.x, A.y - B.y, A.h - B.h
            nx, ny, nz = math.sin(B.psi), math.cos(B.psi), math.sin(B.theta)
            c = (dx * nx + dy * ny + dz * nz) / max(1e-6, math.sqrt(dx * dx + dy * dy + dz * dz) * math.sqrt(nx * nx + ny * ny + nz * nz))
            ata_b3 = math.degrees(math.acos(max(-1.0, min(1.0, c))))
            hb = math.degrees(w(math.atan2(dx, dy) - B.psi))
            ROWS.append((rng_, ata_r, ata_b, float(i["own_health"]), float(i["opp_health"]), A.h_ft, hb, ata_b3))
            return r
        my_env_config.Task.step = step

        def arena(self, rng, s):
            psi = rng.uniform(0, 360)
            d = self._tail_d
            bx, by = -math.sin(math.radians(psi)) * d, -math.cos(math.radians(psi)) * d   # 진행 방향 (sin, cos) 의 반대 = 뒤
            ic = Initial("tail", ((0.0, 0.0), (bx, by)), (psi, psi), (470.0, 470.0), (s.alt_ft, s.alt_ft))
            self.swapped = False
            return ic, self._foe_for(rng, s)
        my_env_config.Task._arena = arena
        HOOK = True
    my_env_config.Task._tail_d = dist
    ROWS.clear()
    out, t, _ = my_h2h._play((seed, me, opp, True, True))
    return out, list(ROWS)


if __name__ == "__main__":
    me = sys.argv[1]; opps = sys.argv[2].split(","); n = int(sys.argv[3]) if len(sys.argv) > 3 else 12
    dist = float(sys.argv[4]) if len(sys.argv) > 4 else 2000.0
    jobs = [(55000 + s, me, o, dist) for o in opps for s in range(n)]
    with mp.Pool(4) as p:
        res = p.map(one, jobs)
    from collections import defaultdict
    agg = defaultdict(list)
    for (seed, _, o, _), (out, rows) in zip(jobs, res):
        h20 = 1.0 - min(r[3] for r in rows[:400])
        rev = next((k / 20 for k, r in enumerate(rows) if r[0] < 3000 and r[1] < 45 and r[2] > 90), None)
        esc = next((k / 20 for k, r in enumerate(rows) if r[2] > 60), None)
        vsh = sum(1 for r in rows if r[0] < 2500 and r[6] < 30 and r[7] > 30 and r[5] < 20000) / 20.0   # 수직으로 원뿔 밖 (초)
        agg[o].append((out, h20, rows[-1][3], rev, esc, min(r[5] for r in rows), vsh))
    for o, L in agg.items():
        name = o.replace("\\", "/").split("/")[-1].replace(".zip", "")
        k = sum(x[0] == "kill" for x in L); d = sum(x[0] == "died" for x in L)
        revs = [x[3] for x in L if x[3] is not None]; escs = [x[4] for x in L if x[4] is not None]
        print(f"  {name:16s} 승 {k:2d} 패 {d:2d} 무 {len(L) - k - d:2d} | 20초 안 맞은 체력 평균 {sum(x[1] for x in L) / len(L):.2f} "
              f"(0 인 판 {sum(x[1] < 0.01 for x in L)}/{len(L)}) | 조준 이탈 {len(escs)}/{len(L)} 평균 {sum(escs) / max(1, len(escs)):4.1f}s "
              f"| 역전 {len(revs)}/{len(L)} 평균 {sum(revs) / max(1, len(revs)):4.1f}s | 최저 고도 {min(x[5] for x in L):6.0f} "
              f"| 수직 원뿔 빠짐 판당 {sum(x[6] for x in L) / len(L):4.1f}s ({sum(x[6] > 0.5 for x in L)}/{len(L)} 판)")
