"""나란히 후보 GPU 빠른 판정 (12-03 23:1x 사용자 "최신 이터 GPU 로 엄청 빠르게"): val_loop 검증 상대 (팀6 · 고정 · bt) 와 나란히 출발만, 결정론, 같은 씨앗.
    python abeam_gpu.py <zip> ... -> 표 (승/패/무, 팀6, bt 빼고)"""
import os, sys, re, glob, json
from pathlib import Path
S = Path("C:/aircombat-rl-private/student"); sys.path[:0] = [str(S), str(S / "gpu")]
H = Path("C:/aircombat-ab/hunt")
sys.path.insert(0, str(H / "hybrid"))
from headon_hunt import grid_of
zips = [z.replace("\\", "/") for z in sys.argv[1:]]
g = grid_of(zips[0])
for line in (H / "s68" / "train.sh").read_text(encoding="utf-8").splitlines():
    m = re.match(r"^export (AIRCOMBAT_[A-Z0-9_]+)=(.*?)(\s+#.*)?$", line)
    if m and not re.search(r"RIVAL_|MATCH5_|REST_|EXP_|CONT_FIT|ACTION_GRID", m.group(1)):
        os.environ[m.group(1)] = m.group(2).strip().strip("'\"")
SP = os.environ.get("SPAWN", "abeam")
os.environ.update(**{"abeam": dict(AIRCOMBAT_MATCH5_P="0"), "behind": dict(AIRCOMBAT_MATCH5_P="1", AIRCOMBAT_MATCH5_HEADON_P="0", AIRCOMBAT_MATCH5_SIDE_P="0"), "ahead": dict(AIRCOMBAT_MATCH5_P="1", AIRCOMBAT_MATCH5_HEADON_P="0", AIRCOMBAT_MATCH5_SIDE_P="1"), "headon": dict(AIRCOMBAT_MATCH5_P="1", AIRCOMBAT_MATCH5_HEADON_P="1", AIRCOMBAT_MATCH5_SIDE_P="0.5")}[SP])
os.environ.update(AIRCOMBAT_MATCH5_EXACT_P="0.5", AIRCOMBAT_TAIL_START_P="0", AIRCOMBAT_RAND_START_P="0",
                  AIRCOMBAT_REWARD_FILE=str(H / "reward_v105" / "reward.yaml"), AIRCOMBAT_REWARD_PLUGIN=str(H / "reward_v105" / "plugin_v10.py"))
os.environ["AIRCOMBAT_ACTION_GRID"], os.environ["AIRCOMBAT_ACTION_FACTOR"] = g
opps = [(Path(z).stem, z.replace("\\", "/")) for z in sorted(glob.glob("C:/aircombat-ab/comp/results/round3.zips/*.zip"))]
opps += [("bt3", "bt3"), ("bt4", "bt4")]
opps += [("고정_" + Path(z).stem, z.replace("\\", "/")) for z in sorted(glob.glob(str(H / "x512" / "rivals" / "*.zip")))]
opps += [("bt2", "bt2")]
from gpu import val_kernel as VK
gnt = VK.Gauntlet(zips, opps, int(os.environ.get("GAMES", "32")), "cuda")
out = gnt.run(zips, 90000)
print(f"상대 {len(opps)} x 32 판, {SP} 만, 씨앗 90000")
print(f"{'모델':22s} {'전체 승/패/무 %':>20s} {'팀6 승/패/무':>16s} {'bt 빼고 승/패/무 %':>22s}")
for z in zips:
    r = out[z]
    def agg(keep):
        W = D = L = 0
        for o, (w, d, l) in r.items():
            if keep(o): W += w; D += d; L += l
        n = max(W + D + L, 1); return W, L, D, n
    W, L, D, n = agg(lambda o: True); tW, tL, tD, tn = agg(lambda o: o.startswith("team")); bW, bL, bD, bn = agg(lambda o: not o.startswith("bt"))
    print(f"{Path(z).stem:22s} {100*W/n:5.1f}/{100*L/n:4.1f}/{100*D/n:4.1f}   {tW:3d}/{tL:2d}/{tD:2d}   {100*bW/bn:5.1f}/{100*bL/bn:4.1f}/{100*bD/bn:4.1f}")
