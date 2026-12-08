import json, glob, math, sys
sys.path.insert(0, r"C:\aircombat-ab\vert")
from shadow import ata
H = {0: "L", 1: "-", 2: "R"}; S = {0: "v", 1: ".", 2: "^"}
for f in sorted(glob.glob(r"C:\aircombat-ab\vert\shadow_examples\*.json")):
    d = json.load(open(f)); C = {c:i for i,c in enumerate(d["cols"])}; F = d["frames"]; dt = F[1][0]-F[0][0]
    for s, o in (("own","opp"),("opp","own")):
        G = lambda x,k: x[C[f"{s}_{k}"]]; E = lambda x,k: x[C[f"{o}_{k}"]]
        hs = [G(x,"h") for x in F]; lo = (6096-min(hs))/0.3048
        if not (300 <= lo <= 1000): continue
        st = next(i for i,x in enumerate(F) if G(x,"h") < 6096-100*0.3048)
        k = hs.index(min(hs)); a0 = max(0, st-int(8/dt)); a1 = min(len(F), k+int(10/dt))
        print(f"\n## {f.split(chr(92))[-1]} side={s} drop={lo:.0f}ft start={F[st][0]:.1f}s bottom={F[k][0]:.1f}s  stride={d['stride']} dt={dt}")
        line = []
        for i in range(a0, a1):
            x = F[i]; a = int(G(x,"a")); hd, sp = divmod(a, 3)
            af, r = ata(E(x,"x"),E(x,"y"),E(x,"h"),E(x,"psi"),E(x,"theta"),G(x,"x"),G(x,"y"),G(x,"h"))
            am, _ = ata(G(x,"x"),G(x,"y"),G(x,"h"),G(x,"psi"),G(x,"theta"),E(x,"x"),E(x,"y"),E(x,"h"))
            if (i - a0) % int(1/dt) == 0:
                v = None
                print(f"t={x[0]:6.1f} dh={(G(x,'h')-6096)/0.3048:6.0f}ft bank={math.degrees(G(x,'phi')):5.0f} pitch={math.degrees(G(x,'theta')):4.0f} | 상대가나 {af:4.0f} 내가상대 {am:4.0f} r={r:5.0f}")
            line.append(H[hd]+S[sp])
        # 행동열 (1 문자쌍 = 한 프레임)
        print("행동:", " ".join("".join(line[j:j+int(1/dt)]) for j in range(0, len(line), int(1/dt))))
