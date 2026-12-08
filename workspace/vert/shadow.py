"""리플레이에서 '그림자 다이브' 찾기: 꼬리를 잡힌 쪽이 고도를 떨어뜨려 벗어난 뒤 역으로 꼬리를 잡는 장면."""
import json, glob, math, sys
def ata(px, py, ph, psi, th, qx, qy, qh):
    dx, dy, dz = qx-px, qy-py, qh-ph
    r = math.sqrt(dx*dx+dy*dy+dz*dz) or 1e-6
    nx, ny, nz = math.sin(psi), math.cos(psi), math.sin(th)
    n = math.sqrt(nx*nx+ny*ny+nz*nz)
    return math.degrees(math.acos(max(-1, min(1, (dx*nx+dy*ny+dz*nz)/(r*n))))), r
hits = []
files = glob.glob(r"C:\aircombat-ab\**\replays\*.json", recursive=True)
for f in files:
    try: d = json.load(open(f))
    except Exception: continue
    C = {c: i for i, c in enumerate(d["cols"])}; F = d["frames"]
    if len(F) < 50: continue
    dt = F[1][0] - F[0][0]
    for side, o in (("own", "opp"), ("opp", "own")):
        g = lambda fr, k: fr[C[f"{side}_{k}"]]
        e = lambda fr, k: fr[C[f"{o}_{k}"]]
        i = 0
        while i < len(F):
            fr = F[i]
            a_foe, r = ata(e(fr,"x"), e(fr,"y"), e(fr,"h"), e(fr,"psi"), e(fr,"theta"), g(fr,"x"), g(fr,"y"), g(fr,"h"))
            a_me, _ = ata(g(fr,"x"), g(fr,"y"), g(fr,"h"), g(fr,"psi"), g(fr,"theta"), e(fr,"x"), e(fr,"y"), e(fr,"h"))
            if a_foe < 30 and r < 2500 and a_me > 120:          # 꼬리를 잡힘
                h0 = g(fr, "h"); j_end = min(len(F), i + int(12/dt))
                seg = F[i:j_end]; hmin = min(g(x, "h") for x in seg)
                drop_ft = (h0 - hmin) / 0.3048
                if drop_ft >= 200:
                    jm = i + min(range(len(seg)), key=lambda q: g(seg[q], "h"))
                    for k in range(jm, min(len(F), jm + int(25/dt))):
                        x = F[k]
                        am, rr = ata(g(x,"x"), g(x,"y"), g(x,"h"), g(x,"psi"), g(x,"theta"), e(x,"x"), e(x,"y"), e(x,"h"))
                        af, _ = ata(e(x,"x"), e(x,"y"), e(x,"h"), e(x,"psi"), e(x,"theta"), g(x,"x"), g(x,"y"), g(x,"h"))
                        if am < 30 and rr < 2500 and af > 90:     # 역으로 꼬리를 잡음
                            hits.append(dict(file=f, side=side, t_tailed=round(fr[0],1), drop_ft=round(drop_ft),
                                             dev_ft=round((6096-hmin)/0.3048), t_reverse=round(x[0],1),
                                             outcome=d["meta"].get("outcome"), opp=d["meta"].get("opponent")))
                            break
                    i += int(15/dt); continue
            i += 1
print(len(files), "files", len(hits), "hits")
for h in sorted(hits, key=lambda h: h["t_tailed"])[:40]: print(json.dumps(h, ensure_ascii=False))
