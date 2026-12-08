# 꼬리 자리 (내 ATA < 45, 상대 ATA > 120) 에서 거리 · 접근 속도 · 내 속도, 체력 앞섬 / 아님, 이터 구간별
import json, os, collections, numpy as np
SPI = 50505050112 / 13060
os.chdir("C:/aircombat-ab/hunt/s68/s68")
eps = [json.loads(l) for l in open("episodes_0.jsonl", encoding="utf-8") if '"replay": "ep_' in l]
eps = [e for e in eps if os.path.exists("replays/" + e["replay"]) and e["step"] / SPI >= 14700]
W = collections.defaultdict(lambda: collections.defaultdict(list))
for e in eps:
    b = int((e["step"] / SPI) // 300) * 300
    r = json.load(open("replays/" + e["replay"], encoding="utf-8")); c = {k: i for i, k in enumerate(r["cols"])}
    F = np.array(r["frames"], dtype=float)
    if len(F) < 10: continue
    dx = F[:, c["opp_x"]] - F[:, c["own_x"]]; dy = F[:, c["opp_y"]] - F[:, c["own_y"]]; dz = F[:, c["opp_h"]] - F[:, c["own_h"]]
    R = np.sqrt(dx*dx + dy*dy + dz*dz) + 1e-6; los = np.stack([dx, dy, dz], 1) / R[:, None]
    def fwd(p):
        ps = F[:, c[p+"_psi"]]; th = F[:, c[p+"_theta"]]; return np.stack([np.cos(th)*np.sin(ps), np.cos(th)*np.cos(ps), np.sin(th)], 1)
    ata = np.degrees(np.arccos(np.clip((fwd("own")*los).sum(1), -1, 1))); oata = np.degrees(np.arccos(np.clip((fwd("opp")*-los).sum(1), -1, 1)))
    dtf = np.r_[np.diff(F[:, c["t"]]), np.nan]; dtf[dtf <= 0] = np.nan
    P0 = np.stack([F[:, c["own_x"]], F[:, c["own_y"]], F[:, c["own_h"]]], 1); P1 = np.stack([F[:, c["opp_x"]], F[:, c["opp_y"]], F[:, c["opp_h"]]], 1)
    v0 = np.r_[np.linalg.norm(np.diff(P0, axis=0), axis=1), np.nan] / dtf / 0.514444
    v1 = np.r_[np.linalg.norm(np.diff(P1, axis=0), axis=1), np.nan] / dtf / 0.514444
    rdot = np.r_[np.diff(R), np.nan] / dtf
    lead = (F[:, c["own_health"]] - F[:, c["opp_health"]]) > 0.02
    tail = (ata < 45) & (oata > 120) & (R < 4000) & np.isfinite(rdot) & np.isfinite(v0)
    for k, m in (("앞섬", tail & lead), ("안앞섬", tail & ~lead)):
        W[(b, k)]["R"] += list(R[m]); W[(b, k)]["rdot"] += list(rdot[m]); W[(b, k)]["v0"] += list(v0[m]); W[(b, k)]["v1"] += list(v1[m])
    W[(b, "판")]["n"].append(1)
for (b, k) in sorted(W):
    if k == "판": continue
    w = W[(b, k)]; R_ = np.array(w["R"]); rd = np.array(w["rdot"]); v0 = np.array(w["v0"]); v1 = np.array(w["v1"])
    if len(R_) < 50: continue
    print(f"{b:6d} {k:4s} 프레임 {len(R_):6d} | 거리 중앙 {np.median(R_):5.0f} m · 500 m 안 {np.mean(R_<500):4.0%} · 500~1,000 {np.mean((R_>=500)&(R_<1000)):4.0%} · 1,000~1,500 {np.mean((R_>=1000)&(R_<1500)):4.0%} · 1,500 밖 {np.mean(R_>=1500):4.0%}"
          f" | 접근 속도 중앙 {-np.median(rd):5.1f} m/s (멀어짐 {np.mean(rd>0):4.0%}) | 내 속도 {np.median(v0):4.0f} kt · 상대 {np.median(v1):4.0f} kt")
