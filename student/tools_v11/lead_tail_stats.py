# 앞설 때 (체력 0.02 넘게) 꼬리 · 정면 · 쫓김 시간 비율과 판 결과 -- 이터 구간별 (학습 재생, 라이벌 판).  12-01 사용자 "앞서면 꼬리 잡고 버티기" 효과 측정
import json, os, collections, sys
import numpy as np
SPI = 50505050112 / 13060
os.chdir("C:/aircombat-ab/hunt/s68/s68")
eps = [json.loads(l) for l in open("episodes_0.jsonl", encoding="utf-8") if '"replay": "ep_' in l]
eps = [e for e in eps if os.path.exists("replays/" + e["replay"]) and e["opponent"].startswith("rival")]
W = collections.defaultdict(lambda: collections.defaultdict(float))
for e in eps:
    b = int((e["step"] / SPI) // 300) * 300
    r = json.load(open("replays/" + e["replay"], encoding="utf-8")); c = {k: i for i, k in enumerate(r["cols"])}
    F = np.array(r["frames"], dtype=float)
    if len(F) < 10: continue
    dx = F[:, c["opp_x"]] - F[:, c["own_x"]]; dy = F[:, c["opp_y"]] - F[:, c["own_y"]]; dz = F[:, c["opp_h"]] - F[:, c["own_h"]]
    R = np.sqrt(dx * dx + dy * dy + dz * dz) + 1e-6; los = np.stack([dx, dy, dz], 1) / R[:, None]
    def fwd(p):
        ps = F[:, c[p + "_psi"]]; th = F[:, c[p + "_theta"]]; return np.stack([np.cos(th) * np.sin(ps), np.cos(th) * np.cos(ps), np.sin(th)], 1)
    ata = np.degrees(np.arccos(np.clip((fwd("own") * los).sum(1), -1, 1))); oata = np.degrees(np.arccos(np.clip((fwd("opp") * -los).sum(1), -1, 1)))
    lead = (F[:, c["own_health"]] - F[:, c["opp_health"]]) > 0.02
    P0 = np.stack([F[:, c["own_x"]], F[:, c["own_y"]], F[:, c["own_h"]]], 1); P1 = np.stack([F[:, c["opp_x"]], F[:, c["opp_y"]], F[:, c["opp_h"]]], 1)
    dtf = np.r_[np.diff(F[:, c["t"]]), np.nan]; dtf[dtf <= 0] = np.nan
    v0 = np.r_[np.linalg.norm(np.diff(P0, axis=0), axis=1), np.nan] / dtf / 0.514444; v1 = np.r_[np.linalg.norm(np.diff(P1, axis=0), axis=1), np.nan] / dtf / 0.514444
    w = W[b]; w["games"] += 1; w["lead_f"] += lead.sum()
    lt = lead & (ata < 60) & (oata > 90) & (R < 3000)
    rdot = np.r_[0.0, np.diff(R)] / np.nan_to_num(np.r_[0.05, dtf[:-1]], nan=0.05)
    # 제어 구역 (plugin K_CTRL_LEAD 와 같은 경계): 상대 바로 뒤 (상대 ATA > 140) · 내가 겨눔 (내 ATA < 30) · 500 ~ 1,500 m · |거리 변화| < 15 m/s
    cz = lead & (oata > 140) & (ata < 30) & (R > 500) & (R < 1500) & (np.abs(rdot) < 15)
    w["cz"] += cz.sum()
    rc = np.diff(np.r_[0, cz.astype(int), 0]); cs, ce = np.where(rc == 1)[0], np.where(rc == -1)[0]
    for a_, b_ in zip(cs, ce):
        w["cz_n"] += 1; w["cz_s"] += (b_ - a_) * 0.05
        nxt = slice(b_, min(len(F), b_ + 200))           # 제어를 잃은 뒤 10 초 안에 상대가 꺾어 나를 보면 (상대 ATA < 90) = 턴 기회를 줬다
        if b_ < len(F) and (oata[nxt] < 90).any(): w["cz_turn"] += 1
    w["tail"] += lt.sum()
    dv = np.abs(v0 - v1)[lt]; dv = dv[np.isfinite(dv)]
    w["dv_sum"] += dv.sum(); w["dv_n"] += len(dv); w["dv_ok"] += (dv <= 25).sum()
    runs = np.diff(np.r_[0, lt.astype(int), 0]); st_, en_ = np.where(runs == 1)[0], np.where(runs == -1)[0]
    for a_, b_ in zip(st_, en_):
        w["seg_n"] += 1; w["seg_s"] += (b_ - a_) * 0.05
    w["head"] += (lead & (ata < 45) & (oata < 45) & (R < 4000)).sum()
    w["chased"] += (lead & (oata < 45) & (ata > 90) & (R < 4000)).sum()
    if lead.any():
        w["lead_games"] += 1; w["lead_" + e["outcome"]] += 1
for b in sorted(W):
    w = W[b]; lf = max(1, w["lead_f"]); lg = max(1, w["lead_games"])
    print(f"{b:6d} 판 {int(w['games']):4d} | 앞선 시간 중: 꼬리 {w['tail']/lf:5.1%} 정면 {w['head']/lf:5.1%} 쫓김 {w['chased']/lf:5.1%} | "
          f"제어 구역 {w['cz']/lf:5.1%} · 한 번 {w['cz_s']/max(1,w['cz_n']):4.1f} 초 · 잃고 10 초 안에 상대가 돌아섬 {w['cz_turn']/max(1,w['cz_n']):4.0%} | "
          f"꼬리 중 속도차 {w['dv_sum']/max(1,w['dv_n']):4.0f} kt (25 kt 안 {w['dv_ok']/max(1,w['dv_n']):4.0%}) · 꼬리 한 번 평균 {w['seg_s']/max(1,w['seg_n']):4.1f} 초 | "
          f"한 번이라도 앞선 판 {int(w['lead_games'])}: 격추 {w['lead_kill']/lg:4.0%} 시간초과 {w['lead_timeout']/lg:4.0%} 피격 {w['lead_died']/lg:4.0%} 동시 {w['lead_mutual']/lg:4.0%}")
