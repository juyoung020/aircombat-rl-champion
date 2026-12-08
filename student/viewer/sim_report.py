"""실험 판 자동 교전 리포트 (12-01 사용자 "엔지니어링 설계자 관점에서 문제 되는 판에 리포트 -- 교전 교범 표준 용어로").

`analyze(frames)` -> {"summary": {...}, "items": [{side, code, ko, en, t0, t1, sev, detail}]}
frames = 실험 기록의 화면 프레임 (`sim_worker._frames`: t, red/blue x · y · alt · hdg · kt · hp · wez).  스텝 0.05 초.

기하 (교범 정의, 각은 도):
  ATA  (Antenna Train Angle)    내 기수와 상대 시선 사이 각 -- 0 = 상대를 정면으로 겨눔
  AA   (Aspect Angle)            상대 꼬리 방향과 나 사이 각 -- 0 = 내가 상대 정6시, 180 = 상대가 나를 정면으로 봄
  HCA  (Heading Crossing Angle)  두 기수 사이 각
  공세 (offensive)  ATA < 60 · AA < 60 · 4 km 안 -- 상대 뒤 반구에서 겨눔.  방어는 그 반대 (상대가 나에게 공세)
선회 성능 기준 (교수님 환경 JSBSim 실측, 20,000 ft): 최대 지속 선회율 약 10.4 도/초 @ 500 kt (코너 속도 부근),
  600 kt 9.3 · 650 kt 8.8 도/초 -- 빠를수록 반경이 커지고 선회율이 떨어진다 (docs/꼬리_선회전_실측.md).
"""
from __future__ import annotations

import numpy as np

DT = 0.05
KT = 0.514444
FT = 0.3048
CORNER_KT = 500.0
#: 사격 구역 리드각 반각 [도] -- GPU 시뮬 `gpu/combat.py` `WEZ_CONE_DEG` · 교수님 환경 `base.py` `wez_cone_deg` 와 같다
WEZ_DEG = 30.0
SIDES = ("red", "blue")
KO = {"red": "빨강", "blue": "파랑"}


def _norm(a):
    return (np.asarray(a) + 540.0) % 360.0 - 180.0


def _segments(mask, min_len):
    """True 가 min_len 스텝 이상 이어진 구간 [(i0, i1)] (i1 은 끝 다음)."""
    m = np.concatenate([[False], np.asarray(mask, bool), [False]])
    d = np.diff(m.astype(int))
    s, e = np.where(d == 1)[0], np.where(d == -1)[0]
    return [(int(a), int(b)) for a, b in zip(s, e) if b - a >= min_len]


def _smooth(x, n):
    if n <= 1 or len(x) < n:
        return np.asarray(x, float)
    k = np.ones(n) / n
    return np.convolve(np.pad(x, (n // 2, n - 1 - n // 2), mode="edge"), k, mode="valid")


def _geom(F):
    t = np.asarray(F["t"], float)
    G = {"t": t, "n": len(t)}
    P = {s: {k: np.asarray(F[s][k], float) for k in ("x", "y", "alt", "hdg", "kt", "hp", "wez")} for s in SIDES}
    dx, dy = P["blue"]["x"] - P["red"]["x"], P["blue"]["y"] - P["red"]["y"]
    r = np.hypot(dx, dy)
    los_rb = np.degrees(np.arctan2(dx, dy))            # 빨강 -> 파랑 시선 방위 (북 0, 시계)
    los_br = los_rb + 180.0
    G["r"] = r
    G["rdot"] = _smooth(np.gradient(r, DT), 20)        # 1 초 평균 거리 변화율 m/s
    G["hca"] = np.abs(_norm(P["red"]["hdg"] - P["blue"]["hdg"]))
    for s, o, los in (("red", "blue", los_rb), ("blue", "red", los_br)):
        q = P[s]
        q["ata"] = np.abs(_norm(los - q["hdg"]))
        q["aa"] = np.abs(_norm(los - P[o]["hdg"]))
        unw = np.unwrap(np.radians(q["hdg"]))
        q["tr"] = _smooth(np.degrees(np.gradient(unw, DT)), 20)      # 선회율 도/초 (부호 = 방향)
        q["dkt"] = _smooth(np.gradient(q["kt"], DT), 20)            # 가감속률 kt/초 (1 초 평균)
        q["off"] = (q["ata"] < 60) & (q["aa"] < 60) & (r < 4000)
        q["wez"] = q["wez"] > 0.5
    for s, o in (("red", "blue"), ("blue", "red")):
        P[s]["dfn"] = P[o]["off"]
    G["P"] = P
    return G


def _item(side, code, ko, en, i0, i1, sev, detail):
    return dict(side=side, code=code, ko=ko, en=en, t0=round(i0 * DT, 1), t1=round(max(i0, i1 - 1) * DT, 1), sev=sev, detail=detail)


def analyze(F) -> dict:
    G = _geom(F)
    n, r, P = G["n"], G["r"], G["P"]
    items = []
    if n < 40:
        return dict(summary={}, items=[])
    for s, o in (("red", "blue"), ("blue", "red")):
        me, op = P[s], P[o]
        # 1. 공세 포기 -- 공세 3 초 이상 뒤 5 초 안에 기수를 돌려 (ATA > 90) 상대가 공세도 아닌데 거리가 벌어진다
        for i0, i1 in _segments(me["off"], 60):
            j = i1
            k = min(n - 1, j + 100)
            turned = np.where(me["ata"][j:k] > 90)[0]
            if len(turned) == 0:
                continue
            jt = j + int(turned[0])
            if op["off"][j:jt + 1].any() or me["hp"][jt] <= 0 or op["hp"][jt] <= 0:
                continue
            k2 = min(n - 1, jt + 200)
            if r[k2] - r[jt] > 1500:
                items.append(_item(s, "release", "공세 포기 (상대 놓아줌)", "Offensive position forfeited (bandit released)",
                                   i0, jt + 1, "high",
                                   f"{(i1 - i0) * DT:.0f} 초 공세 (거리 {r[i1 - 1] / 1000:.1f} km) 뒤 스스로 기수를 돌림 -- 10 초 사이 거리 "
                                   f"{r[jt] / 1000:.1f} -> {r[k2] / 1000:.1f} km.  상대는 위협하지 않았다"))
        # 2. 추격 실패 -- 꼬리 (AA < 45 · ATA < 45) 1.5 ~ 5 km 에서 거리가 벌어지는데 최고 속도 아래
        tail = (me["aa"] < 45) & (me["ata"] < 45) & (r > 1500) & (r < 5000) & (G["rdot"] > 5) & (me["kt"] < 630)
        for i0, i1 in _segments(tail, 100):
            items.append(_item(s, "noclose", "추격 실패 -- 속도 여유 안 씀", "Failure to close (excess energy not committed)",
                               i0, i1, "mid",
                               f"상대 정6시 쪽에서 거리가 {r[i0] / 1000:.1f} -> {r[i1 - 1] / 1000:.1f} km 로 벌어짐, 내 속도 평균 "
                               f"{me['kt'][i0:i1].mean():.0f} kt (최고 650) · 상대 {op['kt'][i0:i1].mean():.0f} kt"))
        # 3. 선회율 열세 -- 둘 다 선회 (6 도/초 넘게) 4 km 안 5 초 이상, 내 선회율이 1.5 도/초 넘게 낮다
        turnfight = (np.abs(me["tr"]) > 6) & (np.abs(op["tr"]) > 6) & (r < 4000)
        for i0, i1 in _segments(turnfight, 100):
            a, b = np.abs(me["tr"][i0:i1]).mean(), np.abs(op["tr"][i0:i1]).mean()
            if b - a < 1.5:
                continue
            v = me["kt"][i0:i1].mean()
            why = ("코너 속도 위 -- 반경이 크고 선회율이 낮다" if v > CORNER_KT + 50 else
                   "코너 속도 아래 -- 에너지 부족" if v < CORNER_KT - 80 else "속도는 코너 부근")
            ang = f", 상대가 각을 얻음 (상대 ATA {op['ata'][i0]:.0f} -> {op['ata'][i1 - 1]:.0f} 도)" if op["ata"][i1 - 1] < op["ata"][i0] - 15 else ""
            items.append(_item(s, "turnrate", "선회율 열세 -- 각을 잃음", "Turn-rate deficit (losing angles)",
                               i0, i1, "high" if ang else "mid",
                               f"선회전 {(i1 - i0) * DT:.0f} 초: 내 선회율 {a:.1f} · 상대 {b:.1f} 도/초, 내 속도 평균 {v:.0f} kt ({why}){ang}"))
        # 4. 이격 / 완전 이탈 -- 기수를 상대 반대로 (ATA > 120) 거리가 10 초 넘게 벌어지고 3 km 밖
        away = (me["ata"] > 120) & (G["rdot"] > 5) & (r > 3000)
        for i0, i1 in _segments(away, 200):
            back = np.where(me["ata"][i1:] < 60)[0]
            lead = me["hp"][i0] - op["hp"][i0]
            tag = f"  (체력 {'우위' if lead > 0.02 else '열세' if lead < -0.02 else '같음'} {me['hp'][i0]:.2f} : {op['hp'][i0]:.2f})"
            if len(back) == 0:            # 판 끝까지 기수를 다시 상대 쪽 (ATA < 60) 으로 안 돌렸다 -- 등지기 구간이 일찍 끝나도 (살짝 틀기 · 감속) 도주다
                items.append(_item(s, "bugout", "완전 이탈 (도주)", "Bugout (complete disengagement)", i0, i1,
                                   "high", f"{(i1 - i0) * DT:.0f} 초 동안 상대를 등지고 멀어져 판 끝 ({(n - i1) * DT:.0f} 초 뒤) 까지 안 돌아옴 -- 거리 "
                                           f"{r[i0] / 1000:.1f} -> {r[i1 - 1] / 1000:.1f} km{tag}"))
            else:
                items.append(_item(s, "extend", "이격 (벌렸다 돌아옴)", "Extension / separation", i0, i1,
                                   "low", f"{(i1 - i0) * DT:.0f} 초 동안 상대를 등지고 {r[i0] / 1000:.1f} -> {r[i1 - 1] / 1000:.1f} km{tag}"))
        # 5. 체력 우위 역전
        lead = me["hp"] - op["hp"]
        ahead = np.where(lead > 0.05)[0]                 # 확실한 우위 (0.05 넘게) 를 잡았다가 판정선 0.02 아래로
        if len(ahead):
            ia = int(ahead[0])
            lost = np.where(lead[ia:] <= 0.02)[0]
            if len(lost):
                il = ia + int(lost[0])
                # 잃은 피해를 받던 때의 기하
                dmg = np.where(np.diff(me["hp"][ia:il + 1]) < 0)[0] + ia
                cause = ""
                if len(dmg):
                    k = int(dmg[0])
                    geo = f"(맞은 때 거리 {r[k] / 1000:.1f} km · 내 ATA {me['ata'][k]:.0f} · AA {me['aa'][k]:.0f} 도)"
                    if me["wez"][k] and op["wez"][k]:
                        cause = f"우세인데 정면 사격 교환을 받아들였다 {geo}"
                    elif me["dfn"][k]:
                        cause = f"상대가 내 뒤에서 겨누는 방어 상황에서 맞았다 {geo}"
                    elif me["aa"][k] > 120 and op["ata"][k] < 30:
                        cause = f"상대 기수 앞에 몸을 내줬다 -- 나는 못 겨누는데 상대만 겨눔 {geo}"
                    else:
                        cause = f"맞은 기하 {geo}"
                items.append(_item(s, "reversal", "체력 우위 역전", "Advantage lost (HP lead reversed)", ia, il + 1, "high",
                                   f"{ia * DT:.0f} 초에 앞섰다가 ({me['hp'][ia]:.2f} : {op['hp'][ia]:.2f}) {il * DT:.0f} 초에 잃음 "
                                   f"({me['hp'][il]:.2f} : {op['hp'][il]:.2f}) -- {cause}"))
        # 6. 오버슈트 -- 꼬리 1 km 안에서 빠르게 붙다가 3 초 안에 상대 앞 · 옆으로 (AA > 90)
        close = (me["aa"] < 45) & (r < 1000) & (G["rdot"] < -40)
        for i0, i1 in _segments(close, 10):
            k = min(n, i1 + 60)
            flip = np.where((me["aa"][i1:k] > 90) & (r[i1:k] < 1200))[0]
            if len(flip):
                items.append(_item(s, "overshoot", "오버슈트 (지나쳐 앞으로)", "Flight-path overshoot", i0, i1 + int(flip[0]) + 1, "mid",
                                   f"꼬리 {r[i0]:.0f} m 에서 {-G['rdot'][i0:i1].mean():.0f} m/s 로 붙다가 상대 앞으로 튀어 나감 -- 공세를 잃음"))
        # 7. 방어 장기화 -- 상대가 내 뒤 (상대 ATA < 30 · AA < 45 · 3 km 안) 에서 8 초 넘게
        dfn = (op["ata"] < 30) & (op["aa"] < 45) & (r < 3000)
        for i0, i1 in _segments(dfn, 160):
            items.append(_item(s, "defensive", "방어 장기화 (6 시 점유 허용)", "Prolonged defensive (bandit at six)", i0, i1, "mid",
                               f"{(i1 - i0) * DT:.0f} 초 동안 상대가 내 정6시 쪽 {r[i0:i1].mean() / 1000:.1f} km 에서 겨눔"))
        # 8. 사격 기회 미전환 -- 1.5 km 안 · ATA < 25 가 2 초 넘게인데 사격 구역 (리드각 `WEZ_DEG` 안) 은 1 초 미만
        opp = (r < 1500) & (r > 150) & (me["ata"] < 25)
        for i0, i1 in _segments(opp, 40):
            w = me["wez"][i0:i1].sum() * DT
            if w < 1.0:
                items.append(_item(s, "noshot", "사격 기회 미전환", "Firing opportunity not converted", i0, i1, "low",
                                   f"{(i1 - i0) * DT:.1f} 초 동안 1.5 km 안에서 기수 25 도 안에 뒀지만 사격 구역 (리드각 {WEZ_DEG:.0f} 도) {w:.1f} 초 -- 리드 추적 부족"))
        # 9. 고도 띠 위험 (700 ft 넘게) · 실격선 근접 (850 ft 넘게 = 실격선 150 ft 안, 실격 직전 포함 -- 짧아도 잡는다)
        exc = np.abs(me["alt"] - 20000.0) > 700
        for i0, i1 in _segments(exc, 1):
            dev = me["alt"][i0:i1] - 20000.0
            j = int(np.abs(dev).argmax())
            m, side_ = abs(float(dev[j])), ("바닥" if dev[j] < 0 else "천장")
            if m > 850:
                items.append(_item(s, "altcrit", "고도 실격선 근접", "Altitude band limit (near disqualification)", i0, i1, "high",
                                   f"{side_} 쪽으로 20,000 ft 에서 {m:.0f} ft 벗어남 -- 실격선 (1,000 ft) 까지 {max(0.0, 1000.0 - m):.0f} ft"))
            elif i1 - i0 >= 10:
                items.append(_item(s, "altitude", "고도 띠 위험", "Altitude band excursion risk", i0, i1, "mid",
                                   f"{side_} 쪽으로 20,000 ft 에서 {m:.0f} ft 벗어남 (실격선 1,000 ft)"))
        # 14. 고속 우위 포기 -- 550 kt 넘고 상대보다 40 kt 이상 빠른데 위협 중 2 초 넘게 급감속 (-10 kt/초 아래, 40 kt 이상 소진)
        bd = (me["dkt"] < -10.0) & (op["ata"] < 60.0) & (r < 3500.0)
        for i0, i1 in _segments(bd, 40):
            if me["kt"][i0] < 550.0 or (me["kt"][i0] - op["kt"][i0]) < 40.0 or (me["kt"][i0] - me["kt"][i1 - 1]) < 40.0:
                continue
            k = min(n - 1, i1 + 60)
            dmg = float(me["hp"][i0] - me["hp"][k])
            hit_tag = f", 직후 피해 {dmg:.2f}" if dmg > 0.02 else ""
            items.append(_item(s, "brakedump", "고속 우위 포기 (급감속)", "Speed advantage dumped (hard braking)",
                               i0, i1, "high" if dmg > 0.02 else "mid",
                               f"속도 {me['kt'][i0]:.0f} kt (상대보다 +{me['kt'][i0] - op['kt'][i0]:.0f} kt) 우위에서 위협 (거리 {r[i0] / 1000:.1f} km · 상대 ATA {op['ata'][i0]:.0f} 도) 중 "
                               f"{(i1 - i0) * DT:.1f} 초 급감속 -> {me['kt'][i1 - 1]:.0f} kt{hit_tag}"))
        # 15. 고속 과선회 -- 540 kt 넘은 채 1.8 km 안에서 2 초 넘게 6 도/초 넘게 돌다 반경이 커져 상대가 안쪽으로 파고들거나 3 초 안 피격
        fw = (me["kt"] > 540.0) & (np.abs(me["tr"]) > 6.0) & (r < 1800.0)
        for i0, i1 in _segments(fw, 40):
            k = min(n - 1, i1 + 60)
            dmg = float(me["hp"][i0] - me["hp"][k])
            ang = (op["ata"][i1 - 1] < op["ata"][i0] - 15.0) and (op["ata"][i1 - 1] < 45.0)
            if not (dmg > 0.02 or ang):
                continue
            hit_tag = f", 피해 {dmg:.2f}" if dmg > 0.02 else ""
            why = (f"상대가 안쪽으로 파고듦 (상대 ATA {op['ata'][i0]:.0f} -> {op['ata'][i1 - 1]:.0f} 도)" if ang else
                   f"고속 큰 반경 선회 중 피격 (상대 ATA {op['ata'][i0]:.0f} -> {op['ata'][i1 - 1]:.0f} 도)")
            items.append(_item(s, "fastwide", "고속 과선회 (반경 과대)", "High-speed wide turn (excess turn radius)",
                               i0, i1, "high" if dmg > 0.02 else "mid",
                               f"근거리 {r[i0]:.0f} m 에서 {me['kt'][i0:i1].mean():.0f} kt 고속 선회 ({np.abs(me['tr'][i0:i1]).mean():.1f} 도/초, 반경 과대) -- {why}{hit_tag}"))
        # 16. 저속 피격 · 에너지 고갈 -- 415 kt 아래 · 상대보다 25 kt 넘게 느린 채 뒤 · 옆 위협 2 초 넘게, 3 초 안 피격 또는 추가 감속 / 390 kt 아래
        le = (me["kt"] < 415.0) & (op["kt"] > me["kt"] + 25.0) & (op["ata"] < 50.0) & (op["aa"] < 90.0) & (r < 3000.0)
        for i0, i1 in _segments(le, 40):
            k = min(n - 1, i1 + 60)
            dmg = float(me["hp"][i0] - me["hp"][k])
            vmin = float(me["kt"][i0:i1].min())
            bleed = float(me["kt"][i0] - me["kt"][i1 - 1])
            if not (dmg > 0.02 or vmin < 390.0 or bleed >= 10.0):
                continue
            why = f", 피해 {dmg:.2f}" if dmg > 0.02 else (f", 추가 감속 {bleed:.0f} kt" if bleed >= 10.0 else ", 에너지 회복 실패")
            items.append(_item(s, "lowenergy", "저속 피격 · 에너지 고갈", "Low-energy trap (energy depleted under threat)",
                               i0, i1, "high" if dmg > 0.02 else "mid",
                               f"저속 ({me['kt'][i0]:.0f} -> 최저 {vmin:.0f} kt, 상대 {op['kt'][i0:i1].mean():.0f} kt) 에서 뒤 · 옆 위협 "
                               f"(거리 {r[i0] / 1000:.1f} km · 상대 ATA {op['ata'][i0]:.0f} 도) {(i1 - i0) * DT:.1f} 초{why}"))
        # 17. 원거리 헛선회 -- 6 km 밖에서 15 초 넘게 270 도 이상 돌며 거리를 0.5 km 도 안 좁힘 (체력 우위 시간 끌기 제외)
        fo = (r > 6000.0) & (np.abs(me["tr"]) > 6.0)
        for i0, i1 in _segments(fo, 300):
            turn_deg = float(np.abs(me["tr"][i0:i1]).sum() * DT)
            lead = float(me["hp"][i0] - op["hp"][i0])
            if turn_deg < 270.0 or r[i1 - 1] < r[i0] - 500.0 or lead > 0.02:
                continue
            items.append(_item(s, "farorbit", "원거리 헛선회", "Far-range idle orbit (no re-engagement)",
                               i0, i1, "high" if lead < -0.02 else "mid",
                               f"원거리 ({r[i0] / 1000:.1f} -> {r[i1 - 1] / 1000:.1f} km) 에서 {(i1 - i0) * DT:.0f} 초 동안 {turn_deg:.0f} 도 선회만 반복 -- "
                               f"재접근 안 함 (체력 {me['hp'][i0]:.2f} : {op['hp'][i0]:.2f})"))
    # 10. 정면 사격 교환 (양쪽)
    both = P["red"]["wez"] & P["blue"]["wez"] & (G["hca"] > 120)
    for i0, i1 in _segments(both, 10):
        k = min(n - 1, i1 + 30)
        dr = P["red"]["hp"][i0] - P["red"]["hp"][k]
        db = P["blue"]["hp"][i0] - P["blue"]["hp"][k]
        items.append(_item("both", "headon", "정면 사격 교환", "High-aspect gun exchange (head-on pass)", i0, i1, "mid",
                           f"서로 사격 구역 {(i1 - i0) * DT:.1f} 초, 피해 빨강 {dr:.2f} · 파랑 {db:.2f}"))
        # 정면 교환에서 0.05 넘게 더 맞은 쪽 -- 손해 보는 교환을 받아들였다
        for sd, mine, theirs in (("red", dr, db), ("blue", db, dr)):
            if mine - theirs > 0.05:
                items.append(_item(sd, "headon_loss", "정면 교환 손해", "Losing head-on exchange", i0, i1, "high",
                                   f"정면 사격 교환에서 내가 {mine:.2f} 맞고 상대는 {theirs:.2f} -- 체력 {P[sd]['hp'][i0]:.2f} : "
                                   f"{P['blue' if sd == 'red' else 'red']['hp'][i0]:.2f} 에서 교환을 받아들였다"))
    # 11. 원 돌기 교착 -- 둘 다 같은 방향 선회 · 1.5 ~ 5 km · 사격 없음 20 초 넘게
    lufb = ((np.sign(P["red"]["tr"]) == np.sign(P["blue"]["tr"])) & (np.abs(P["red"]["tr"]) > 5) & (np.abs(P["blue"]["tr"]) > 5)
            & (r > 1500) & (r < 5000) & ~P["red"]["wez"] & ~P["blue"]["wez"])
    for i0, i1 in _segments(lufb, 400):
        items.append(_item("both", "lufbery", "원 돌기 교착 (러프베리 원)", "Lufbery circle / two-circle stalemate", i0, i1, "mid",
                           f"{(i1 - i0) * DT:.0f} 초 동안 같은 방향으로 돌며 거리 {r[i0:i1].mean() / 1000:.1f} km, 양쪽 다 각을 못 얻음"))
    # 12. 맞은 기하 -- 쪽마다 첫 피격 (격추됐으면 마지막 피격도) 을 6 시 (방어 중) · 옆 · 앞 (스냅샷) 으로.  정면 사격 교환 안의 피격은 `headon` 이 맡는다.
    #     8 초 방어 장기화보다 짧게 끝나는 판 (10 초 안 격추) 도 원인이 하나는 남는다
    for s, o in (("red", "blue"), ("blue", "red")):
        me, op = P[s], P[o]
        hit = np.where(np.diff(me["hp"]) < -1e-6)[0]          # k -> k+1 사이에 맞음 (k 의 기하)
        if not len(hit):
            continue
        dead = me["hp"][-1] <= 0
        picks = [int(hit[0])] + ([int(hit[-1])] if dead and int(hit[-1]) != int(hit[0]) else [])
        seen = set()
        for k in picks:
            if both[k]:
                continue
            six = op["aa"][k] < 45                              # 상대가 내 꼬리 45 도 안
            code = "hit6" if six else "snapshot"
            if code in seen:
                continue
            seen.add(code)
            run = 0
            while k - run - 1 >= 0 and me["dfn"][k - run - 1]:
                run += 1
            when = "첫 피격" if k == picks[0] else "격추 피격"
            geo = f"거리 {r[k]:.0f} m · 상대 ATA {op['ata'][k]:.0f} · 상대가 본 내 AA {op['aa'][k]:.0f} 도 · 속도 {me['kt'][k]:.0f} vs {op['kt'][k]:.0f} kt"
            if six:
                items.append(_item(s, "hit6", "6 시에서 맞음 (방어 중 피격)", "Hit from the six (defensive)", max(0, k - run), k + 1,
                                   "high" if dead else "mid", f"{when} {k * DT:.1f} 초: 상대가 내 뒤에서 ({geo}), 그 전 방어 {run * DT:.1f} 초"))
            else:
                items.append(_item(s, "snapshot", "옆 · 앞에서 맞음 (스냅샷 피격)", "Snapshot hit (high-aspect, off the six)", k, k + 1,
                                   "high" if dead else "mid", f"{when} {k * DT:.1f} 초: 상대가 내 옆 · 앞에서 겨눠 맞힘 ({geo})"))
    # 13. 무교전
    if not (P["red"]["wez"].any() or P["blue"]["wez"].any()) and n * DT > 60:
        items.append(_item("both", "noengage", "교전 없음 (교착)", "No weapons employment (neutral stalemate)", 0, n, "mid",
                           f"{n * DT:.0f} 초 동안 양쪽 다 사격 구역에 한 번도 못 들어감, 최소 거리 {r.min() / 1000:.1f} km"))
    items.sort(key=lambda x: (x["t0"], {"high": 0, "mid": 1, "low": 2}[x["sev"]]))
    summary = {}
    for s in SIDES:
        q = P[s]
        summary[s] = dict(off=round(float(q["off"].mean()), 3), dfn=round(float(q["dfn"].mean()), 3),
                          wez_s=round(float(q["wez"].sum() * DT), 1), kt=round(float(q["kt"].mean())))
    return dict(summary=summary, items=items)


def frames_of(S_, H_, A_, W_, k0: int = 0) -> dict:
    """화면용 프레임 (스텝 k0 부터) -- 빨강 · 파랑 x (x, y, 고도 ft, 기수 도, 속도 kt, 체력, 사격 구역, 기수 델타, 속도 델타).
    S (T, 2, 9) = (x, y, 고도 m, phi, theta, psi, vx, vy, vz) · H (T, 2) · A (T, 2, 2) · W (T, 2)."""
    S_, H_, A_, W_ = (np.asarray(S_, np.float32), np.asarray(H_, np.float32), np.asarray(A_, np.float32), np.asarray(W_, bool))
    v_kt = np.sqrt((S_[:, :, 6:9] ** 2).sum(-1)) / KT
    fr = dict(t=[round((k0 + i) * DT, 2) for i in range(S_.shape[0])])
    for i, s in enumerate(SIDES):
        fr[s] = dict(x=np.round(S_[:, i, 0], 1).tolist(), y=np.round(S_[:, i, 1], 1).tolist(),
                     alt=np.round(S_[:, i, 2] / FT, 1).tolist(),
                     hdg=np.round(np.degrees(S_[:, i, 5]), 2).tolist(), kt=np.round(v_kt[:, i], 1).tolist(),
                     hp=np.round(H_[:, i], 4).tolist(), wez=W_[:, i].astype(int).tolist(),
                     dh=np.round(A_[:, i, 0], 2).tolist(), dv=np.round(A_[:, i, 1], 2).tolist())
    return fr


def frames_np(S_, H_, A_, W_) -> dict:
    """`analyze` 용 프레임 (numpy 그대로 -- 바둑판 수천 판을 리스트로 안 바꾸고 판정)."""
    S_ = np.asarray(S_, np.float32)
    v_kt = np.sqrt((S_[:, :, 6:9] ** 2).sum(-1)) / KT
    fr = dict(t=np.arange(S_.shape[0]) * DT)
    for i, s in enumerate(SIDES):
        fr[s] = dict(x=S_[:, i, 0], y=S_[:, i, 1], alt=S_[:, i, 2] / FT, hdg=np.degrees(S_[:, i, 5]), kt=v_kt[:, i],
                     hp=np.asarray(H_)[:, i], wez=np.asarray(W_)[:, i].astype(float))
    return fr


def board_spawn(meta: dict, c: dict) -> tuple:
    """바둑판 칸 -> (빨강 모델 자리, 파랑 모델 자리) -- `sim_worker.cell_spawn` 과 같은 식."""
    import math
    cen, step = meta["center"], float(meta["step"])
    ch = math.radians(float(cen["hdg"]))
    u, v = c["i"] * step, c["j"] * step
    bx = float(cen["x"]) + v * math.sin(ch) + u * math.cos(ch)
    by = float(cen["y"]) + v * math.cos(ch) - u * math.sin(ch)
    P1 = dict(x=float(cen["x"]), y=float(cen["y"]), hdg=float(cen["hdg"]) % 360.0)
    P2 = dict(x=round(bx + float(c.get("jx", 0.0)), 1), y=round(by + float(c.get("jy", 0.0)), 1),
              hdg=round((float(cen["hdg"]) + float(c["hrel"]) + float(c.get("jh", 0.0))) % 360.0, 2))
    return (P2, P1) if c["swap"] else (P1, P2)


def grid_cell(rec: dict, z, k: int) -> dict:
    """격자 기록 (json 의 rec, npz 의 z) 의 판 k -> 보통 기록과 같은 꼴 {meta, frames} (재생 · 리포트용).
    바둑판 기록은 판들을 이어 붙였다 (`off`), 옛 극좌표 기록은 판마다 같은 길이로 채웠다 (`L`)."""
    m = rec["meta"]
    c = m["cells"][int(k)]
    if "off" in z:
        a, b = int(z["off"][int(k)]), int(z["off"][int(k) + 1])
        fr = frames_of(z["S"][a:b], z["health"][a:b], z["act"][a:b], z["wez"][a:b])
    else:
        L = int(z["L"][int(k)])
        fr = frames_of(z["S"][k, :L], z["health"][k, :L], z["act"][k, :L], z["wez"][k, :L])
    if m.get("layout") == "board":
        rp, bp = board_spawn(m, c)
        gi = dict(i=c["i"], j=c["j"], hrel=c["hrel"], swap=c["swap"], rep=c.get("rep", 0))
    else:
        rp, bp = c["red"], c["blue"]
        gi = {k_: c[k_] for k_ in ("rng", "brg", "hmode", "swap", "rep", "src", "src_k", "back", "t_fork", "pert", "t_ref") if k_ in c}
    red = dict(m["red"], **rp)
    blue = dict(m["blue"], **bp)
    res = dict(c["result"])
    res.setdefault("health", [round(float(fr["red"]["hp"][-1]), 3), round(float(fr["blue"]["hp"][-1]), 3)])   # 칸 기록엔 체력이 없다 -- 판 끝 값
    meta = dict(id=m["id"], no=m["no"], cell=int(k), name=f"{m.get('name') or ''} 격자 #{m['no']}-{k}".strip(), engine="gpu",
                when=m["when"], red=red, blue=blue, t_max=m["t_max"], result=res, report=analyze(fr), grid=gi)
    return dict(meta=meta, frames=fr)

