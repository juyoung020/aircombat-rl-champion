"""대회 한 대진 5 판 채점 (교수님 match.py · fleeing.judge 규칙) -- swiss.py · h2h.py 가 같이 쓴다.

서버 기록 (val_kernel `AIRCOMBAT_MATCH_RECORD`) 판 하나 = [끝 까닭 K/Q/T, 결과 W/L/D (개체 좌석 기준), 끝 시각, 체력 0 · 1, 도주 채운 시각 0 · 1].
짝 대결 6 판 (출발 3 x 좌석 2): 0 나란히 (개체 서쪽) · 1 나란히 바꿈 · 2 추격 (개체가 뒤) · 3 추격 바꿈 · 4 정면 (개체 서쪽) · 5 정면 바꿈.
"""
FORGIVEN = 1                     # 대진에서 팀마다 첫 도주 판은 봐준다 (config.yaml flee.forgiven)
FLIP = {"W": "L", "L": "W", "D": "D"}


def as_red(rows6, me_red: bool = True) -> list:
    """6 판 기록 -> red 기준 비행 순서 5 판 (나란히 · 나란히 바꿈 · 추격 · 추격 바꿈 · 정면).
    me_red=False 면 상대가 red -- 자리 바꾼 판이 red 의 앞 판이 되고 정면은 바꾼 판 (5), 기록은 상대 쪽에서 본 것으로."""
    if me_red:
        return [list(rows6[g]) for g in (0, 1, 2, 3, 4)]
    out = []
    for g in (1, 0, 3, 2, 5):
        why, res, et, h0, h1, f0, f1 = rows6[g]
        out.append([why, FLIP[res], et, h1, h0, f1, f0])
    return out


def judge(rows):
    """red 기준 5 판 (비행 순서) -> [(결과 W/L/D, 끝 까닭 K/Q/T/F, red 도주 봐줌, blue 도주 봐줌)].
    봐준 판은 끝까지 난다 (기록 그대로), 벌받는 판은 시계를 채운 순간 그 팀 패 (같은 순간 둘 다면 무)."""
    cnt = [0, 0]; out = []
    for g in range(5):
        why, res, et, h0, h1, f0, f1 = rows[g]
        fills = [f0 if f0 >= 0 else None, f1 if f1 >= 0 else None]
        pen = [s for s in (0, 1) if fills[s] is not None and cnt[s] >= FORGIVEN]
        end_t = et
        penal = []
        if pen:
            tp = min(fills[s] for s in pen)
            if tp <= et:
                penal = [s for s in pen if fills[s] == tp]
                end_t = tp
                why = "F"
                res = "D" if len(penal) == 2 else ("L" if penal[0] == 0 else "W")
        fled = [fills[s] is not None and fills[s] <= end_t for s in (0, 1)]
        forg = [fled[s] and s not in penal for s in (0, 1)]
        for s in (0, 1):
            cnt[s] += int(fled[s])
        out.append((res, why, int(forg[0]), int(forg[1])))
    return out


def match_result(js):
    """판정 뒤 5 판 -> (red 판 승, 무, 패, red 경기 점수 2 / 1 / 0)."""
    w = sum(r == "W" for r, *_ in js); l = sum(r == "L" for r, *_ in js)
    return w, 5 - w - l, l, (2 if w > l else (0 if l > w else 1))
