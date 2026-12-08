"""학습 고정 상대 졸업 판정 (11-25 사용자: 고정 상대에게 100 % 가 계속 나오면 학습에서 빼 재검증으로 -- 성능 퇴화 감시).

python graduate.py <league.json> <상태 json>  ->  졸업할 태그를 한 줄씩 출력 (rival_<이름> 또는 bt / bt2).
기준: 최근 창(league form, 2 만 판) 점수(승 + 무 0.5) >= 0.995 이고 창이 다 찼을 때, 연속 STREAK 번 확인.  ace 는 뺀다.
"""
import json, sys
TH, NMIN, STREAK = 0.9995, 19_000, 10   # 11-25 사용자: 3 번은 너무 짧다, 10 번 연속 (10 분 간격 = 약 100 분)  -- 11-25 사용자: 승률 100 % (2 만 판에 진 판 · 무승부 몇 판이 섞이는 건 0.9995 = 표시 100.0 % 로 본다)
lg, sp = sys.argv[1], sys.argv[2]
st = json.load(open(lg, encoding="utf-8"))
mem = {m["mid"]: m for m in st["members"]}
try: streak = json.load(open(sp, encoding="utf-8"))
except Exception: streak = {}
new = {}
for k, v in (st.get("form") or {}).items():
    m = mem.get(int(k))
    if not m or m.get("retired_it", -1) >= 0: continue
    # 검증에서 고정으로 옮겨 온 상대만 졸업한다 (11-25 사용자: "고정에서만 재검증으로") -- 착취자 옛 판(rival_exp_*) 과 bt · bt2.
    # 처음부터 라이벌이던 c512 · 연습1 · 연습2 와 ace 는 졸업 없이 학습에 남는다.
    if not (m["kind"] == "script" or m["tag"].startswith("rival_exp_")): continue
    n = sum(b for a, b in v); s = sum(a for a, b in v)
    if n >= NMIN and s / n >= TH:
        new[m["tag"]] = streak.get(m["tag"], 0) + 1
json.dump(new, open(sp, "w", encoding="utf-8"))
for t, c in new.items():
    if c >= STREAK: print(t)
