#!/bin/bash
# 12-02 사용자 "상위 100 개와 제출본 풀리그" -- 두 스위스 합계 상위 100 + 제출본 (rr100_ids.json), 모두가 모두와 한 번,
# 짝마다 red 대진 · blue 대진 두 경기.  격자마다 서버 하나, 끝나면 서버를 끈다.  출력 rr100/ (뷰어 토너먼트 탭 "대회" rr100)
W=/c/aircombat-ab/hunt/swiss_1202
PY="C:/Users/user one/.venvs/aircombat-cu/Scripts/python.exe"
cd /c/aircombat-rl-private/student/tools_v11/swiss
SV_IDS=$W/rr100_ids.json SV_MIN_MODELS=1 SV_BIG_K=2 SV_CAP=3000 PYTHONIOENCODING=utf-8 "$PY" servers.py up
sleep 30
rm -rf $W/rr100
SW_RR=1 SW_ONLY=$W/rr100_ids.json PYTHONIOENCODING=utf-8 "$PY" swiss.py C:/aircombat-ab/hunt/swiss_1202/rr100 > $W/rr100.log 2>&1
PYTHONIOENCODING=utf-8 "$PY" servers.py down
grep "라운드\|실패\|다시 띄움\|풀리그" $W/rr100.log | cut -c1-200 | tail -8
head -30 $W/rr100/swiss_final.txt | cut -c1-230
