#!/bin/bash
# 12-02 사용자 "300 등 안에서 다시 스위스" -- 1 차 스위스 최종 상위 300 (top300_ids.json) 만, 격자마다 서버 하나.  끝나면 서버를 끈다.
W=/c/aircombat-ab/hunt/swiss_1202
PY="C:/Users/user one/.venvs/aircombat-cu/Scripts/python.exe"
cd /c/aircombat-rl-private/student/tools_v11/swiss
SV_IDS=$W/top300_ids.json SV_MIN_MODELS=1 PYTHONIOENCODING=utf-8 "$PY" servers.py up
sleep 30
rm -rf $W/top300
SW_ONLY=$W/top300_ids.json PYTHONIOENCODING=utf-8 "$PY" swiss.py C:/aircombat-ab/hunt/swiss_1202/top300 > $W/top300.log 2>&1
PYTHONIOENCODING=utf-8 "$PY" servers.py down
grep "라운드\|실패\|다시 띄움" $W/top300.log | cut -c1-160 | tail -12
head -25 $W/top300/swiss_final.txt | cut -c1-230
