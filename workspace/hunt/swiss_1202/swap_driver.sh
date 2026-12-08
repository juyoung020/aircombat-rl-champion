#!/bin/bash
# 12-02: 1 라운드 저장 (state.pkl) 이 생기면 지금 드라이버를 끄고 새 코드 (요청마다 채점) 로 2 라운드부터 이어 돌린다
W=/c/aircombat-ab/hunt/swiss_1202
until [ -f $W/run/state.pkl ]; do sleep 5; done
sleep 2
powershell -NoProfile -Command "Get-CimInstance Win32_Process | Where-Object { \$_.CommandLine -like ('*swi'+'ss.py C:*') } | ForEach-Object { Stop-Process -Id \$_.ProcessId -Force; 'killed ' + \$_.ProcessId }"
sleep 2
rm -f $W/q_*/req_*.json
cd /c/aircombat-rl-private/student/tools_v11/swiss
echo "$(date +%T) 새 드라이버 (2 라운드부터)"
PYTHONIOENCODING=utf-8 "/c/Users/user one/.venvs/aircombat-cu/Scripts/python.exe" swiss.py C:/aircombat-ab/hunt/swiss_1202/run >> $W/run.log 2>&1
echo "$(date +%T) 드라이버 끝"; grep "라운드\|요청 실패\|다시 띄움" $W/run.log | cut -c1-200 | tail -16
