#!/bin/bash
# s68 학습을 관측 판 13 으로 갈아타기 (12-02 사용자 "출발 번호 상태").  체크포인트 저장 직후에 멈추고 넓혀서 다시 띄운다.
set -u
H=/c/aircombat-ab/hunt; R=$H/s68; RUN=$R/s68; PY="C:/Users/user one/.venvs/aircombat-cu/Scripts/python.exe"
BAK=$H/backups/s68_v11_before_v13_1202
Z=$RUN/last.zip
t0=$(stat -c %Y $Z)
echo "$(date +%T) 저장 기다림"
while [ "$(stat -c %Y $Z)" = "$t0" ]; do sleep 5; done
sleep 30
touch $R/STOP
echo "$(date +%T) 저장됨 -> 학습 멈춤"
powershell -NoProfile -Command "Get-CimInstance Win32_Process | Where-Object { \$_.CommandLine -like '*run_cap'+'ped.py*' -and \$_.CommandLine -like '*--resume s68*' } | ForEach-Object { Stop-Process -Id \$_.ProcessId -Force; 'killed ' + \$_.ProcessId }"
for i in $(seq 1 30); do
  powershell -NoProfile -Command "if (Get-CimInstance Win32_Process | Where-Object { \$_.CommandLine -like '*exec bash train'+'.sh*' -or \$_.CommandLine -eq '\"C:\Program Files\Git\usr\bin\bash.exe\" train.sh' }) { exit 0 } else { exit 1 }" || break
  sleep 3
done
echo "$(date +%T) 루프 끝남"
cd /c/aircombat-rl-private/student
PYTHONUTF8=1 CUDA_VISIBLE_DEVICES="" "$PY" $H/v13test/switch_v13.py $RUN $BAK 2>&1 | grep -v -i warn
rm -f $R/STOP
cd $R && nohup bash -lc 'cd /c/aircombat-ab/hunt/s68 && exec bash train.sh' > /dev/null 2>&1 &
echo "$(date +%T) 판 13 으로 다시 띄움"
