#!/bin/bash
# 12-02 사용자 "롤아웃 스텝 대신 판 수를 늘려 빨리빨리": --n-steps 96 -> 48 (업데이트 2 배 자주, 미니배치 32,768 그대로).
# 체크포인트 저장 직후 바깥 루프째 멈추고 train.sh 를 (아무도 안 읽을 때) 고친 뒤 다시 띄운다.
set -u
H=/c/aircombat-ab/hunt; R=$H/s68; RUN=$R/s68
cp $R/train.sh $H/backups/s68_train_before_nsteps48_1202.sh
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
echo "$(date +%T) 루프 끝남 -> train.sh 고침"
sed -i 's/--n-steps 96 /--n-steps 48 /' $R/train.sh
grep -o "n-steps [0-9]*" $R/train.sh
rm -f $R/STOP
cd $R && nohup bash -lc 'cd /c/aircombat-ab/hunt/s68 && exec bash train.sh' > /dev/null 2>&1 &
echo "$(date +%T) 다시 띄움"
