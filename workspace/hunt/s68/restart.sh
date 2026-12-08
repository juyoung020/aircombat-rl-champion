#!/bin/bash
# s68 학습 재시작 -- 앞으로 이것 하나만 쓴다 (12-02 사용자 "디폴트 설정도 매번 기본으로").
#   체크포인트 저장 직후 바깥 루프째 멈추고 -> train.sh 기본값을 live.json 에 맞추고 (sync_defaults.py) -> 다시 띄운다.
#   train.sh 를 따로 고칠 것이 있으면 인자로 sed 식을 준다:  bash restart.sh 's/--n-epochs 2 /--n-epochs 1 /'
#   NOW=1 bash restart.sh  -- 다음 저장을 안 기다리고 마지막 체크포인트에서 바로
set -u
H=/c/aircombat-ab/hunt; R=$H/s68; RUN=$R/s68; PY="C:/Users/user one/.venvs/aircombat-cu/Scripts/python.exe"
stamp=$(date +%m%d_%H%M)
cp $R/train.sh $H/backups/s68_train_$stamp.sh
cp $RUN/live.json $H/backups/s68_live_$stamp.json
Z=$RUN/last.zip
t0=$(stat -c %Y $Z)
echo "$(date +%T) 저장 기다림"
if [ "${NOW:-0}" = 1 ]; then echo "$(date +%T) NOW=1 -- 저장 안 기다리고 마지막 체크포인트 ($(grep -o '"iters": *[0-9]*' $RUN/last.json)) 에서"; else
  while [ "$(stat -c %Y $Z)" = "$t0" ]; do sleep 5; done
  sleep 30
fi
touch $R/STOP
echo "$(date +%T) 저장됨 -> 학습 멈춤"
powershell -NoProfile -Command "Get-CimInstance Win32_Process | Where-Object { \$_.CommandLine -like '*run_cap'+'ped.py*' -and \$_.CommandLine -like '*--resume s68*' } | ForEach-Object { Stop-Process -Id \$_.ProcessId -Force; 'killed ' + \$_.ProcessId }"
for i in $(seq 1 30); do
  powershell -NoProfile -Command "if (Get-CimInstance Win32_Process | Where-Object { \$_.CommandLine -like '*exec bash train'+'.sh*' -or \$_.CommandLine -eq '\"C:\Program Files\Git\usr\bin\bash.exe\" train.sh' }) { exit 0 } else { exit 1 }" || break
  sleep 3
done
echo "$(date +%T) 루프 끝남"
for e in "$@"; do sed -i "$e" $R/train.sh; echo "train.sh: $e"; done
PYTHONUTF8=1 "$PY" $R/sync_defaults.py
rm -f $R/STOP
cd $R && nohup bash -lc 'cd /c/aircombat-ab/hunt/s68 && exec bash train.sh' > /dev/null 2>&1 &
echo "$(date +%T) 다시 띄움 (백업 hunt/backups/s68_train_$stamp.sh · s68_live_$stamp.json)"
