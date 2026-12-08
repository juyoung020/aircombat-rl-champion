#!/bin/bash
# 12-02 사용자 "판 수를 2 배로 -- VRAM 을 봐야지": --envs 65472 -> 130944 (좌석 372 x 블록 352, 롤아웃 48 이라 한 번 모으는 양은 96 때와 같다).
# 체크포인트 저장 직후 바깥 루프째 멈추고 train.sh 를 고쳐 다시 띄운 뒤 5 분 지켜본다 -- 메모리 부족 (out of memory) 이면
# 101184 (블록 272) 로 낮춰 다시 띄운다.
set -u
H=/c/aircombat-ab/hunt; R=$H/s68; RUN=$R/s68
cp $R/train.sh $H/backups/s68_train_before_envs_1202.sh

stop_loop() {
  touch $R/STOP
  powershell -NoProfile -Command "Get-CimInstance Win32_Process | Where-Object { \$_.CommandLine -like '*run_cap'+'ped.py*' -and \$_.CommandLine -like '*--resume s68*' } | ForEach-Object { Stop-Process -Id \$_.ProcessId -Force; 'killed ' + \$_.ProcessId }"
  for i in $(seq 1 30); do
    powershell -NoProfile -Command "if (Get-CimInstance Win32_Process | Where-Object { \$_.CommandLine -like '*exec bash train'+'.sh*' -or \$_.CommandLine -eq '\"C:\Program Files\Git\usr\bin\bash.exe\" train.sh' }) { exit 0 } else { exit 1 }" || break
    sleep 3
  done
}
launch() {
  rm -f $R/STOP
  cd $R && nohup bash -lc 'cd /c/aircombat-ab/hunt/s68 && exec bash train.sh' > /dev/null 2>&1 &
  echo "$(date +%T) 다시 띄움 ($(grep -o 'envs [0-9]*' $R/train.sh))"
}
log_now() { ls -t $R/train_*.log | head -1; }

Z=$RUN/last.zip
t0=$(stat -c %Y $Z)
echo "$(date +%T) 저장 기다림"
while [ "$(stat -c %Y $Z)" = "$t0" ]; do sleep 5; done
sleep 30
stop_loop
echo "$(date +%T) 멈춤 -> envs 130944"
sed -i 's/--envs 65472 /--envs 130944 /' $R/train.sh
launch
t1=$(date +%s)
ok=0
while [ $(( $(date +%s) - t1 )) -lt 420 ]; do
  sleep 15
  L=$(log_now)
  if grep -a -q -i "out of memory\|CUDA error\|OutOfMemory" $L 2>/dev/null; then ok=2; break; fi
  if grep -a -q "steps  it" $L 2>/dev/null; then ok=1; break; fi
done
if [ $ok = 1 ]; then
  echo "$(date +%T) 130944 판으로 돈다"; grep -a "steps  it" $(log_now) | tail -1 | cut -c1-160
  nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
  exit 0
fi
echo "$(date +%T) 130944 실패 (ok=$ok) -> 101184 로"
grep -a -i -m3 "out of memory\|CUDA error\|Error" $(log_now) | cut -c1-200
stop_loop
sed -i 's/--envs 130944 /--envs 101184 /' $R/train.sh
launch
t1=$(date +%s)
while [ $(( $(date +%s) - t1 )) -lt 420 ]; do
  sleep 15
  if grep -a -q "steps  it" $(log_now) 2>/dev/null; then echo "$(date +%T) 101184 판으로 돈다"; grep -a "steps  it" $(log_now) | tail -1 | cut -c1-160; nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader; exit 0; fi
  if grep -a -q -i "out of memory\|CUDA error" $(log_now) 2>/dev/null; then break; fi
done
echo "$(date +%T) 101184 도 실패 -> 65472 로 되돌림"
stop_loop
sed -i 's/--envs 101184 /--envs 65472 /' $R/train.sh
launch
