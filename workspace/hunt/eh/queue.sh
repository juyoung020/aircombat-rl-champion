#!/bin/bash
# 착취자 출력층 실험 차례 돌리기 -- 하나씩 60 분 (GPU 메모리가 s68 옆에 하나만 들어간다), 끝나면 CPU 결정론 평가.
E=/c/aircombat-ab/hunt/eh
MIN=${EH_MIN:-60}
killrun() {
  powershell.exe -NoProfile -Command "Get-CimInstance Win32_Process | Where-Object { \$_.CommandLine -match ('run_' + 'capped') -and \$_.CommandLine -match ('eh/' + '$1') } | ForEach-Object { taskkill /T /F /PID \$_.ProcessId 2>\$null | Out-Null }" > /dev/null 2>&1
}
for n in e4_h30v20 e1_cont e2_q27p15 e3_v20only e5_dense; do
  [ -f $E/$n/DONE ] && continue
  if [ -n "$(ls $E/$n/train_*.log 2>/dev/null)" ]; then
    t0=$(stat -c %Y $E/$n/restarts.txt)      # 이미 띄운 것 (e4) -- 시작 기록 시각부터
  else
    rm -f $E/$n/STOP
    (cd $E/$n && nohup bash train.sh > /dev/null 2>&1 &)
    t0=$(date +%s)
  fi
  echo "$(date +%T) $n 시작 (기준 $(date -d @$t0 +%T))" >> $E/queue.log
  while [ $(( $(date +%s) - t0 )) -lt $((MIN * 60)) ]; do sleep 30; done
  touch $E/$n/STOP
  killrun $n
  sleep 20
  cp $E/$n/$n/last.zip $E/final_$n.zip 2>/dev/null
  it=$(grep -o '"iters": *[0-9]*' $E/$n/$n/last.json 2>/dev/null | grep -o '[0-9]*$')
  echo "$(date +%T) $n 끝 (이터 $it)" >> $E/queue.log
  touch $E/$n/DONE
done
# 평가 -- 교수님 CPU 환경, 결정론, 16 시드 x 좌석 2 = 32 판
P="/c/Users/user one/.venvs/aircombat-cu/Scripts/python.exe"
T=/c/aircombat-ab/comp/results/round3.zips
cd /c/aircombat-rl-private/student
for n in e4_h30v20 e1_cont e2_q27p15 e3_v20only e5_dense; do
  [ -f $E/final_$n.zip ] || continue
  for o in $E/s68_it8200.zip $T/team*.zip; do
    r=$(AIRCOMBAT_ACTION_GRID=q27 PYTHONUTF8=1 "$P" -u my_h2h.py $E/final_$n.zip $o --games 16 --procs 16 --deterministic 2>&1 | grep -a "  전체 ")
    echo "$n 대 $(basename $o .zip) $r" >> $E/results.txt
  done
done
echo "$(date +%T) 평가 끝" >> $E/queue.log
