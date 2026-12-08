#!/bin/bash
# b13r 재시작 -- 다음 체크포인트 저장을 기다렸다가 학습 · 바깥 루프를 끄고 train.sh 로 이어받아 다시 띄운다.
#   NOW=1 이면 저장을 안 기다린다.  띄운 뒤 첫 이터까지 watch_start.sh 로 지켜본다.
R=/c/aircombat-ab/hunt/b13r; Z=$R/b13r/last.zip
if [ "${NOW:-0}" != 1 ]; then
  t0=$(stat -c %Y $Z 2>/dev/null || echo 0)
  echo "$(date +%T) 저장 기다림 (last.zip $t0)"
  until [ -f $Z ] && [ "$(stat -c %Y $Z)" != "$t0" ]; do sleep 5; done
  sleep 20
fi
touch $R/STOP
powershell -NoProfile -Command "\$a='run_cap'+'ped'; \$b='b13'+'r'; Get-CimInstance Win32_Process | Where-Object { \$_.CommandLine -like \"*\$a*\" -and \$_.CommandLine -like \"*\$b*\" } | ForEach-Object { Stop-Process -Id \$_.ProcessId -Force; 'killed ' + \$_.ProcessId }"
for i in $(seq 1 40); do
  powershell -NoProfile -Command "if (Get-CimInstance Win32_Process | Where-Object { \$_.CommandLine -like ('*bash.exe*train'+'.sh') }) { exit 0 } else { exit 1 }" || break
  sleep 3
done
echo "$(date +%T) 루프 끝남"
rm -f $R/STOP
cd $R && nohup bash train.sh > /dev/null 2>&1 &
echo "$(date +%T) 다시 띄움"
sleep 5
bash $R/watch_start.sh
