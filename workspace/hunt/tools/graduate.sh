#!/bin/bash
# 졸업 감시: 10 분마다 graduate.py.  졸업이 나오면 학습을 멈추고 상대를 빼서 hunt/recheck 로 옮긴 뒤 다시 띄운다.
H=/c/aircombat-ab/hunt; R=$H/v9q; RIV=$H/x512/rivals; RC=$H/recheck
while [ ! -f $R/STOP_GRAD ]; do
  sleep 600
  [ -f $R/STOP ] && continue
  G=$(PYTHONIOENCODING=utf-8 python $H/tools/graduate.py $R/v9q/league.json $R/grad_streak.json 2>/dev/null)
  [ -z "$G" ] && continue
  touch $R/STOP
  powershell -NoProfile -Command "Get-CimInstance Win32_Process | ? { (\$_.CommandLine -like ('*run_cap'+'ped*') -or \$_.CommandLine -like ('*train_'+'gpu*')) -and \$_.Name -eq 'python.exe' } | % { Stop-Process -Id \$_.ProcessId -Force }"
  for i in $(seq 60); do powershell -NoProfile -Command "if (Get-CimInstance Win32_Process | ? { \$_.CommandLine -like ('*v9q/train'+'.sh*') -and \$_.Name -eq 'bash.exe' }) { exit 0 } else { exit 1 }" || break; sleep 3; done
  for t in $G; do
    case $t in
      bt|bt2)
        sed -i -E "s/--bot-seats ([^ ]*)/--bot-seats \1,/; s/(--bot-seats [^ ]*)\b$t=[0-9]+,?/\1/; s/--bot-seats ([^ ]*),( |$)/--bot-seats \1\2/" $R/train.sh
        grep -qx "$t" $RC/bots.txt 2>/dev/null || echo $t >> $RC/bots.txt ;;
      rival_*)
        n=${t#rival_}; n=${n#share_}
        if [ -f "$RIV/$n.zip" ]; then mv "$RIV/$n.zip" "$RC/"; elif [ -d "$RIV/$n" ]; then mkdir -p $H/rivals_graduated; mv "$RIV/$n" $H/rivals_graduated/; fi ;;
    esac
    echo "$(date '+%m-%d %H:%M') 졸업 $t (최근 2 만 판 점수 >= 99.5 %, 10 번 연속) -> 재검증" | tee -a $R/graduation.txt
  done
  sed -i -E "s/ --bot-seats +(--|>)/ \1/" $R/train.sh
  echo "== $(date '+%m-%d %H:%M') 졸업 재시작: $G" >> $R/restarts.txt
  rm -f $R/STOP
  wt -w 0 nt --title "train-v9q" "C:\Program Files\Git\bin\bash.exe" -l -c "bash /c/aircombat-ab/hunt/v9q/train.sh"
done
